"""Tests for per-user token usage tracking and quota enforcement."""

import datetime
import importlib
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi.testclient import TestClient

from backend.token_limiter import TokenQuotaExceededError, TokenQuotaManager
from src.pipeline import GroqLLM
from src.token_usage import extract_token_usage, record_response_tokens, track_token_usage


class _FakeSnapshot:
    def __init__(self, data):
        self._data = data
        self.exists = data is not None

    def to_dict(self):
        return dict(self._data) if self._data is not None else None


class _FakeDocumentRef:
    def __init__(self, store, path):
        self._store = store
        self._path = path

    def collection(self, name):
        return _FakeCollectionRef(self._store, f"{self._path}/{name}")

    def get(self, transaction=None):
        return _FakeSnapshot(self._store.get(self._path))

    def set(self, data):
        self._store[self._path] = dict(data)

    def update(self, data):
        cur = dict(self._store.get(self._path, {}))
        cur.update(data)
        self._store[self._path] = cur

    def delete(self):
        self._store.pop(self._path, None)


class _FakeCollectionRef:
    def __init__(self, store, prefix):
        self._store = store
        self._prefix = prefix

    def document(self, doc_id):
        return _FakeDocumentRef(self._store, f"{self._prefix}/{doc_id}")

    def stream(self):
        prefix = self._prefix + "/"
        results = []
        for path, val in list(self._store.items()):
            if path.startswith(prefix) and "/" not in path[len(prefix):]:
                doc_id = path[len(prefix):]
                results.append(SimpleNamespace(id=doc_id, to_dict=lambda v=val: dict(v)))
        return results


class _FakeTransaction:
    def __init__(self, store):
        self._store = store

    def set(self, doc_ref, data):
        doc_ref.set(data)


class _FakeFirestoreDB:
    def __init__(self):
        self.store = {}

    def collection(self, name):
        return _FakeCollectionRef(self.store, name)

    def transaction(self):
        return _FakeTransaction(self.store)


class _PassthroughManager(TokenQuotaManager):
    """Subclass using the fake transaction directly without gRPC retry wrappers."""

    def _run_in_transaction(self, fn):
        return fn(self.db.transaction())


class TokenUsageHelpersTest(unittest.TestCase):
    def test_extract_langchain_usage_metadata(self):
        resp = SimpleNamespace(
            content="Leave policy allows 10 days.",
            usage_metadata={"input_tokens": 120, "output_tokens": 18, "total_tokens": 138},
        )
        self.assertEqual(
            extract_token_usage(resp),
            {"input_tokens": 120, "output_tokens": 18, "total_tokens": 138},
        )

    def test_extract_groq_response_metadata(self):
        resp = SimpleNamespace(
            content="Answer",
            response_metadata={"token_usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}},
        )
        self.assertEqual(
            extract_token_usage(resp),
            {"input_tokens": 80, "output_tokens": 20, "total_tokens": 100},
        )

    def test_track_accumulates_across_multiple_calls(self):
        with track_token_usage() as tracker:
            record_response_tokens(SimpleNamespace(usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60}))
            record_response_tokens(SimpleNamespace(usage_metadata={"input_tokens": 40, "output_tokens": 15, "total_tokens": 55}))
        self.assertEqual(tracker.input_tokens, 90)
        self.assertEqual(tracker.output_tokens, 25)
        self.assertEqual(tracker.total_tokens, 115)
        self.assertEqual(tracker.llm_calls, 2)

    def test_groq_llm_invoke_messages_records_tokens(self):
        wrapper = GroqLLM.__new__(GroqLLM)
        wrapper.model_name = "test-model"
        wrapper.llm = SimpleNamespace(
            invoke=lambda msgs: SimpleNamespace(
                content="Policy reply [1]",
                usage_metadata={"input_tokens": 110, "output_tokens": 12, "total_tokens": 122},
            )
        )
        with track_token_usage() as tracker:
            out = wrapper.generate_response("What is PTO?", "PTO is paid time off.")
        self.assertEqual(out, "Policy reply [1]")
        self.assertEqual(tracker.total_tokens, 122)


class TokenQuotaManagerTest(unittest.TestCase):
    def setUp(self):
        self.now = datetime.datetime(2026, 12, 31, 10, 0, 0, tzinfo=datetime.timezone.utc)
        self.db = _FakeFirestoreDB()
        self.manager = _PassthroughManager(
            db=self.db,
            default_daily_limit=1000,
            reservation_ttl_seconds=120,
            now_fn=lambda: self.now,
        )

    def test_employee_and_supervisor_quotas_are_isolated_and_both_enforced(self):
        # Employee A consumes entire 1000-token budget
        res = self.manager.reserve_quota("emp-1", "Employee", "What is sick leave?")
        self.manager.finalize_usage(
            "emp-1", "Employee", res["date_key"], res["reserved_amount"],
            input_tokens=800, output_tokens=200, total_tokens=1000,
        )
        with self.assertRaises(TokenQuotaExceededError):
            self.manager.reserve_quota("emp-1", "Employee", "Another question")

        # Employee B and Supervisor S still have full quota
        res_b = self.manager.reserve_quota("emp-2", "Employee", "Holiday policy?")
        self.assertGreater(res_b["reserved_amount"], 0)
        res_sup = self.manager.reserve_quota("sup-1", "Supervisor", "Overtime policy?")
        self.assertGreater(res_sup["reserved_amount"], 0)

        # Supervisor S is also blocked once they exhaust their own 1000-token budget
        self.manager.finalize_usage(
            "sup-1", "Supervisor", res_sup["date_key"], res_sup["reserved_amount"],
            input_tokens=700, output_tokens=300, total_tokens=1000,
        )
        with self.assertRaises(TokenQuotaExceededError):
            self.manager.reserve_quota("sup-1", "Supervisor", "One more")

    def test_concurrent_reservation_blocks_burst_and_releases_on_error(self):
        # Use 800 tokens first (200 remaining)
        res1 = self.manager.reserve_quota("emp-1", "Employee", "q1")
        self.manager.finalize_usage(
            "emp-1", "Employee", res1["date_key"], res1["reserved_amount"],
            input_tokens=600, output_tokens=200, total_tokens=800,
        )
        # In-flight request reserves remaining 200
        in_flight = self.manager.reserve_quota("emp-1", "Employee", "q2")
        self.assertEqual(in_flight["reserved_amount"], 200)

        # Second concurrent request sees 800 + 200 >= 1000 and is rejected
        with self.assertRaises(TokenQuotaExceededError):
            self.manager.reserve_quota("emp-1", "Employee", "q3")

        # Simulated LLM error releases the reservation with 0 tokens added
        usage = self.manager.finalize_usage(
            "emp-1", "Employee", in_flight["date_key"], in_flight["reserved_amount"],
            input_tokens=0, output_tokens=0, total_tokens=0,
        )
        self.assertEqual(usage["tokens_used"], 800)
        self.assertEqual(usage["tokens_remaining"], 200)

    def test_stale_reservation_expires_and_quota_resets_next_utc_day(self):
        self.manager.reserve_quota("emp-1", "Employee", "x" * 4000)
        # Simulate crash leaving tokens_reserved=1000; after 121s it expires
        self.now = self.now + datetime.timedelta(seconds=121)
        usage = self.manager.get_usage("emp-1", "Employee")
        self.assertEqual(usage["tokens_reserved"], 0)
        self.assertEqual(usage["tokens_remaining"], 1000)

        # Exhaust today's quota
        res = self.manager.reserve_quota("emp-1", "Employee", "hi")
        self.manager.finalize_usage("emp-1", "Employee", res["date_key"], res["reserved_amount"], 900, 100, 1000)
        with self.assertRaises(TokenQuotaExceededError):
            self.manager.reserve_quota("emp-1", "Employee", "blocked")

        # Next UTC day resets quota to 1000
        self.now = self.now + datetime.timedelta(days=1)
        next_usage = self.manager.get_usage("emp-1", "Employee")
        self.assertEqual(next_usage["tokens_used"], 0)
        self.assertEqual(next_usage["tokens_remaining"], 1000)


class FastAPITokenQuotaEndpointTest(unittest.TestCase):
    def test_chat_endpoint_enforces_429_per_user_and_exposes_usage(self):
        fake_db = _FakeFirestoreDB()
        fake_db.store["chats/chat-emp-1"] = {"user_id": "emp-1", "title": "New Chat"}
        fake_db.store["chats/chat-sup-1"] = {"user_id": "sup-1", "title": "New Chat"}

        # Stub heavy ML/Firebase initialization so backend.main imports cleanly offline
        stub_em = types.SimpleNamespace(EmbeddingManager=lambda **kw: object())
        stub_vs = types.SimpleNamespace(VectorStore=lambda **kw: SimpleNamespace(collection=SimpleNamespace(count=lambda: 0, metadata={})))
        stub_search = types.SimpleNamespace(RAGRetriever=lambda **kw: object())
        stub_arch = types.SimpleNamespace(
            AgenticHybridRAG=lambda **kw: object(),
            BM25Index=lambda **kw: object(),
            CrossEncoderReranker=lambda **kw: object(),
            format_sources_and_generate=lambda *a, **kw: {},
            hybrid_rrf_retrieve=lambda *a, **kw: [],
        )
        stub_pipe = types.SimpleNamespace(GroqLLM=lambda **kw: object(), AdvancedRAGPipeline=lambda **kw: object())

        with patch.dict(os.environ, {"JWT_SECRET": "test-secret-key-32-chars-minimum!", "USER_DAILY_TOKEN_LIMIT": "500"}), \
             patch("firebase_admin.get_app", side_effect=ValueError), \
             patch("firebase_admin.initialize_app"), \
             patch("firebase_admin.firestore.client", return_value=fake_db), \
             patch.dict(sys.modules, {
                 "src.embeddings": stub_em,
                 "src.vectorstore": stub_vs,
                 "src.search": stub_search,
                 "src.rag_architectures": stub_arch,
                 "src.pipeline": stub_pipe,
             }):
            sys.modules.pop("backend.main", None)
            main_mod = importlib.import_module("backend.main")

        main_mod.token_quota_manager = _PassthroughManager(db=fake_db, default_daily_limit=500)
        active_user = {"id": "emp-1", "username": "Employee One", "email": "e1@co.com", "role": "Employee"}
        main_mod.app.dependency_overrides[main_mod.get_current_user] = lambda: active_user

        def _fake_rag(query, role):
            record_response_tokens(SimpleNamespace(usage_metadata={"input_tokens": 400, "output_tokens": 100, "total_tokens": 500}))
            return {"answer": "Sick leave is 5 days [1].", "sources": []}

        client = TestClient(main_mod.app)
        with patch.object(main_mod, "execute_rag", side_effect=_fake_rag):
            r1 = client.post("/api/chats/chat-emp-1/message", json={"message": "What is sick leave?"})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["usage"]["tokens_used"], 500)
            self.assertEqual(r1.json()["usage"]["tokens_remaining"], 0)

            # Second request by same employee is blocked with 429
            r2 = client.post("/api/chats/chat-emp-1/message", json={"message": "Follow up?"})
            self.assertEqual(r2.status_code, 429)
            self.assertIn("Daily token limit reached", r2.json()["detail"])

            # Usage endpoint reports 0 remaining for emp-1
            u1 = client.get("/api/usage")
            self.assertEqual(u1.status_code, 200)
            self.assertEqual(u1.json()["tokens_remaining"], 0)

            # Supervisor can still query independently, then gets blocked after their own 500 tokens
            active_user = {"id": "sup-1", "username": "Supervisor", "email": "s1@co.com", "role": "Supervisor"}
            r3 = client.post("/api/chats/chat-sup-1/message", json={"message": "Overtime?"})
            self.assertEqual(r3.status_code, 200)
            r4 = client.post("/api/chats/chat-sup-1/message", json={"message": "More?"})
            self.assertEqual(r4.status_code, 429)


if __name__ == "__main__":
    unittest.main()
