"""Per-user daily token quota enforcement backed by Firebase Cloud Firestore."""

import datetime
import os
from typing import Any, Callable, Dict, Optional

from firebase_admin import firestore


class TokenQuotaExceededError(Exception):
    """Raised when a user reaches or exceeds their per-user token budget."""

    def __init__(
        self,
        tokens_used: int,
        token_limit: int,
        reset_at: str,
        retry_after_seconds: int,
        tokens_reserved: int = 0,
    ):
        self.tokens_used = tokens_used
        self.tokens_reserved = tokens_reserved
        self.token_limit = token_limit
        self.reset_at = reset_at
        self.retry_after_seconds = retry_after_seconds
        super().__init__(
            f"Daily token limit reached ({tokens_used:,} / {token_limit:,} tokens used). "
            f"Quota resets at {reset_at}."
        )


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _next_utc_midnight(now: datetime.datetime) -> datetime.datetime:
    next_day = (now + datetime.timedelta(days=1)).date()
    return datetime.datetime.combine(next_day, datetime.time.min, tzinfo=datetime.timezone.utc)


def _parse_iso(value: Optional[str]) -> Optional[datetime.datetime]:
    if not value:
        return None
    try:
        dt = datetime.datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt
    except ValueError:
        return None


class TokenQuotaManager:
    """Enforces an isolated daily token quota for every individual user (Employee or Supervisor)."""

    def __init__(
        self,
        db: Any,
        default_daily_limit: Optional[int] = None,
        reservation_ttl_seconds: int = 120,
        now_fn: Optional[Callable[[], datetime.datetime]] = None,
    ):
        self.db = db
        env_default = int(os.getenv("USER_DAILY_TOKEN_LIMIT", "50000"))
        self.default_daily_limit = max(1, default_daily_limit if default_daily_limit is not None else env_default)
        self.employee_daily_limit = max(
            1,
            int(os.getenv("EMPLOYEE_DAILY_TOKEN_LIMIT", str(self.default_daily_limit))),
        )
        self.supervisor_daily_limit = max(
            1,
            int(os.getenv("SUPERVISOR_DAILY_TOKEN_LIMIT", str(self.default_daily_limit))),
        )
        self.reservation_ttl_seconds = max(10, reservation_ttl_seconds)
        self._now_fn = now_fn or _utc_now

    def get_limit_for_role(self, role: str) -> int:
        if role == "Supervisor":
            return self.supervisor_daily_limit
        return self.employee_daily_limit

    def _usage_doc_ref(self, user_id: str, date_key: str):
        return (
            self.db.collection("users")
            .document(user_id)
            .collection("token_usage")
            .document(date_key)
        )

    def _active_reserved(self, data: Dict[str, Any], now: datetime.datetime) -> int:
        reserved = int(data.get("tokens_reserved") or 0)
        if reserved <= 0:
            return 0
        reserved_at = _parse_iso(data.get("reserved_at"))
        if reserved_at is None:
            return 0
        if (now - reserved_at).total_seconds() > self.reservation_ttl_seconds:
            return 0
        return reserved

    def _format_usage(self, data: Dict[str, Any], role: str, date_key: str, now: datetime.datetime) -> Dict[str, Any]:
        limit = self.get_limit_for_role(role)
        tokens_used = int(data.get("tokens_used") or 0)
        active_reserved = self._active_reserved(data, now)
        reset_dt = _next_utc_midnight(now)
        return {
            "date": date_key,
            "role": role,
            "tokens_used": tokens_used,
            "tokens_reserved": active_reserved,
            "token_limit": limit,
            "tokens_remaining": max(0, limit - tokens_used - active_reserved),
            "input_tokens": int(data.get("input_tokens") or 0),
            "output_tokens": int(data.get("output_tokens") or 0),
            "requests_count": int(data.get("requests_count") or 0),
            "reset_at": reset_dt.isoformat(),
        }

    def _run_in_transaction(self, fn: Callable[[Any], Any]) -> Any:
        transaction = self.db.transaction()
        transactional_fn = firestore.transactional(fn)
        return transactional_fn(transaction)

    def get_usage(self, user_id: str, role: str = "Employee") -> Dict[str, Any]:
        now = self._now_fn()
        date_key = now.date().isoformat()
        snapshot = self._usage_doc_ref(user_id, date_key).get()
        data = snapshot.to_dict() if snapshot.exists else {}
        return self._format_usage(data or {}, role, date_key, now)

    def reserve_quota(self, user_id: str, role: str, message_text: str) -> Dict[str, Any]:
        """Atomically verify the user has remaining quota and reserve an estimated budget."""
        now = self._now_fn()
        date_key = now.date().isoformat()
        doc_ref = self._usage_doc_ref(user_id, date_key)
        limit = self.get_limit_for_role(role)
        reset_dt = _next_utc_midnight(now)
        retry_after = max(1, int((reset_dt - now).total_seconds()))
        est_tokens = max(1, len(message_text) // 4 + 250)

        def _tx_reserve(transaction: Any) -> Dict[str, Any]:
            snapshot = doc_ref.get(transaction=transaction)
            data = (snapshot.to_dict() if snapshot.exists else None) or {}
            tokens_used = int(data.get("tokens_used") or 0)
            active_reserved = self._active_reserved(data, now)
            effective_used = tokens_used + active_reserved

            if effective_used >= limit:
                raise TokenQuotaExceededError(
                    tokens_used=tokens_used,
                    tokens_reserved=active_reserved,
                    token_limit=limit,
                    reset_at=reset_dt.isoformat(),
                    retry_after_seconds=retry_after,
                )

            reserve_amount = min(est_tokens, max(1, limit - effective_used))
            updated = {
                "date": date_key,
                "user_id": user_id,
                "role": role,
                "tokens_used": tokens_used,
                "input_tokens": int(data.get("input_tokens") or 0),
                "output_tokens": int(data.get("output_tokens") or 0),
                "requests_count": int(data.get("requests_count") or 0),
                "tokens_reserved": active_reserved + reserve_amount,
                "reserved_at": now.isoformat(),
                "updated_at": now.isoformat(),
            }
            transaction.set(doc_ref, updated)
            return {
                "date_key": date_key,
                "reserved_amount": reserve_amount,
                "token_limit": limit,
            }

        return self._run_in_transaction(_tx_reserve)

    def finalize_usage(
        self,
        user_id: str,
        role: str,
        date_key: str,
        reserved_amount: int,
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
    ) -> Dict[str, Any]:
        """Release the pre-flight reservation and persist actual LLM tokens consumed."""
        now = self._now_fn()
        doc_ref = self._usage_doc_ref(user_id, date_key)

        def _tx_finalize(transaction: Any) -> Dict[str, Any]:
            snapshot = doc_ref.get(transaction=transaction)
            data = (snapshot.to_dict() if snapshot.exists else None) or {}
            active_reserved = self._active_reserved(data, now)
            new_reserved = max(0, active_reserved - max(0, reserved_amount))

            tokens_used = int(data.get("tokens_used") or 0) + max(0, total_tokens)
            new_input = int(data.get("input_tokens") or 0) + max(0, input_tokens)
            new_output = int(data.get("output_tokens") or 0) + max(0, output_tokens)
            req_count = int(data.get("requests_count") or 0) + (1 if total_tokens > 0 else 0)

            updated = {
                "date": date_key,
                "user_id": user_id,
                "role": role,
                "tokens_used": tokens_used,
                "input_tokens": new_input,
                "output_tokens": new_output,
                "requests_count": req_count,
                "tokens_reserved": new_reserved,
                "reserved_at": now.isoformat() if new_reserved > 0 else None,
                "updated_at": now.isoformat(),
            }
            transaction.set(doc_ref, updated)
            return self._format_usage(updated, role, date_key, now)

        return self._run_in_transaction(_tx_finalize)
