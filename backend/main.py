import os
import io
import json
import sys

# Add project root to python path to resolve root src package imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import datetime
import uuid
from typing import List, Dict, Any, Optional

import bcrypt
import jwt
from dotenv import load_dotenv
from langsmith import traceable, tracing_context
from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File, Form
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr, Field

# Firebase Admin Imports
import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1.base_query import FieldFilter

# Initialize environment variables
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# Setup FastAPI App
app = FastAPI(title="QueryForge: Enterprise RAG and Evaluation Platform API", version="2.0.0")

# Enable CORS (explicit origins instead of wildcard with credentials)
raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
ALLOWED_ORIGINS = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Connect to Firebase Firestore (supports JSON env var for cloud hosting or file path locally)
FIREBASE_CRED_JSON = os.getenv("FIREBASE_CREDENTIALS_JSON")
FIREBASE_CRED_PATH = os.getenv("FIREBASE_CREDENTIALS_PATH", os.path.join(PROJECT_ROOT, "backend", "serviceAccountKey.json"))
if not os.path.exists(FIREBASE_CRED_PATH) and os.path.exists("serviceAccountKey.json"):
    FIREBASE_CRED_PATH = "serviceAccountKey.json"

try:
    try:
        firebase_admin.get_app()
        print("Firebase app already initialized.")
    except ValueError:
        if FIREBASE_CRED_JSON:
            print("Initializing Firebase from FIREBASE_CREDENTIALS_JSON environment variable.")
            cred = credentials.Certificate(json.loads(FIREBASE_CRED_JSON))
            firebase_admin.initialize_app(cred)
        elif os.path.exists(FIREBASE_CRED_PATH):
            print(f"Initializing Firebase with credentials from: {FIREBASE_CRED_PATH}")
            cred = credentials.Certificate(FIREBASE_CRED_PATH)
            firebase_admin.initialize_app(cred)
        else:
            print("Firebase credentials file not found. Trying application default credentials...")
            firebase_admin.initialize_app()
    db = firestore.client()
    print("Firestore database connected successfully.")
except Exception as e:
    print(f"CRITICAL: Failed to initialize Firebase: {e}")
    print("Provide FIREBASE_CREDENTIALS_JSON or place 'serviceAccountKey.json' at 'backend/serviceAccountKey.json'.")
    if not FIREBASE_CRED_JSON and not os.path.exists(FIREBASE_CRED_PATH):
        raise FileNotFoundError(f"Firebase credentials key file not found at {FIREBASE_CRED_PATH}")
    raise

# Security Configuration (no insecure hardcoded default)
JWT_SECRET = os.getenv("JWT_SECRET")
if not JWT_SECRET:
    raise RuntimeError(
        "JWT_SECRET environment variable is required. Generate one and add it to .env "
        "(e.g. python -c \"import secrets; print(secrets.token_urlsafe(32))\")."
    )
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = int(os.getenv("JWT_EXPIRE_HOURS", "24"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024
security = HTTPBearer()

# Embedding and LLM Configuration
from src.embeddings import EmbeddingManager
from src.nlp_utils import (
    classify_query_intent,
    extract_policy_metadata,
    split_text_structure_aware,
)
from src.vectorstore import VectorStore
from src.search import RAGRetriever
from src.pipeline import GroqLLM, AdvancedRAGPipeline
from src.token_usage import track_token_usage
from backend.token_limiter import TokenQuotaExceededError, TokenQuotaManager
from src.rag_architectures import (
    AgenticHybridRAG,
    BM25Index,
    CrossEncoderReranker,
    format_sources_and_generate,
    hybrid_rrf_retrieve,
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", os.path.join(PROJECT_ROOT, "data", "vector_store"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "pdf_documents")
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.30"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
RAG_MODE = os.getenv("RAG_MODE", "hybrid_rerank")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Initialize modular RAG components
print("Loading SentenceTransformer and Chroma DB via modular packages...")
embedding_manager = EmbeddingManager(model_name=EMBEDDING_MODEL)
vector_store = VectorStore(collection_name=COLLECTION_NAME, persist_directory=VECTOR_STORE_PATH)
retriever = RAGRetriever(vector_store=vector_store, embedding_manager=embedding_manager)
bm25_index = BM25Index(vector_store=vector_store)
reranker = CrossEncoderReranker(model_name=RERANKER_MODEL) if RAG_MODE in ("hybrid_rerank", "agentic_hybrid") else None
llm = GroqLLM(model_name=LLM_MODEL, api_key=GROQ_API_KEY)
rag_pipeline = AdvancedRAGPipeline(retriever=retriever, llm=llm)
agentic_rag = AgenticHybridRAG(
    dense_retriever=retriever,
    bm25_index=bm25_index,
    llm=llm,
    reranker=reranker,
    top_k=RAG_TOP_K,
) if RAG_MODE == "agentic_hybrid" else None
token_quota_manager = TokenQuotaManager(db=db)


# Pydantic Schemas
class UserRegister(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class MessageSend(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)


# Helper functions
def utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))


def create_jwt_token(user_id: str, user_data: dict) -> str:
    payload = {
        "sub": user_id,
        "username": user_data["username"],
        "email": user_data["email"],
        "role": user_data.get("role", "Employee"),
        "exp": utc_now() + datetime.timedelta(hours=JWT_EXPIRE_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user_ref = db.collection("users").document(payload["sub"]).get()
        if not user_ref.exists:
            raise HTTPException(status_code=401, detail="User not found")
        user_data = user_ref.to_dict()
        user_data["id"] = user_ref.id
        return user_data
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token or token expired")


@traceable(run_type="chain", name="execute_rag")
def execute_rag(query: str, role: str) -> Dict[str, Any]:
    intent = classify_query_intent(query)
    if intent == "greeting":
        return {
            "answer": "Hello! Ask me any question about company policies, leave, benefits, or employee handbook guidelines.",
            "sources": [],
        }

    if RAG_MODE == "vectorless":
        docs = bm25_index.retrieve(query, top_k=RAG_TOP_K)
        result = format_sources_and_generate(docs, query, llm)
    elif RAG_MODE == "hybrid":
        docs = hybrid_rrf_retrieve(query, retriever, bm25_index, top_k=RAG_TOP_K)
        result = format_sources_and_generate(docs, query, llm)
    elif RAG_MODE == "hybrid_rerank" and reranker is not None:
        clean_query = bm25_index.correct_query(query)
        cand_k = 20
        candidates = hybrid_rrf_retrieve(clean_query, retriever, bm25_index, top_k=cand_k, candidate_k=cand_k)
        docs = reranker.rerank(clean_query, candidates, top_k=RAG_TOP_K, min_score=RAG_MIN_SCORE)
        result = format_sources_and_generate(docs, query, llm)
    elif RAG_MODE == "agentic_hybrid" and agentic_rag is not None:
        result = agentic_rag.query(query)
    else:
        result = rag_pipeline.query(
            query,
            top_k=RAG_TOP_K,
            min_score=RAG_MIN_SCORE,
        )
    return {
        "answer": result["answer"],
        "sources": result["sources"],
    }


def _ingest_pdf_sync(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    from pypdf import PdfReader

    safe_filename = os.path.basename(filename)
    source_file = os.path.splitext(safe_filename)[0]
    reader = PdfReader(io.BytesIO(file_bytes))

    texts: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    for page_idx, page in enumerate(reader.pages):
        text = page.extract_text()
        if not text or not text.strip():
            continue

        for chunk in split_text_structure_aware(text, chunk_size=1000, chunk_overlap=200):
            nlp_meta = extract_policy_metadata(chunk)
            texts.append(chunk)
            metadatas.append({
                "source": safe_filename,
                "source_file": source_file,
                "page": page_idx + 1,
                "file_type": "pdf",
                "content_length": len(chunk),
                **nlp_meta,
            })

    if not texts:
        raise ValueError("No readable text content found in the uploaded PDF.")

    embeddings = embedding_manager.generate_embeddings(texts)

    class SimpleDoc:
        def __init__(self, content: str, metadata: Dict[str, Any]):
            self.page_content = content
            self.metadata = metadata

    simple_docs = [SimpleDoc(txt, meta) for txt, meta in zip(texts, metadatas)]
    vector_store.add_documents(simple_docs, embeddings)
    bm25_index.refresh()

    return {
        "filename": safe_filename,
        "chunks_count": len(texts),
        "pages_count": len(reader.pages),
    }


# App Routes
@app.get("/")
def read_root():
    return {"message": "QueryForge: Enterprise RAG and Evaluation Platform API is running", "database": "Firestore connected"}


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "database": "connected",
        "vector_store": {
            "collection": COLLECTION_NAME,
            "count": vector_store.collection.count(),
            "space": (vector_store.collection.metadata or {}).get("hnsw:space", "l2"),
        },
        "models": {
            "embedding": EMBEDDING_MODEL,
            "llm": LLM_MODEL,
            "rag_mode": RAG_MODE,
        },
        "limits": {
            "user_daily_token_limit": token_quota_manager.default_daily_limit,
        },
    }


@app.post("/api/auth/register")
def register(user: UserRegister):
    existing_users = db.collection("users").where(filter=FieldFilter("email", "==", user.email)).stream()
    if any(existing_users):
        raise HTTPException(status_code=400, detail="Email is already registered")

    # Public self-registration always assigns Employee clearance.
    # Supervisor accounts must be provisioned via backend/seed.py or admin tooling.
    user_id = str(uuid.uuid4())
    new_user = {
        "username": user.username.strip(),
        "email": user.email,
        "password": hash_password(user.password),
        "role": "Employee",
        "created_at": utc_now_iso(),
    }
    db.collection("users").document(user_id).set(new_user)
    return {"message": "Registration successful", "role": "Employee"}


@app.post("/api/auth/login")
def login(user: UserLogin):
    user_stream = db.collection("users").where(filter=FieldFilter("email", "==", user.email)).stream()
    user_doc = next(user_stream, None)

    if not user_doc:
        raise HTTPException(status_code=400, detail="Invalid email or password")

    user_data = user_doc.to_dict()
    if not verify_password(user.password, user_data["password"]):
        raise HTTPException(status_code=400, detail="Invalid email or password")

    token = create_jwt_token(user_doc.id, user_data)
    return {
        "token": token,
        "user": {
            "username": user_data["username"],
            "email": user_data["email"],
            "role": user_data.get("role", "Employee"),
        },
    }


@app.get("/api/auth/me")
def get_me(current_user: dict = Depends(get_current_user)):
    return {
        "username": current_user["username"],
        "email": current_user["email"],
        "role": current_user.get("role", "Employee"),
    }


@app.get("/api/usage")
def get_token_usage(current_user: dict = Depends(get_current_user)):
    return token_quota_manager.get_usage(
        user_id=current_user["id"],
        role=current_user.get("role", "Employee"),
    )


@app.get("/api/chats")
def get_chats(current_user: dict = Depends(get_current_user)):
    chats_stream = db.collection("chats").where(filter=FieldFilter("user_id", "==", current_user["id"])).stream()

    chats = []
    for doc in chats_stream:
        chat_data = doc.to_dict()
        chats.append({
            "id": doc.id,
            "title": chat_data.get("title", "New Chat"),
            "role": chat_data.get("role", "Employee"),
            "username": chat_data.get("username", "Unknown"),
            "updated_at": chat_data.get("updated_at", ""),
        })

    chats.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return chats


@app.post("/api/chats/create")
def create_chat(current_user: dict = Depends(get_current_user)):
    chat_id = str(uuid.uuid4())
    now = utc_now_iso()
    new_chat = {
        "user_id": current_user["id"],
        "username": current_user["username"],
        "role": current_user.get("role", "Employee"),
        "title": "New Chat",
        "created_at": now,
        "updated_at": now,
    }
    db.collection("chats").document(chat_id).set(new_chat)
    return {"id": chat_id, "title": "New Chat"}


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, current_user: dict = Depends(get_current_user)):
    chat_ref = db.collection("chats").document(chat_id).get()
    if not chat_ref.exists:
        raise HTTPException(status_code=404, detail="Chat not found")

    chat_data = chat_ref.to_dict()
    if chat_data["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="Forbidden")

    messages_stream = db.collection("chats").document(chat_id).collection("messages").stream()
    for msg in messages_stream:
        db.collection("chats").document(chat_id).collection("messages").document(msg.id).delete()

    db.collection("chats").document(chat_id).delete()
    return {"message": "Chat deleted"}


@app.get("/api/chats/{chat_id}")
def get_chat_messages(chat_id: str, current_user: dict = Depends(get_current_user)):
    chat_ref = db.collection("chats").document(chat_id).get()
    if not chat_ref.exists:
        raise HTTPException(status_code=404, detail="Chat not found")

    chat_data = chat_ref.to_dict()
    if chat_data["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="Forbidden")

    messages_stream = db.collection("chats").document(chat_id).collection("messages").stream()
    messages = []
    for doc in messages_stream:
        msg_data = doc.to_dict()
        messages.append({
            "id": doc.id,
            "role": msg_data.get("role"),
            "content": msg_data.get("content"),
            "sources": msg_data.get("sources", []),
            "timestamp": msg_data.get("timestamp"),
        })

    messages.sort(key=lambda x: x.get("timestamp", ""))
    return {
        "id": chat_ref.id,
        "title": chat_data.get("title"),
        "messages": messages,
    }


@app.post("/api/chats/{chat_id}/message")
def send_chat_message(chat_id: str, data: MessageSend, current_user: dict = Depends(get_current_user)):
    user_msg_text = data.message.strip()
    if not user_msg_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    chat_ref = db.collection("chats").document(chat_id).get()
    if not chat_ref.exists:
        raise HTTPException(status_code=404, detail="Chat not found")

    chat_data = chat_ref.to_dict()
    if chat_data["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="Forbidden")

    user_role = current_user.get("role", "Employee")
    try:
        reservation = token_quota_manager.reserve_quota(
            user_id=current_user["id"],
            role=user_role,
            message_text=user_msg_text,
        )
    except TokenQuotaExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={
                "Retry-After": str(exc.retry_after_seconds),
                "X-RateLimit-Limit": str(exc.token_limit),
                "X-RateLimit-Remaining": "0",
            },
        )

    usage_summary: Optional[Dict[str, Any]] = None
    with track_token_usage() as usage_tracker:
        try:
            with tracing_context(
                metadata={
                    "role": user_role,
                    "chat_id": chat_id,
                    "user_id": current_user["id"],
                    "agent_id": os.getenv("LANGSMITH_AGENT_ID", "queryforge"),
                    "environment": os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "local"),
                },
                tags=[f"role:{user_role}"],
            ):
                rag_result = execute_rag(user_msg_text, user_role)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Failed to generate response: {e}")
        finally:
            usage_summary = token_quota_manager.finalize_usage(
                user_id=current_user["id"],
                role=user_role,
                date_key=reservation["date_key"],
                reserved_amount=reservation["reserved_amount"],
                input_tokens=usage_tracker.input_tokens,
                output_tokens=usage_tracker.output_tokens,
                total_tokens=usage_tracker.total_tokens,
            )

    user_msg_id = str(uuid.uuid4())
    user_msg = {
        "role": "user",
        "content": user_msg_text,
        "timestamp": utc_now_iso(),
    }
    db.collection("chats").document(chat_id).collection("messages").document(user_msg_id).set(user_msg)

    assistant_msg_id = str(uuid.uuid4())
    assistant_msg = {
        "role": "assistant",
        "content": rag_result["answer"],
        "sources": rag_result["sources"],
        "timestamp": utc_now_iso(),
    }
    db.collection("chats").document(chat_id).collection("messages").document(assistant_msg_id).set(assistant_msg)

    title = chat_data.get("title", "New Chat")
    if title == "New Chat":
        words = user_msg_text.split()
        title = " ".join(words[:5]) + ("..." if len(words) > 5 else "")

    db.collection("chats").document(chat_id).update({
        "title": title,
        "updated_at": utc_now_iso(),
    })

    user_msg["id"] = user_msg_id
    assistant_msg["id"] = assistant_msg_id

    return {
        "title": title,
        "message": assistant_msg,
        "user_message": user_msg,
        "usage": usage_summary,
    }


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    if current_user.get("role") != "Supervisor":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Only Supervisors are permitted to upload and ingest documents.",
        )

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF documents are supported.")

    file_bytes = await file.read()
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    if not file_bytes.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Invalid PDF file content.")

    try:
        info = await run_in_threadpool(_ingest_pdf_sync, file_bytes, file.filename)
        print(
            f"Ingestion: Supervisor uploaded '{info['filename']}' "
            f"({info['chunks_count']} chunks)."
        )
        return {
            "message": f"Successfully ingested '{info['filename']}' into the RAG system.",
            "chunks_count": info["chunks_count"],
            "pages_count": info["pages_count"],
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error during document ingestion: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
