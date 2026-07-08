import os
import sys
# Add project root to python path to resolve root src package imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jwt
import datetime
import bcrypt
import uuid
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Depends, HTTPException, status, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr

# Firebase Admin Imports
import firebase_admin
from firebase_admin import credentials, firestore

# Initialize environment variables
from dotenv import load_dotenv
load_dotenv()

# Setup FastAPI App
app = FastAPI(title="Enterprise Chat Backend (Firestore)", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Connect to Firebase Firestore
FIREBASE_CRED_PATH = os.getenv("FIREBASE_CREDENTIALS_PATH", "backend/serviceAccountKey.json")
if not os.path.exists(FIREBASE_CRED_PATH) and os.path.exists("serviceAccountKey.json"):
    FIREBASE_CRED_PATH = "serviceAccountKey.json"

try:
    try:
        firebase_admin.get_app()
        print("Firebase app already initialized.")
    except ValueError:
        if os.path.exists(FIREBASE_CRED_PATH):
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
    print("Please place your Firebase 'serviceAccountKey.json' in 'backend/serviceAccountKey.json'.")
    # We will raise a FileNotFoundError if credentials are missing
    if not os.path.exists(FIREBASE_CRED_PATH):
        raise FileNotFoundError(f"Firebase credentials key file not found at {FIREBASE_CRED_PATH}")
    raise

# Security Configuration
JWT_SECRET = os.getenv("JWT_SECRET", "super_secret_jwt_key_123_change_in_production")
JWT_ALGORITHM = "HS256"
security = HTTPBearer()

# Embedding and LLM Configuration
from src.embeddings import EmbeddingManager
from src.vectorstore import VectorStore
from src.search import RAGRetriever
from src.pipeline import GroqLLM, AdvancedRAGPipeline

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "data/vector_store")
COLLECTION_NAME = "pdf_documents"

# Initialize modular RAG components
print("Loading SentenceTransformer and Chroma DB via modular packages...")
embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2")
vector_store = VectorStore(collection_name=COLLECTION_NAME, persist_directory=VECTOR_STORE_PATH)
retriever = RAGRetriever(vector_store=vector_store, embedding_manager=embedding_manager)
llm = GroqLLM(model_name="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)
rag_pipeline = AdvancedRAGPipeline(retriever=retriever, llm=llm)

# Pydantic Schemas
class UserRegister(BaseModel):
    username: str
    email: EmailStr
    password: str
    role: Optional[str] = "Employee" # Employee or Supervisor

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class MessageSend(BaseModel):
    message: str

# Helper functions
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))

def create_jwt_token(user_id: str, user_data: dict) -> str:
    payload = {
        "sub": user_id,
        "username": user_data["username"],
        "email": user_data["email"],
        "role": user_data.get("role", "Employee"),
        "exp": datetime.datetime.utcnow() + datetime.timedelta(days=1)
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

# RBAC Document Security Filter
def filter_documents_for_role(documents: List[Dict[str, Any]], role: str) -> List[Dict[str, Any]]:
    """
    Returns all retrieved chunks. Only restriction on Employee is that they cannot upload documents.
    """
    return documents

# RAG Query Function
def execute_rag(query: str, role: str) -> Dict[str, Any]:
    # Execute query through modular RAG pipeline
    result = rag_pipeline.query(query, top_k=5, min_score=0.0)
    
    # Filter documents if any RBAC constraints are needed
    allowed_docs = filter_documents_for_role(result["sources"], role)
    
    return {
        "answer": result["answer"],
        "sources": allowed_docs
    }

# App Routes
@app.get("/")
def read_root():
    return {"message": "Enterprise Chat API (Firestore) is running", "database": "Firestore connected"}

@app.post("/api/auth/register")
def register(user: UserRegister):
    # Check if email exists
    existing_users = db.collection("users").where("email", "==", user.email).stream()
    if any(existing_users):
        raise HTTPException(status_code=400, detail="Email is already registered")
        
    if user.role not in ["Employee", "Supervisor"]:
        raise HTTPException(status_code=400, detail="Invalid role. Must be Employee or Supervisor.")
        
    user_id = str(uuid.uuid4())
    new_user = {
        "username": user.username,
        "email": user.email,
        "password": hash_password(user.password),
        "role": user.role,
        "created_at": datetime.datetime.utcnow().isoformat()
    }
    db.collection("users").document(user_id).set(new_user)
    return {"message": "Registration successful", "role": user.role}

@app.post("/api/auth/login")
def login(user: UserLogin):
    user_stream = db.collection("users").where("email", "==", user.email).stream()
    user_doc = None
    for doc in user_stream:
        user_doc = doc
        break
        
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
            "role": user_data.get("role", "Employee")
        }
    }

@app.get("/api/auth/me")
def get_me(current_user: dict = Depends(get_current_user)):
    return {
        "username": current_user["username"],
        "email": current_user["email"],
        "role": current_user.get("role", "Employee")
    }

@app.get("/api/chats")
def get_chats(current_user: dict = Depends(get_current_user)):
    chats_stream = db.collection("chats").where("user_id", "==", current_user["id"]).stream()
        
    chats = []
    for doc in chats_stream:
        chat_data = doc.to_dict()
        chats.append({
            "id": doc.id,
            "title": chat_data.get("title", "New Chat"),
            "role": chat_data.get("role", "Employee"),
            "username": chat_data.get("username", "Unknown"),
            "updated_at": chat_data.get("updated_at", "")
        })
        
    # Sort in memory by updated_at descending
    chats.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return chats

@app.post("/api/chats/create")
def create_chat(current_user: dict = Depends(get_current_user)):
    chat_id = str(uuid.uuid4())
    new_chat = {
        "user_id": current_user["id"],
        "username": current_user["username"],
        "role": current_user.get("role", "Employee"),
        "title": "New Chat",
        "created_at": datetime.datetime.utcnow().isoformat(),
        "updated_at": datetime.datetime.utcnow().isoformat()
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
        
    # Delete nested messages first
    messages_stream = db.collection("chats").document(chat_id).collection("messages").stream()
    for msg in messages_stream:
        db.collection("chats").document(chat_id).collection("messages").document(msg.id).delete()
        
    # Delete chat document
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
            "timestamp": msg_data.get("timestamp")
        })
        
    # Sort in memory by timestamp ascending
    messages.sort(key=lambda x: x.get("timestamp", ""))
    return {
        "id": chat_ref.id,
        "title": chat_data.get("title"),
        "messages": messages
    }

@app.post("/api/chats/{chat_id}/message")
def send_chat_message(chat_id: str, data: MessageSend, current_user: dict = Depends(get_current_user)):
    chat_ref = db.collection("chats").document(chat_id).get()
    if not chat_ref.exists:
        raise HTTPException(status_code=404, detail="Chat not found")
        
    chat_data = chat_ref.to_dict()
    if chat_data["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="Forbidden")
        
    user_msg_text = data.message
    user_msg_id = str(uuid.uuid4())
    user_msg = {
        "role": "user",
        "content": user_msg_text,
        "timestamp": datetime.datetime.utcnow().isoformat()
    }
    
    # Save user message to Firestore
    db.collection("chats").document(chat_id).collection("messages").document(user_msg_id).set(user_msg)
    
    # Execute RAG matching citations and filter based on Supervisor vs Employee role
    rag_result = execute_rag(user_msg_text, current_user.get("role", "Employee"))
    
    assistant_msg_id = str(uuid.uuid4())
    assistant_msg = {
        "role": "assistant",
        "content": rag_result["answer"],
        "sources": rag_result["sources"],
        "timestamp": datetime.datetime.utcnow().isoformat()
    }
    
    # Save assistant message to Firestore
    db.collection("chats").document(chat_id).collection("messages").document(assistant_msg_id).set(assistant_msg)
    
    # Update chat title if it's currently "New Chat"
    title = chat_data.get("title", "New Chat")
    if title == "New Chat":
        words = user_msg_text.split()
        title = " ".join(words[:5]) + ("..." if len(words) > 5 else "")
        
    db.collection("chats").document(chat_id).update({
        "title": title,
        "updated_at": datetime.datetime.utcnow().isoformat()
    })
    
    # Format return to UI
    user_msg["id"] = user_msg_id
    assistant_msg["id"] = assistant_msg_id
    
    return {
        "title": title,
        "message": assistant_msg,
        "user_message": user_msg
    }

# Supervisor-only Document Ingestion Route
import io
from fastapi import UploadFile, File

@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user)
):
    # Enforce RBAC security protocol
    if current_user.get("role") != "Supervisor":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Only Supervisors are permitted to upload and ingest documents to the RAG system."
        )
        
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF documents are supported.")
        
    try:
        # Read file bytes
        file_bytes = await file.read()
        pdf_file = io.BytesIO(file_bytes)
        
        # Extract text using pypdf
        from pypdf import PdfReader
        reader = PdfReader(pdf_file)
        
        texts = []
        metadatas = []
        
        # Load splitter logic similar to RAG.ipynb
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Process each page in the PDF document
        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if not text or not text.strip():
                continue
                
            chunks = text_splitter.split_text(text)
            for chunk_idx, chunk in enumerate(chunks):
                texts.append(chunk)
                metadatas.append({
                    "source": file.filename,
                    "source_file": os.path.splitext(file.filename)[0],
                    "page": page_idx + 1,
                    "file_type": "pdf",
                    "content_length": len(chunk)
                })
                
        if not texts:
            raise HTTPException(status_code=400, detail="No readable text content found in the uploaded PDF.")
            
        # Compute sentence embeddings using modular manager
        embeddings = embedding_manager.generate_embeddings(texts)
        
        # Wrap chunks in simple document objects to feed to the VectorStore API
        class SimpleDoc:
            def __init__(self, content, metadata):
                self.page_content = content
                self.metadata = metadata
                
        simple_docs = [SimpleDoc(txt, meta) for txt, meta in zip(texts, metadatas)]
        vector_store.add_documents(simple_docs, embeddings)
        
        print(f"RBAC Ingestion: Supervisor successfully uploaded '{file.filename}' ({len(texts)} chunks added).")
        
        return {
            "message": f"Successfully ingested '{file.filename}' into the RAG system.",
            "chunks_count": len(texts),
            "pages_count": len(reader.pages)
        }
        
    except Exception as e:
        print(f"Error during document ingestion: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
