<p align="center">
  <img src="frontend/public/favicon.svg" width="80" alt="Enterprise Knowledge System Logo"/>
</p>

<h1 align="center">Enterprise Knowledge System</h1>

<p align="center">
  <strong>A production-grade, AI-powered knowledge assistant for enterprise policy &amp; handbook retrieval</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Firebase-FFCA28?style=for-the-badge&logo=firebase&logoColor=black" alt="Firebase"/>
  <img src="https://img.shields.io/badge/Groq-LLaMA_3.3_70B-FF6600?style=for-the-badge" alt="Groq LLM"/>
  <img src="https://img.shields.io/badge/Vite-8-646CFF?style=for-the-badge&logo=vite&logoColor=white" alt="Vite"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License"/>
  <img src="https://img.shields.io/badge/Status-Production_Ready-brightgreen?style=flat-square" alt="Status"/>
  <img src="https://img.shields.io/badge/RAG-ChromaDB_Vector_Search-purple?style=flat-square" alt="RAG"/>
</p>

---

## ✨ Overview

**Enterprise Knowledge System** is a modular **Retrieval-Augmented Generation (RAG)** chatbot built for enterprise environments. It enables employees and supervisors to query company policies, handbooks, and internal documents through a natural language chat interface — powered by **Groq LLaMA 3.3 70B** and **ChromaDB** vector search.

### Key Highlights

- 🤖 **AI-Powered Chat** — Natural language Q&A over enterprise documents with real-time LLM responses
- 📄 **Multi-Format Ingestion** — Upload PDFs, and the system automatically chunks, embeds, and indexes them
- 🔐 **Role-Based Access Control** — JWT-authenticated sessions with Supervisor and Employee clearance levels
- 📎 **Interactive Citations** — Every response links back to the exact source document and page number
- 💬 **Persistent Chat History** — All conversations are stored in Firebase Firestore with full session management
- 🎨 **Gemini-Inspired UI** — A polished, dark-themed React frontend with typing indicators, collapsible sidebar, and citation drawers

---

## 📸 Screenshots

### Login — Clearance Card Authentication
The landing page features a role-based authentication card supporting Supervisor and Employee sign-in.

![Login Page](docs/screenshots/login_page.png)

### Supervisor View — Document Ingestion Console
Supervisors can upload PDFs to the RAG knowledge base and query the chatbot with interactive, clickable citation tags.

![Supervisor View](docs/screenshots/query_supervisor.png)

### Employee View — Policy Query Interface
Employees can query all ingested handbooks and view source citations, but the upload console is hidden and API-blocked.

![Employee View](docs/screenshots/query_employee.png)

---

## 🏗️ Architecture

The system is split into three layers: a **modular Python RAG package**, a **FastAPI backend**, and a **React + Vite frontend**.

```mermaid
graph TD
    subgraph Frontend
        Client["⚛️ React 19 + Vite 8"]
    end

    subgraph Backend
        API["⚡ FastAPI Server"]
        Auth["🔐 JWT Authentication"]
        RBAC["🛡️ Role-Based Access Control"]
    end

    subgraph AI Pipeline
        Embed["🧠 SentenceTransformer<br/>all-MiniLM-L6-v2"]
        Chroma["📦 ChromaDB<br/>Vector Store"]
        LLM["🤖 Groq<br/>LLaMA 3.3 70B"]
    end

    subgraph Storage
        Firestore["☁️ Firebase<br/>Cloud Firestore"]
    end

    Client <-->|"HTTP REST + JWT"| API
    API --> Auth
    API --> RBAC
    API -->|"Query Embedding"| Embed
    Embed <-->|"Vector Search"| Chroma
    API -->|"Prompt + Context"| LLM
    API <-->|"Users, Chats, Messages"| Firestore
```

---

## 🧩 Project Structure

```
Enterprise-Knowledge-System/
│
├── src/                          # Modular RAG Package
│   ├── __init__.py
│   ├── data_loader.py            # Multi-format document parser (PDF, CSV, TXT, Excel, JSON, DOCX)
│   ├── embeddings.py             # SentenceTransformer embedding manager
│   ├── vectorstore.py            # ChromaDB collection & persistence manager
│   ├── search.py                 # RAG retriever with similarity scoring
│   └── pipeline.py               # Groq LLM orchestrator with citation formatting
│
├── backend/                      # FastAPI Backend Server
│   ├── main.py                   # REST API: Auth, Chat CRUD, RAG query, PDF ingestion
│   └── seed.py                   # Firestore user seeding script
│
├── frontend/                     # React + Vite Frontend
│   ├── src/
│   │   ├── App.jsx               # Main application (chat UI, auth, sidebar, citations)
│   │   ├── App.css               # Component styles
│   │   ├── index.css             # Global styles & design tokens
│   │   └── main.jsx              # React entry point
│   ├── public/                   # Static assets (favicon, icons)
│   ├── index.html                # HTML entry point
│   ├── package.json              # Node.js dependencies
│   └── vite.config.js            # Vite configuration
│
├── notebooks/
│   └── RAG.ipynb                 # Original prototype notebook
│
├── data/                         # Vector store persistence directory
├── docs/screenshots/             # UI screenshots for documentation
├── .env                          # Environment variables (not committed)
├── requirement.txt               # Python dependencies
├── pyproject.toml                # Python project configuration
└── README.md
```

---

## 🔒 Role-Based Access Control (RBAC)

The application enforces strict access control at both the **UI layer** and the **API routing layer**:

| Capability | Employee | Supervisor |
| :--- | :---: | :---: |
| Query chatbot with natural language | ✅ | ✅ |
| View AI-generated citations | ✅ | ✅ |
| Inspect source document snippets | ✅ | ✅ |
| Create, view, and delete **own** chats | ✅ | ✅ |
| Access other users' conversations | ❌ | ❌ |
| Upload & ingest PDF documents | ❌ | ✅ |

> **Chat Isolation Protocol:** All chat sessions are user-scoped. The backend verifies ownership on every read, write, and delete request. Even Supervisors cannot view other employees' conversations.

---

## 💾 Firestore Data Schema

```
📁 /users/{user_id}
  ├── username: "Supervisor User"
  ├── email: "supervisor@company.com"
  ├── password: "$2b$12$...[BCrypt Hash]"
  ├── role: "Supervisor"
  └── created_at: "2026-07-08T11:45:00Z"

📁 /chats/{chat_id}
  ├── user_id: "{user_id}"
  ├── username: "Supervisor User"
  ├── role: "Supervisor"
  ├── title: "Sick leave policy"
  ├── created_at: "2026-07-08T11:45:00Z"
  ├── updated_at: "2026-07-08T11:45:30Z"
  │
  └── 📁 /messages/{message_id}          ← Subcollection
        ├── role: "user" | "assistant"
        ├── content: "What is the sick leave policy?"
        ├── timestamp: "2026-07-08T11:45:10Z"
        └── sources: [{source, page, score, preview}, ...]
```

---

## 🚀 Getting Started

### Prerequisites

| Tool | Version | Purpose |
| :--- | :--- | :--- |
| Python | 3.12+ | Backend & RAG pipeline |
| Node.js | 18+ | Frontend dev server |
| npm | 9+ | Package management |
| Groq API Key | — | LLM inference ([console.groq.com](https://console.groq.com/)) |
| Firebase Project | — | Firestore database & service account key |

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/devachat/Enterprise-Knowledge-System.git
cd Enterprise-Knowledge-System
```

### 2️⃣ Environment Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY="your_groq_api_key_here"
FIREBASE_CREDENTIALS_PATH="backend/serviceAccountKey.json"
```

### 3️⃣ Firebase Setup

1. Go to the [Firebase Console](https://console.firebase.google.com/) → **Project Settings** → **Service Accounts**
2. Click **Generate New Private Key**
3. Save the downloaded JSON as `backend/serviceAccountKey.json`

### 4️⃣ Install Python Dependencies & Seed Database

```bash
# Install dependencies
pip install -r requirement.txt

# Seed default user accounts into Firestore
python backend/seed.py
```

This creates two default accounts:

| Role | Email | Password |
| :--- | :--- | :--- |
| **Supervisor** | `supervisor@company.com` | `supervisor123` |
| **Employee** | `employee@company.com` | `employee123` |

### 5️⃣ Start the Backend

```bash
python backend/main.py
```

The FastAPI server starts at **`http://localhost:8000`**. Interactive docs available at [`/docs`](http://localhost:8000/docs).

### 6️⃣ Start the Frontend

```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser.

---

## 🔌 API Reference

| Method | Endpoint | Auth | Description |
| :---: | :--- | :---: | :--- |
| `POST` | `/api/auth/register` | ❌ | Register a new user account |
| `POST` | `/api/auth/login` | ❌ | Authenticate and receive JWT token |
| `GET` | `/api/auth/me` | 🔐 | Get current user profile |
| `GET` | `/api/chats` | 🔐 | List all chats for the authenticated user |
| `POST` | `/api/chats/create` | 🔐 | Create a new chat session |
| `GET` | `/api/chats/{id}` | 🔐 | Get chat messages (ownership verified) |
| `DELETE` | `/api/chats/{id}` | 🔐 | Delete a chat (ownership verified) |
| `POST` | `/api/chats/{id}/message` | 🔐 | Send a message and receive RAG response |
| `POST` | `/api/documents/upload` | 🛡️ | Upload PDF for ingestion (**Supervisor only**) |

---

## 🛠️ Tech Stack

<table>
  <tr>
    <th>Layer</th>
    <th>Technology</th>
    <th>Purpose</th>
  </tr>
  <tr>
    <td rowspan="2"><strong>Frontend</strong></td>
    <td>React 19</td>
    <td>UI components & state management</td>
  </tr>
  <tr>
    <td>Vite 8</td>
    <td>Build tool & HMR dev server</td>
  </tr>
  <tr>
    <td rowspan="3"><strong>Backend</strong></td>
    <td>FastAPI</td>
    <td>REST API framework</td>
  </tr>
  <tr>
    <td>PyJWT + BCrypt</td>
    <td>Authentication & password hashing</td>
  </tr>
  <tr>
    <td>Firebase Admin SDK</td>
    <td>Firestore database client</td>
  </tr>
  <tr>
    <td rowspan="3"><strong>AI / ML</strong></td>
    <td>Groq (LLaMA 3.3 70B)</td>
    <td>Large Language Model inference</td>
  </tr>
  <tr>
    <td>SentenceTransformer (all-MiniLM-L6-v2)</td>
    <td>Document & query embedding</td>
  </tr>
  <tr>
    <td>ChromaDB</td>
    <td>Vector similarity search & storage</td>
  </tr>
  <tr>
    <td><strong>Storage</strong></td>
    <td>Firebase Cloud Firestore</td>
    <td>User profiles, chat history, messages</td>
  </tr>
</table>

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  Built with ❤️ using FastAPI, React, ChromaDB, and Groq
</p>
