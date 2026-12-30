import os
import json
import datetime
import bcrypt
import uuid
from dotenv import load_dotenv

# Firebase Admin Imports
import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1.base_query import FieldFilter

# Load env variables
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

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
    print("Firestore connected for seeding.")
except Exception as e:
    print(f"CRITICAL: Failed to initialize Firebase: {e}")
    print("Please place your Firebase 'serviceAccountKey.json' in 'backend/serviceAccountKey.json'.")
    if not FIREBASE_CRED_JSON and not os.path.exists(FIREBASE_CRED_PATH):
        raise FileNotFoundError(f"Firebase credentials key file not found at {FIREBASE_CRED_PATH}")
    raise

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def seed_users():
    print("Starting user seeding...")
    
    # Define seed users
    seed_data = [
        {
            "username": "Supervisor User",
            "email": "supervisor@company.com",
            "password": hash_password("supervisor123"),
            "role": "Supervisor",
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()
        },
        {
            "username": "Standard Employee",
            "email": "employee@company.com",
            "password": hash_password("employee123"),
            "role": "Employee",
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()
        }
    ]
    
    for user_info in seed_data:
        # Check if email already exists in Firestore
        existing_users = db.collection("users").where(filter=FieldFilter("email", "==", user_info["email"])).stream()
        user_list = list(existing_users)
        
        if not user_list:
            user_id = str(uuid.uuid4())
            db.collection("users").document(user_id).set(user_info)
            print(f"Seeded user: {user_info['username']} ({user_info['email']}) with role {user_info['role']}")
        else:
            # Update credentials for existing user to ensure consistency
            user_doc = user_list[0]
            db.collection("users").document(user_doc.id).update({
                "password": user_info["password"],
                "role": user_info["role"],
                "username": user_info["username"]
            })
            print(f"Updated credentials for existing user: {user_info['username']} ({user_info['email']})")

    print("Firestore user seeding completed successfully!")

if __name__ == "__main__":
    seed_users()
