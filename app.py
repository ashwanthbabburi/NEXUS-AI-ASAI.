
import os
import sqlite3
import uuid
import logging
from datetime import datetime, timezone
from functools import wraps

from flask import (
    Flask, request, jsonify, session, render_template
)
from werkzeug.security import generate_password_hash, check_password_hash
from google import genai
from google.genai import types

# ------------------------------------------------
# CONFIGURATION
# ------------------------------------------------

app = Flask(__name__)

app.secret_key = os.environ["SECRET_KEY"]

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SECURE=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_PATH="/",
    PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 7
)

app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024

DB_PATH = os.environ.get("DB_PATH", "/var/data/nexus_ai.db")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
MODEL_NAME = os.environ.get(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = """
You are NEXUS AI ASAI, a professional and helpful AI assistant.

Your responsibilities:
1. Answer questions clearly and accurately.
2. Maintain context within the current conversation.
3. Remember relevant details from earlier messages in that conversation.
4. Give structured explanations and practical examples.
5. Help with programming, education, technology and general queries.
6. Be honest when you do not know an answer.
7. Communicate professionally and politely.
"""

logging.basicConfig(level=logging.INFO)


def now_utc():
    return datetime.now(timezone.utc).isoformat()


# ------------------------------------------------
# DATABASE
# ------------------------------------------------

def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def initialize_database():
    with get_db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
                ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_conversations_user
        ON conversations(user_id, updated_at);

        CREATE INDEX IF NOT EXISTS idx_messages_conversation
        ON messages(conversation_id, id);
        """)


initialize_database()


# ------------------------------------------------
# AUTHENTICATION
# ------------------------------------------------

def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return jsonify({"error": "Please log in first."}), 401
        return fn(*args, **kwargs)
    return wrapper


@app.route("/api/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}

    username = str(data.get("username", "")).strip()
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    if not username or not email or not password:
        return jsonify({"error": "All fields are required."}), 400

    if len(username) > 80 or len(email) > 254:
        return jsonify({"error": "Input is too long."}), 400

    if len(password) < 8:
        return jsonify({
            "error": "Password must contain at least 8 characters."
        }), 400

    if "@" not in email or "." not in email.split("@")[-1]:
        return jsonify({"error": "Enter a valid email address."}), 400

    try:
        with get_db() as conn:
            cursor = conn.execute(
                """
                INSERT INTO users
                (username, email, password_hash, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    username,
                    email,
                    generate_password_hash(password),
                    now_utc()
                )
            )
            user_id = cursor.lastrowid

        session.clear()
        session["user_id"] = user_id
        session["username"] = username
        session.permanent = True

        return jsonify({
            "message": "Registration successful.",
            "username": username
        }), 201

    except sqlite3.IntegrityError:
        return jsonify({
            "error": "This email is already registered."
        }), 409


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}

    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    with get_db() as conn:
        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()

    if not user or not check_password_hash(
        user["password_hash"], password
    ):
        return jsonify({
            "error": "Invalid email or password."
        }), 401

    session.clear()
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session.permanent = True

    return jsonify({
        "message": "Login successful.",
        "username": user["username"]
    })


@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"message": "Logged out successfully."})


@app.route("/api/me")
@login_required
def current_user():
    return jsonify({"username": session["username"]})


# ------------------------------------------------
# CONVERSATIONS
# ------------------------------------------------

@app.route("/api/conversations/new", methods=["POST"])
@login_required
def new_conversation():
    conversation_id = str(uuid.uuid4())
    timestamp = now_utc()

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO conversations
            (id, user_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                session["user_id"],
                "New conversation",
                timestamp,
                timestamp
            )
        )

    return jsonify({
        "conversation_id": conversation_id,
        "title": "New conversation"
    }), 201


@app.route("/api/conversations")
@login_required
def get_conversations():
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM conversations
            WHERE user_id = ?
            ORDER BY updated_at DESC
            """,
            (session["user_id"],)
        ).fetchall()

    return jsonify({
        "conversations": [dict(row) for row in rows]
    })


@app.route("/api/conversations/<conversation_id>")
@login_required
def load_conversation(conversation_id):
    with get_db() as conn:
        conversation = conn.execute(
            """
            SELECT id, title FROM conversations
            WHERE id = ? AND user_id = ?
            """,
            (conversation_id, session["user_id"])
        ).fetchone()

        if not conversation:
            return jsonify({"error": "Conversation not found."}), 404

        messages = conn.execute(
            """
            SELECT role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,)
        ).fetchall()

    return jsonify({
        "conversation": dict(conversation),
        "messages": [dict(row) for row in messages]
    })


# ------------------------------------------------
# GEMINI MEMORY
# ------------------------------------------------

def generate_gemini_reply(conversation_id, user_message):
    with get_db() as conn:
        history = conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC
            LIMIT 12
            """,
            (conversation_id,)
        ).fetchall()

    history = list(reversed(history))
    contents = []

    for item in history:
        contents.append(
            types.Content(
                role=item["role"],
                parts=[types.Part.from_text(text=item["content"])]
            )
        )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)]
        )
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.4,
            max_output_tokens=800
        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text.strip()


# ------------------------------------------------
# CHAT API
# ------------------------------------------------

@app.route("/api/chat", methods=["POST"])
@login_required
def chat():
    data = request.get_json(silent=True) or {}

    conversation_id = str(
        data.get("conversation_id", "")
    ).strip()

    user_message = str(data.get("message", "")).strip()

    if not conversation_id or not user_message:
        return jsonify({
            "error": "Conversation ID and message are required."
        }), 400

    if len(user_message) > 10000:
        return jsonify({"error": "Message is too long."}), 400

    with get_db() as conn:
        conversation = conn.execute(
            """
            SELECT id, title FROM conversations
            WHERE id = ? AND user_id = ?
            """,
            (conversation_id, session["user_id"])
        ).fetchone()

    if not conversation:
        return jsonify({"error": "Conversation not found."}), 404

    try:
        answer = generate_gemini_reply(
            conversation_id,
            user_message
        )

        timestamp = now_utc()

        with get_db() as conn:
            conn.execute(
                """
                INSERT INTO messages
                (conversation_id, role, content, created_at)
                VALUES (?, 'user', ?, ?)
                """,
                (conversation_id, user_message, timestamp)
            )

            conn.execute(
                """
                INSERT INTO messages
                (conversation_id, role, content, created_at)
                VALUES (?, 'model', ?, ?)
                """,
                (conversation_id, answer, timestamp)
            )

            if conversation["title"] == "New conversation":
                title = user_message[:45]
                if len(user_message) > 45:
                    title += "..."

                conn.execute(
                    "UPDATE conversations SET title = ? WHERE id = ?",
                    (title, conversation_id)
                )

            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, conversation_id)
            )

        return jsonify({
            "reply": answer,
            "conversation_id": conversation_id
        })

    except Exception:
        app.logger.exception("Gemini request failed")
        return jsonify({
            "error": "AI service is temporarily unavailable. Please try again."
        }), 503


# ------------------------------------------------
# HEALTH AND HOME
# ------------------------------------------------

@app.route("/health")
def health():
    try:
        with get_db() as conn:
            conn.execute("SELECT 1").fetchone()

        return jsonify({
            "status": "online",
            "application": "NEXUS AI ASAI",
            "database": "connected"
        })

    except Exception:
        app.logger.exception("Health check failed")
        return jsonify({"status": "error"}), 503


@app.route("/")
def home():
    return render_template("index.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    app.run(host="0.0.0.0", port=port)
