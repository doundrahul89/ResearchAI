
import sqlite3
import json

from pathlib import Path
from contextlib import contextmanager


DB_PATH = Path(__file__).with_name("researchai.db")


@contextmanager
def get_connection():

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


def init_db():

    with get_connection() as conn:

        conn.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            document_id TEXT NOT NULL,
            document_name TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            metadata TEXT DEFAULT '{}',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (conversation_id)
            REFERENCES conversations(id)
            ON DELETE CASCADE
        );
        """)


def create_chat(title, document_id, document_name):

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT INTO conversations
            (title, document_id, document_name)
            VALUES (?, ?, ?)
        """, (
            title,
            document_id,
            document_name
        ))

        return cursor.lastrowid


def save_message(chat_id, message):

    metadata = {
        key: value
        for key, value in message.items()
        if key not in ["role", "content"]
    }

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO messages
            (conversation_id, role, content, metadata)
            VALUES (?, ?, ?, ?)
        """, (
            chat_id,
            message["role"],
            message["content"],
            json.dumps(metadata)
        ))


def get_chats(document_id=None):

    with get_connection() as conn:

        if document_id:

            rows = conn.execute("""
                SELECT * FROM conversations
                WHERE document_id = ?
                ORDER BY id DESC
            """, (document_id,)).fetchall()

        else:

            rows = conn.execute("""
                SELECT * FROM conversations
                ORDER BY id DESC
            """).fetchall()

        return [dict(row) for row in rows]


def load_messages(chat_id):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT role, content, metadata
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
        """, (chat_id,)).fetchall()

        messages = []

        for row in rows:

            message = {
                "role": row["role"],
                "content": row["content"]
            }

            message.update(
                json.loads(row["metadata"] or "{}")
            )

            messages.append(message)

        return messages


def rename_chat(chat_id, title):

    with get_connection() as conn:

        conn.execute("""
            UPDATE conversations
            SET title = ?
            WHERE id = ?
        """, (title, chat_id))


def delete_chat(chat_id):

    with get_connection() as conn:

        conn.execute("""
            DELETE FROM conversations
            WHERE id = ?
        """, (chat_id,))
