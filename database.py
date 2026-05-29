"""
database.py — SQLite database setup and helper functions

WHY SQLITE?
- Zero setup, no separate server needed
- Single file (crime_analytics.db) stored in your project folder
- Perfect for a mini project / local demo
- Can swap to MySQL/PostgreSQL later with minimal changes
"""

import sqlite3
import hashlib
import os

DB_PATH = 'crime_analytics.db'


# ─────────────────────────────────────────────────────────────
# PASSWORD HASHING
# We never store plain-text passwords. We hash them with SHA-256.
# When a user logs in, we hash what they typed and compare hashes.
# ─────────────────────────────────────────────────────────────
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


# ─────────────────────────────────────────────────────────────
# GET CONNECTION
# Every function opens its own connection and closes it after.
# ─────────────────────────────────────────────────────────────
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # lets us access columns by name
    return conn


# ─────────────────────────────────────────────────────────────
# INITIALISE DATABASE
# Creates the users table if it doesn't already exist.
# Call this once when the app starts.
# ─────────────────────────────────────────────────────────────
def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name    TEXT    NOT NULL,
            username     TEXT    NOT NULL UNIQUE,
            email        TEXT    NOT NULL UNIQUE,
            password     TEXT    NOT NULL,
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Insert a default admin account if no users exist yet
    cursor.execute('SELECT COUNT(*) FROM users')
    if cursor.fetchone()[0] == 0:
        cursor.execute('''
            INSERT INTO users (full_name, username, email, password)
            VALUES (?, ?, ?, ?)
        ''', ('Admin User', 'admin', 'admin@crime.ai', hash_password('admin123')))
        print('✅ Default admin created — username: admin | password: admin123')

    conn.commit()
    conn.close()
    print(f'✅ Database ready at: {os.path.abspath(DB_PATH)}')


# ─────────────────────────────────────────────────────────────
# REGISTER USER
# Returns (True, 'success') or (False, 'error reason')
# ─────────────────────────────────────────────────────────────
def register_user(full_name, username, email, password):
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO users (full_name, username, email, password)
            VALUES (?, ?, ?, ?)
        ''', (full_name, username, email, hash_password(password)))
        conn.commit()
        conn.close()
        return True, 'Registration successful'
    except sqlite3.IntegrityError as e:
        if 'username' in str(e):
            return False, 'Username already taken'
        elif 'email' in str(e):
            return False, 'Email already registered'
        return False, 'Registration failed'


# ─────────────────────────────────────────────────────────────
# LOGIN USER
# Returns (True, user_dict) or (False, 'error reason')
# ─────────────────────────────────────────────────────────────
def login_user(username, password):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT * FROM users WHERE username = ? AND password = ?',
        (username, hash_password(password))
    )
    user = cursor.fetchone()
    conn.close()

    if user:
        return True, dict(user)
    return False, 'Invalid username or password'


# ─────────────────────────────────────────────────────────────
# GET ALL USERS  (optional — for admin/debug)
# ─────────────────────────────────────────────────────────────
def get_all_users():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT id, full_name, username, email, created_at FROM users')
    users = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return users
