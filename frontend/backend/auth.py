"""
auth.py
-------
Lightweight session-based authentication for the Forecast Station.

Not meant to be production-grade identity infrastructure -- there's no
database, just an in-memory user store that resets when the server
restarts. It exists so the dashboard can sit behind a login screen with:

  - Email + password sign in
  - Email + password sign up (creates a new in-memory account)
  - "Continue as guest" (no account needed, limited label only)
  - Session cookie persistence via Flask's signed session cookie

Swap `USERS` for a real database (and add password reset, email
verification, etc.) before using this anywhere real users touch it.
"""

from functools import wraps
from flask import session, jsonify
from werkzeug.security import generate_password_hash, check_password_hash

# In-memory demo account: demo@forecaststation.in / demo1234
USERS = {
    "demo@forecaststation.in": {
        "name": "Demo Account",
        "password_hash": generate_password_hash("demo1234"),
    }
}


def create_user(email: str, password: str, name: str) -> tuple[bool, str]:
    email = email.strip().lower()
    if not email or "@" not in email:
        return False, "Enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if email in USERS:
        return False, "An account with this email already exists."

    USERS[email] = {
        "name": name.strip() or email.split("@")[0],
        "password_hash": generate_password_hash(password),
    }
    return True, "Account created."


def verify_user(email: str, password: str) -> tuple[bool, str]:
    email = email.strip().lower()
    user = USERS.get(email)
    if not user or not check_password_hash(user["password_hash"], password):
        return False, "Incorrect email or password."
    return True, "Signed in."


def start_session(email: str, guest: bool = False):
    if guest:
        session["user"] = {"name": "Guest", "email": None, "guest": True}
    else:
        email = email.strip().lower()
        session["user"] = {"name": USERS[email]["name"], "email": email, "guest": False}


def current_user():
    return session.get("user")


def end_session():
    session.pop("user", None)


def login_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not current_user():
            return jsonify({"error": "Sign in required."}), 401
        return view_func(*args, **kwargs)

    return wrapped
