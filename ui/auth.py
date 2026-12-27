"""Sign-in for the hosted app: email and password, and the owner approves every account.

Nothing here does anything unless DATA_KITCHEN_HOSTED=1, so running the app on your own computer
stays exactly as it was: no login, and everything allowed.

Who can do what once hosted:
  * anyone can ask for access (email and password); they can use nothing until the owner approves them;
  * an approved user can use every cleaning step, with their own Kaggle key and their own MongoDB link;
  * the owner (ADMIN_EMAIL, ADMIN_PASSWORD) can also run custom Python code, use the server's default
    MongoDB, and approve, block or remove people at /admin.
The server's own Kaggle key is never used for anyone.
"""
import contextlib
import json
import os
import re
import secrets
import sqlite3
import tempfile
import threading
import time
from collections import defaultdict, deque
from datetime import timedelta
from pathlib import Path

from flask import Blueprint, g, jsonify, redirect, render_template, request, session
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash

ROOT = Path(__file__).resolve().parent.parent
bp = Blueprint("auth", __name__)

PUBLIC = {"static", "auth.login_page", "auth.login", "auth.signup", "auth.health"}
ADMIN_ONLY = {"auth.admin_page", "auth.users", "auth.manage"}
EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,}$")
MIN_PASSWORD, MIN_ADMIN_PASSWORD = 10, 12
LOGIN_FAILURES, LOCK_SECONDS = 5, 15 * 60
SIGNUPS_PER_HOUR, MAX_PENDING = 5, 200
REQUESTS_PER_MINUTE = 240
SESSION_HOURS = 12

_lock = threading.Lock()
_failures = defaultdict(deque)   # "ip:1.2.3.4" or "email:a@b.c" -> times of failed sign-ins
_signups = defaultdict(deque)    # ip -> times of access requests
_requests = defaultdict(deque)   # email -> times of recent requests
_dummy = []


def hosted():
    return os.getenv("DATA_KITCHEN_HOSTED") == "1"


def data_dir():
    """Where the list of people lives. Free Hugging Face disk is wiped on restart; /data (persistent storage) is not."""
    if os.getenv("DATA_KITCHEN_DATA"):
        return Path(os.environ["DATA_KITCHEN_DATA"])
    if os.access("/data", os.W_OK):
        return Path("/data")
    return ROOT / "instance" if os.access(ROOT, os.W_OK) else Path(tempfile.gettempdir()) / "data-kitchen"


# ---------- the list of people ----------

def _connect():
    path = data_dir() / "users.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists()
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS users (
        email TEXT PRIMARY KEY, name TEXT NOT NULL DEFAULT '', hash TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending', role TEXT NOT NULL DEFAULT 'user',
        version INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL, last_login REAL)""")
    if fresh:
        os.chmod(path, 0o600)
    return con


def _rows(sql, *args):
    with contextlib.closing(_connect()) as con:
        return [dict(row) for row in con.execute(sql, args).fetchall()]


def _run(sql, *args):
    with contextlib.closing(_connect()) as con, con:
        return con.execute(sql, args).rowcount


def _user(email):
    rows = _rows("SELECT * FROM users WHERE email = ?", email)
    return rows[0] if rows else None


def _email(value):
    value = (value or "").strip().lower()
    if len(value) > 254 or not EMAIL.match(value):
        raise ValueError("Enter a valid email address")
    return value


def _password(value):
    if not MIN_PASSWORD <= len(value or "") <= 200:
        raise ValueError(f"The password needs at least {MIN_PASSWORD} characters")
    return value


# ---------- limits ----------

def _recent(table, key, seconds):
    now, times = time.time(), table[key]
    while times and now - times[0] > seconds:
        times.popleft()
    return times


def _locked(*keys):
    with _lock:
        waits = [LOCK_SECONDS - (time.time() - _recent(_failures, key, LOCK_SECONDS)[0])
                 for key in keys if len(_recent(_failures, key, LOCK_SECONDS)) >= LOGIN_FAILURES]
    return max(waits) if waits else 0


def _failed(*keys):
    with _lock:
        for key in keys:
            _failures[key].append(time.time())


def _allowed(table, key, limit, seconds):
    with _lock:
        times = _recent(table, key, seconds)
        if len(times) >= limit:
            return False
        times.append(time.time())
        return True


# ---------- who is asking ----------

def current_user():
    email = session.get("email")
    if not email:
        return None
    user = _user(email)
    if user is None or user["status"] != "approved" or session.get("v") != user["version"]:
        session.clear()  # blocked, removed or password changed: old cookies stop working at once
        return None
    return user


def email():
    user = getattr(g, "user", None)
    return user["email"] if hosted() and user else None


def is_admin():
    """True on your own computer; on the server only for the owner."""
    if not hosted():
        return True
    user = getattr(g, "user", None)
    return bool(user and user["role"] == "admin")


def page_context():
    return {"hosted": hosted(), "admin": is_admin(), "email": email() or ""}


def _step_names(raw):
    try:
        steps = json.loads(raw)
    except ValueError:
        return []
    names = []
    for step in steps if isinstance(steps, list) else []:
        if isinstance(step, str):
            names.append(step)
        elif isinstance(step, (list, tuple)) and step:
            names.append(step[0])
        elif isinstance(step, dict):
            names.append(step.get("name"))
    return names


def gate():
    """Runs before every request when hosted: sign in first, then the owner-only rules."""
    if not hosted():
        # On your own computer there are no accounts, so the account routes do not exist.
        if (request.endpoint or "").startswith("auth.") and request.endpoint not in ("auth.login_page", "auth.health"):
            return jsonify(error="Not found"), 404
        return None
    request.host  # Flask only checks the Host header when it is read; this refuses one that is not trusted
    g.user = None
    if request.endpoint in PUBLIC:
        return None
    user = g.user = current_user()
    if user is None:
        if request.path.startswith("/api/"):
            return jsonify(error="Please sign in again", login=True), 401
        return redirect("/login")
    if request.method == "POST" and not _allowed(_requests, user["email"], REQUESTS_PER_MINUTE, 60):
        return jsonify(error="Too many requests; wait a moment"), 429
    if request.endpoint in ADMIN_ONLY and user["role"] != "admin":
        return jsonify(error="Only the owner can do this"), 403
    if request.method == "POST" and user["role"] != "admin" and "custom" in _step_names(request.form.get("steps", "[]")):
        return jsonify(error="Custom Python steps are only available to the owner of this server"), 403
    return None


def headers(response):
    if hosted():
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
        # Hugging Face shows a Space inside its own page, so that one site may frame this.
        response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'self' https://huggingface.co https://*.hf.space")
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
    return response


# ---------- setting up ----------

def configure(app):
    """Apply the hosted settings. Refuses to start if the owner's secrets are missing or weak."""
    secret, admin, password = os.getenv("SECRET_KEY", ""), os.getenv("ADMIN_EMAIL", ""), os.getenv("ADMIN_PASSWORD", "")
    if len(secret) < 32:
        raise RuntimeError("Set SECRET_KEY to a random string of at least 32 characters")
    admin = _email(admin) if admin else ""
    if not admin:
        raise RuntimeError("Set ADMIN_EMAIL to your own email address")
    if len(password) < MIN_ADMIN_PASSWORD:
        raise RuntimeError(f"Set ADMIN_PASSWORD to at least {MIN_ADMIN_PASSWORD} characters")
    for name in [n for n in os.environ if n.startswith("KAGGLE")]:
        del os.environ[name]  # the server's own Kaggle key is never used for anyone

    app.secret_key = secret
    app.config.update(
        SESSION_COOKIE_NAME="dk_session", SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.getenv("DATA_KITCHEN_INSECURE_COOKIES") != "1",  # only for trying it over http
        PERMANENT_SESSION_LIFETIME=timedelta(hours=SESSION_HOURS),
        TRUSTED_HOSTS=["localhost", "127.0.0.1", ".hf.space",
                       *[h.strip() for h in os.getenv("DATA_KITCHEN_HOSTS", "").split(",") if h.strip()]],
        MAX_CONTENT_LENGTH=int(os.getenv("DATA_KITCHEN_MAX_UPLOAD_MB", "200")) * 1024 * 1024)
    if not getattr(app, "_behind_proxy", False):
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)  # the real visitor address, for limits
        app._behind_proxy = True

    row = _user(admin)
    if row is None:
        _run("INSERT INTO users (email, name, hash, status, role, created) VALUES (?, 'Owner', ?, 'approved', 'admin', ?)",
             admin, generate_password_hash(password), time.time())
    elif not check_password_hash(row["hash"], password):
        _run("UPDATE users SET hash = ?, version = version + 1 WHERE email = ?", generate_password_hash(password), admin)
    _run("UPDATE users SET role = 'user' WHERE role = 'admin' AND email <> ?", admin)
    _run("UPDATE users SET role = 'admin', status = 'approved' WHERE email = ?", admin)


def init_app(app):
    app.register_blueprint(bp)
    app.before_request(gate)
    app.after_request(headers)
    if hosted():
        configure(app)


# ---------- pages and the sign-in routes ----------

def _field(name):
    return request.form.get(name, "").strip()


@bp.get("/healthz")
def health():
    return "ok"


@bp.get("/login")
def login_page():
    if not hosted():
        return redirect("/")
    if current_user():
        return redirect("/")
    return render_template("login.html")


@bp.get("/admin")
def admin_page():
    return render_template("admin.html", **page_context())


@bp.post("/api/auth/login")
def login():
    mail, password = _email(_field("email")), request.form.get("password", "")
    where = request.remote_addr or "unknown"
    wait = _locked(f"ip:{where}", f"email:{mail}")
    if wait:
        return jsonify(error=f"Too many wrong attempts. Try again in {int(wait // 60) + 1} minutes."), 429
    user = _user(mail)
    if not _dummy:
        _dummy.append(generate_password_hash(secrets.token_hex(8)))
    right = check_password_hash(user["hash"] if user else _dummy[0], password) and user is not None
    if not right:
        _failed(f"ip:{where}", f"email:{mail}")
        return jsonify(error="Wrong email or password"), 401
    if user["status"] == "pending":
        return jsonify(error="Your request is waiting for the owner's approval.", pending=True), 403
    if user["status"] != "approved":
        return jsonify(error="This account has been blocked."), 403
    session.clear()
    session.permanent = True
    session["email"], session["v"] = user["email"], user["version"]
    _run("UPDATE users SET last_login = ? WHERE email = ?", time.time(), mail)
    return jsonify(ok=True, role=user["role"])


@bp.post("/api/auth/signup")
def signup():
    mail, password = _email(_field("email")), _password(request.form.get("password", ""))
    name = re.sub(r"[\x00-\x1f<>]", "", re.sub(r"<[^>]*>", "", _field("name"))).strip()[:80]  # no markup
    if not _allowed(_signups, request.remote_addr or "unknown", SIGNUPS_PER_HOUR, 3600):
        return jsonify(error="Too many requests from this address. Try again later."), 429
    if _rows("SELECT COUNT(*) AS n FROM users WHERE status = 'pending'")[0]["n"] >= MAX_PENDING:
        return jsonify(error="Access requests are closed for now."), 503
    hashed = generate_password_hash(password)  # always done, so a taken email takes as long as a new one
    try:
        _run("INSERT INTO users (email, name, hash, created) VALUES (?, ?, ?, ?)", mail, name, hashed, time.time())
    except sqlite3.IntegrityError:
        pass  # already known; say nothing about it
    return jsonify(ok=True, message="Request sent. You can sign in once the owner approves it.")


@bp.post("/api/auth/logout")
def logout():
    session.clear()
    return jsonify(ok=True)


@bp.post("/api/auth/password")
def change_password():
    user = g.user
    if not check_password_hash(user["hash"], request.form.get("current", "")):
        return jsonify(error="The current password is wrong"), 403
    new = _password(request.form.get("new", ""))
    if user["role"] == "admin":
        raise ValueError("The owner's password is set in the server's secrets (ADMIN_PASSWORD)")
    _run("UPDATE users SET hash = ?, version = version + 1 WHERE email = ?", generate_password_hash(new), user["email"])
    session["v"] = user["version"] + 1
    return jsonify(ok=True)


# ---------- the owner's page ----------

@bp.get("/api/admin/users")
def users():
    rows = _rows("SELECT email, name, status, role, created, last_login FROM users")
    order = {"pending": 0, "approved": 1, "blocked": 2}
    return jsonify(users=sorted(rows, key=lambda r: (order.get(r["status"], 3), -r["created"])))


@bp.post("/api/admin/users")
def manage():
    mail, action = _email(_field("email")), _field("action")
    user = _user(mail)
    if user is None:
        raise ValueError("No such person")
    if user["role"] == "admin":
        raise ValueError("The owner's account cannot be changed here")
    if action == "approve":
        _run("UPDATE users SET status = 'approved' WHERE email = ?", mail)
    elif action == "block":
        _run("UPDATE users SET status = 'blocked', version = version + 1 WHERE email = ?", mail)
    elif action == "delete":
        _run("DELETE FROM users WHERE email = ?", mail)
    elif action == "reset":
        temporary = secrets.token_urlsafe(9)
        _run("UPDATE users SET hash = ?, version = version + 1 WHERE email = ?", generate_password_hash(temporary), mail)
        return jsonify(ok=True, password=temporary)  # shown once; send it to them
    else:
        raise ValueError("Unknown action")
    return jsonify(ok=True)
