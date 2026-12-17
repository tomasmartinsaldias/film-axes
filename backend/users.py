"""Lightweight optional user accounts (scrypt + HMAC token + SQLite local / Turso prod)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import httpx
from fastapi.concurrency import run_in_threadpool

from backend.config import (
    AUTH_SECRET_FILE,
    AUTH_TOKEN_TTL_SECONDS,
    MAX_USER_STATE_BYTES,
    ROOT_DIR,
    TURSO_AUTH_TOKEN,
    TURSO_DATABASE_URL,
    USERS_DB_PATH,
)

USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,32}$")
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32

_CREATE_USERS_SQL = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    state_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
""".strip()


class UsernameTakenError(Exception):
    """Raised when registering a username that already exists."""


class StateTooLargeError(ValueError):
    """Raised when serialized user state exceeds MAX_USER_STATE_BYTES."""


@dataclass(frozen=True)
class UserRecord:
    username: str
    password_hash: str
    state: dict[str, Any]
    updated_at: str


class UserStore(Protocol):
    async def init(self) -> None: ...
    async def get_user(self, username: str) -> UserRecord | None: ...
    async def create_user(self, username: str, password_hash: str, state: dict[str, Any]) -> UserRecord: ...
    async def update_state(self, username: str, state: dict[str, Any]) -> UserRecord | None: ...


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_username(raw: str) -> str:
    clean = " ".join(raw.strip().lower().split())
    if len(clean) < 2 or len(clean) > 64:
        raise ValueError("Escribí un usuario o email (entre 2 y 64 caracteres).")
    return clean


def validate_password(raw: str) -> str:
    if (
        len(raw) < 6
        or len(raw) > 128
        or not any(c.isupper() for c in raw)
        or not any(c.islower() for c in raw)
        or not any(c.isdigit() for c in raw)
    ):
        raise ValueError(
            "La contraseña debe tener mínimo 6 caracteres, una mayúscula, una minúscula y un número."
        )
    return raw


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    hash_b64 = base64.urlsafe_b64encode(digest).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${hash_b64}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n_s, r_s, p_s, salt_b64, hash_b64 = stored.split("$", 5)
        if scheme != "scrypt":
            return False
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
        expected = base64.urlsafe_b64decode(hash_b64.encode("ascii"))
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_s),
            r=int(r_s),
            p=int(p_s),
            dklen=len(expected),
        )
        return hmac.compare_digest(digest, expected)
    except Exception:
        return False


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + pad).encode("ascii"))


def load_auth_secret(env_file: Path | None = None, secret_file: Path | None = None) -> str:
    if env_secret := os.environ.get("AUTH_SECRET", "").strip():
        return env_secret
    dotenv_path = env_file or (ROOT_DIR / ".env")
    if dotenv_path.is_file():
        for line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == "AUTH_SECRET" and value.strip():
                return value.strip().strip('"').strip("'")

    target = secret_file or AUTH_SECRET_FILE
    try:
        if target.is_file():
            existing = target.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        generated = secrets.token_urlsafe(32)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(generated, encoding="utf-8")
        return generated
    except OSError:
        return secrets.token_urlsafe(32)


def create_token(username: str, secret: str, ttl_seconds: int = AUTH_TOKEN_TTL_SECONDS) -> str:
    payload = {"sub": username, "exp": int(time.time()) + ttl_seconds}
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_token(token: str, secret: str) -> str | None:
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(
            secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        sub = str(payload.get("sub") or "")
        return sub if 2 <= len(sub) <= 64 else None
    except Exception:
        return None


def serialize_state(state: dict[str, Any]) -> str:
    if not isinstance(state, dict):
        raise ValueError("El estado debe ser un objeto JSON.")
    raw = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    if len(raw.encode("utf-8")) > MAX_USER_STATE_BYTES:
        raise StateTooLargeError("El estado del usuario supera el límite permitido (512 KB).")
    return raw


def _parse_state(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


class SQLiteUserStore:
    """Zero-config local SQLite store for user accounts and synced state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sync(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(_CREATE_USERS_SQL)
            conn.commit()

    def _get_sync(self, username: str) -> UserRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT username, password_hash, state_json, updated_at FROM users WHERE username = ?",
                (username,),
            ).fetchone()
        if row is None:
            return None
        return UserRecord(
            username=str(row["username"]),
            password_hash=str(row["password_hash"]),
            state=_parse_state(row["state_json"]),
            updated_at=str(row["updated_at"]),
        )

    def _create_sync(self, username: str, password_hash: str, state_json: str) -> UserRecord:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            try:
                conn.execute(
                    "INSERT INTO users (username, password_hash, state_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (username, password_hash, state_json, now, now),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise UsernameTakenError(f"El usuario «{username}» ya existe.") from exc
        return UserRecord(
            username=username,
            password_hash=password_hash,
            state=_parse_state(state_json),
            updated_at=now,
        )

    def _update_state_sync(self, username: str, state_json: str) -> UserRecord | None:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE users SET state_json = ?, updated_at = ? WHERE username = ?",
                (state_json, now, username),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT username, password_hash, state_json, updated_at FROM users WHERE username = ?",
                (username,),
            ).fetchone()
        if row is None:
            return None
        return UserRecord(
            username=str(row["username"]),
            password_hash=str(row["password_hash"]),
            state=_parse_state(row["state_json"]),
            updated_at=str(row["updated_at"]),
        )

    async def init(self) -> None:
        await run_in_threadpool(self._init_sync)

    async def get_user(self, username: str) -> UserRecord | None:
        return await run_in_threadpool(self._get_sync, username)

    async def create_user(
        self, username: str, password_hash: str, state: dict[str, Any]
    ) -> UserRecord:
        state_json = serialize_state(state)
        return await run_in_threadpool(self._create_sync, username, password_hash, state_json)

    async def update_state(self, username: str, state: dict[str, Any]) -> UserRecord | None:
        state_json = serialize_state(state)
        return await run_in_threadpool(self._update_state_sync, username, state_json)


class TursoUserStore:
    """Turso / libSQL HTTP pipeline store using only `httpx` (zero extra dependencies)."""

    def __init__(self, database_url: str, auth_token: str, timeout_s: float = 8.0) -> None:
        base = database_url.strip().rstrip("/")
        if base.startswith("libsql://"):
            base = "https://" + base[len("libsql://") :]
        self.pipeline_url = f"{base}/v2/pipeline"
        self.auth_token = auth_token.strip()
        self.timeout_s = timeout_s

    async def _execute(self, sql: str, args: list[str] | None = None) -> dict[str, Any]:
        stmt: dict[str, Any] = {"sql": sql}
        if args:
            stmt["args"] = [{"type": "text", "value": str(a)} for a in args]
        body = {"requests": [{"type": "execute", "stmt": stmt}, {"type": "close"}]}
        headers = {
            "Authorization": f"Bearer {self.auth_token}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(self.pipeline_url, json=body, headers=headers)
            resp.raise_for_status()
            payload = resp.json()

        first = (payload.get("results") or [{}])[0]
        if first.get("type") == "error":
            msg = str((first.get("error") or {}).get("message") or "Turso error")
            if "UNIQUE" in msg.upper() or "PRIMARY KEY" in msg.upper():
                raise UsernameTakenError("Ese nombre de usuario ya está ocupado.")
            raise RuntimeError(msg)
        return ((first.get("response") or {}).get("result")) or {}

    @staticmethod
    def _row_to_record(result: dict[str, Any]) -> UserRecord | None:
        rows = result.get("rows") or []
        if not rows:
            return None
        cols = [str(c.get("name") or "") for c in (result.get("cols") or [])]
        row = rows[0]
        data = {
            col: (cell.get("value") if isinstance(cell, dict) else cell)
            for col, cell in zip(cols, row)
        }
        return UserRecord(
            username=str(data.get("username") or ""),
            password_hash=str(data.get("password_hash") or ""),
            state=_parse_state(data.get("state_json")),
            updated_at=str(data.get("updated_at") or ""),
        )

    async def init(self) -> None:
        await self._execute(_CREATE_USERS_SQL)

    async def get_user(self, username: str) -> UserRecord | None:
        res = await self._execute(
            "SELECT username, password_hash, state_json, updated_at FROM users WHERE username = ?",
            [username],
        )
        return self._row_to_record(res)

    async def create_user(
        self, username: str, password_hash: str, state: dict[str, Any]
    ) -> UserRecord:
        state_json = serialize_state(state)
        now = _utc_now_iso()
        await self._execute(
            "INSERT INTO users (username, password_hash, state_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            [username, password_hash, state_json, now, now],
        )
        return UserRecord(
            username=username,
            password_hash=password_hash,
            state=_parse_state(state_json),
            updated_at=now,
        )

    async def update_state(self, username: str, state: dict[str, Any]) -> UserRecord | None:
        state_json = serialize_state(state)
        now = _utc_now_iso()
        await self._execute(
            "UPDATE users SET state_json = ?, updated_at = ? WHERE username = ?",
            [state_json, now, username],
        )
        return await self.get_user(username)


def _read_env_setting(key: str, default: str = "") -> str:
    if val := os.environ.get(key, "").strip():
        return val
    dotenv_path = ROOT_DIR / ".env"
    if dotenv_path.is_file():
        for line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == key and value.strip():
                return value.strip().strip('"').strip("'")
    return default


def build_user_store(db_path: Path | None = None) -> UserStore:
    """Use Turso when TURSO_DATABASE_URL + TURSO_AUTH_TOKEN are set; otherwise local SQLite."""
    if db_path is None:
        turso_url = _read_env_setting("TURSO_DATABASE_URL", TURSO_DATABASE_URL)
        turso_token = _read_env_setting("TURSO_AUTH_TOKEN", TURSO_AUTH_TOKEN)
        if turso_url and turso_token:
            return TursoUserStore(turso_url, turso_token)
    return SQLiteUserStore(db_path or USERS_DB_PATH)
