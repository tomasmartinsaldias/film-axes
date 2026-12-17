"""Tests for optional user accounts, auth tokens, SQLite store, and Turso HTTP store."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from backend import users as users_mod
from backend.app import create_app

MOCKS_DIR = Path(__file__).resolve().parents[1] / "data" / "mocks"


def test_auth_register_login_me_and_state_sqlite(tmp_path):
    db_path = tmp_path / "users.db"
    app = create_app(data_dir=MOCKS_DIR, users_db_path=db_path)

    with TestClient(app) as client:
        # 1. Invalid username or password not meeting the 4 rules (min 6, upper, lower, digit) -> 422
        bad_user = client.post("/auth/register", json={"username": "a", "password": "Cine12"})
        assert bad_user.status_code == 422
        assert bad_user.json()["error"] == "invalid_input"

        for bad_pwd in ("123456", "abcdef", "Abcde", "ABCDEF1", "Abcd1"):
            bad_pw = client.post("/auth/register", json={"username": "ian_cine", "password": bad_pwd})
            assert bad_pw.status_code == 422
            assert bad_pw.json()["error"] == "invalid_input"

        # 1b. Simple email/name username with password meeting exact 3+1 rules works seamlessly
        full_state = {
            "profile": {"user": {"u": [0.1] * 7, "source": "coldstart"}},
            "likedTconsts": ["tt0060959"],
            "dislikedTconsts": ["tt0000002"],
            "seenTconsts": ["tt0060959", "tt0000002"],
            "wishlistTconsts": ["tt1305806"],
            "wishlistFilms": [{"tconst": "tt1305806", "title": "The Secret in Their Eyes", "year": 2009}],
            "feedbackHistory": [{"tconst": "tt0060959", "title": "Daisies", "year": 1966, "status": "like"}],
            "metrics": {"likedCount": 1, "dislikedCount": 1, "seenCount": 2, "wishlistCount": 1},
            "theme": "cinedoc",
        }
        simple_reg = client.post(
            "/auth/register",
            json={"username": "ian@gmail.com", "password": "Cine12", "state": full_state},
        )
        assert simple_reg.status_code == 200
        simple_body = simple_reg.json()
        assert simple_body["username"] == "ian@gmail.com"
        assert simple_body["state"] == full_state
        me_simple = client.get("/auth/me", headers={"Authorization": f"Bearer {simple_body['token']}"})
        assert me_simple.status_code == 200
        assert me_simple.json()["state"] == full_state
        assert (
            client.post("/auth/login", json={"username": "IAN@GMAIL.COM", "password": "Cine12"}).status_code
            == 200
        )

        # 2. Register with initial guest state
        initial_state = {"profile": {"user": {"u": [0.1] * 7, "source": "coldstart"}}, "theme": "sala-sur"}
        reg = client.post(
            "/auth/register",
            json={"username": "Ian_Cine", "password": "Password123", "state": initial_state},
        )
        assert reg.status_code == 200
        reg_body = reg.json()
        assert reg_body["username"] == "ian_cine"
        assert reg_body["state"] == initial_state
        token = reg_body["token"]
        assert token

        # 3. Duplicate username -> 409
        dup = client.post("/auth/register", json={"username": "ian_cine", "password": "Password123"})
        assert dup.status_code == 409
        assert dup.json()["error"] == "username_taken"

        # 4. Unauthorized / invalid token -> 401
        no_auth = client.get("/auth/me")
        assert no_auth.status_code == 401
        bad_auth = client.get("/auth/me", headers={"Authorization": "Bearer bogus.token"})
        assert bad_auth.status_code == 401

        # 5. GET /auth/me with valid token -> 200
        me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        assert me.json()["username"] == "ian_cine"
        assert me.json()["state"] == initial_state

        # 6. PUT /auth/state persists state and returns updated_at
        updated_state = {
            "profile": {"user": {"u": [0.4, -0.2, 0.1, 0.0, 0.3, 0.0, -0.1], "source": "coldstart"}},
            "wishlistFilms": [{"tconst": "tt0060959", "title": "Daisies", "year": 1966}],
        }
        put_resp = client.put(
            "/auth/state",
            headers={"Authorization": f"Bearer {token}"},
            json={"state": updated_state},
        )
        assert put_resp.status_code == 200
        assert put_resp.json()["username"] == "ian_cine"

        # 7. Oversized state -> 413
        huge = client.put(
            "/auth/state",
            headers={"Authorization": f"Bearer {token}"},
            json={"state": {"blob": "x" * (600 * 1024)}},
        )
        assert huge.status_code == 413
        assert huge.json()["error"] == "state_too_large"

        # 8. Login wrong password -> 401; valid login returns updated state
        wrong_login = client.post("/auth/login", json={"username": "ian_cine", "password": "wrong"})
        assert wrong_login.status_code == 401
        assert wrong_login.json()["error"] == "invalid_credentials"

        login = client.post("/auth/login", json={"username": "ian_cine", "password": "Password123"})
        assert login.status_code == 200
        assert login.json()["state"] == updated_state


def test_turso_user_store_pipeline_and_builder(monkeypatch, tmp_path):
    calls: list[tuple[str, dict]] = []
    rows_by_user: dict[str, dict] = {}

    class FakeResp:
        def __init__(self, payload: dict):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            calls.append((url, json))
            stmt = json["requests"][0]["stmt"]
            sql = stmt["sql"]
            args = [a["value"] for a in stmt.get("args", [])]

            if sql.startswith("CREATE TABLE"):
                return FakeResp({"results": [{"type": "ok", "response": {"type": "execute", "result": {}}}]})
            if sql.startswith("INSERT INTO users"):
                uname, phash, sjson, _created, updated = args
                if uname in rows_by_user:
                    return FakeResp({
                        "results": [{"type": "error", "error": {"message": "UNIQUE constraint failed: users.username"}}]
                    })
                rows_by_user[uname] = {
                    "username": uname,
                    "password_hash": phash,
                    "state_json": sjson,
                    "updated_at": updated,
                }
                return FakeResp({"results": [{"type": "ok", "response": {"type": "execute", "result": {}}}]})
            if sql.startswith("UPDATE users"):
                sjson, updated, uname = args
                if uname in rows_by_user:
                    rows_by_user[uname]["state_json"] = sjson
                    rows_by_user[uname]["updated_at"] = updated
                return FakeResp({"results": [{"type": "ok", "response": {"type": "execute", "result": {}}}]})
            if sql.startswith("SELECT username"):
                uname = args[0]
                rec = rows_by_user.get(uname)
                cols = [{"name": k} for k in ("username", "password_hash", "state_json", "updated_at")]
                rows = (
                    [[{"type": "text", "value": rec[k]} for k in ("username", "password_hash", "state_json", "updated_at")]]
                    if rec
                    else []
                )
                return FakeResp({"results": [{"type": "ok", "response": {"type": "execute", "result": {"cols": cols, "rows": rows}}}]})
            raise AssertionError(f"Unexpected SQL: {sql}")

    monkeypatch.setattr(users_mod.httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setenv("TURSO_DATABASE_URL", "libsql://film-axes-demo.turso.io")
    monkeypatch.setenv("TURSO_AUTH_TOKEN", "turso-secret-token")

    store = users_mod.build_user_store()
    assert isinstance(store, users_mod.TursoUserStore)
    assert store.pipeline_url == "https://film-axes-demo.turso.io/v2/pipeline"

    async def _run():
        await store.init()
        created = await store.create_user("franco_r1", "scrypt$hash", {"theme": "cinedoc"})
        assert created.username == "franco_r1"
        assert created.state == {"theme": "cinedoc"}

        try:
            await store.create_user("franco_r1", "scrypt$hash", {})
            raise AssertionError("Expected UsernameTakenError")
        except users_mod.UsernameTakenError:
            pass

        updated = await store.update_state("franco_r1", {"theme": "sala-sur", "count": 2})
        assert updated is not None
        assert updated.state == {"theme": "sala-sur", "count": 2}

    asyncio.run(_run())
    assert len(calls) >= 4

    # When explicit db_path is passed, build_user_store uses SQLiteUserStore
    local_store = users_mod.build_user_store(tmp_path / "override.db")
    assert isinstance(local_store, users_mod.SQLiteUserStore)
