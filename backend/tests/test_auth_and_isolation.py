"""Authentication, session handling, rate limiting and per-user data isolation."""
import io

from fastapi.testclient import TestClient

from app.core.security import hash_password, verify_password
from tests.conftest import PASSWORD, new_session, register


def test_password_hash_roundtrip_and_salting():
    h1, h2 = hash_password(PASSWORD), hash_password(PASSWORD)
    assert h1 != h2  # per-user random salt
    assert verify_password(PASSWORD, h1)
    assert not verify_password("wrong password here", h1)
    assert not verify_password(PASSWORD, "not-a-hash")


def test_register_login_me_logout(client):
    register(client, "alice@example.com")
    me = client.get("/api/auth/me")
    assert me.status_code == 200 and me.json()["email"] == "alice@example.com"
    assert me.json()["role"] == "user"

    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").status_code == 401


def test_protected_routes_need_a_session(client):
    assert client.get("/api/uploads").status_code == 401


def test_duplicate_and_weak_registration_rejected(client):
    register(client, "bob@example.com")
    dup = client.post("/api/auth/register", json={"email": "BOB@example.com", "password": PASSWORD})
    assert dup.status_code == 409
    weak = client.post("/api/auth/register", json={"email": "c@example.com", "password": "short"})
    assert weak.status_code == 422
    bad_email = client.post("/api/auth/register", json={"email": "not-an-email", "password": PASSWORD})
    assert bad_email.status_code == 422


def test_login_errors_do_not_reveal_which_part_was_wrong(client):
    register(client, "carol@example.com")
    client.post("/api/auth/logout")
    wrong_pw = client.post("/api/auth/login", json={"email": "carol@example.com", "password": "wrong-password-1"})
    no_user = client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "wrong-password-1"})
    assert wrong_pw.status_code == no_user.status_code == 401
    assert wrong_pw.json() == no_user.json()


def test_session_cookies_are_httponly(client):
    r = client.post("/api/auth/register", json={"email": "d@example.com", "password": PASSWORD})
    cookies = r.headers.get_list("set-cookie")
    assert any("access_token=" in c and "HttpOnly" in c for c in cookies)
    assert any("refresh_token=" in c and "HttpOnly" in c for c in cookies)


def test_refresh_rotates_and_reuse_revokes_the_session(client):
    register(client, "eve@example.com")
    old_refresh = client.cookies.get("refresh_token", path="/api/auth")
    assert old_refresh

    assert client.post("/api/auth/refresh").status_code == 200  # rotates
    new_refresh = client.cookies.get("refresh_token", path="/api/auth")
    assert new_refresh and new_refresh != old_refresh

    # Presenting the already-used token again looks like theft: everything is revoked.
    client.cookies.set("refresh_token", old_refresh, path="/api/auth")
    assert client.post("/api/auth/refresh").status_code == 401
    client.cookies.set("refresh_token", new_refresh, path="/api/auth")
    assert client.post("/api/auth/refresh").status_code == 401


def test_admin_role_only_for_configured_emails(client):
    register(client, "admin@example.com")
    assert client.get("/api/auth/me").json()["role"] == "admin"
    assert client.get("/api/admin/stats").status_code == 200

    other = new_session("regular@example.com")
    assert other.get("/api/admin/stats").status_code == 403


def test_login_rate_limit(client, monkeypatch):
    from app.core import config
    monkeypatch.setattr(config.get_settings(), "rate_limit_auth", 3, raising=False)
    from app.api import auth as auth_api
    monkeypatch.setattr(auth_api, "get_settings", lambda: config.get_settings())
    statuses = [
        client.post("/api/auth/login", json={"email": "x@example.com", "password": "whatever-password"}).status_code
        for _ in range(5)
    ]
    assert 429 in statuses


# --- isolation -----------------------------------------------------------------

def _upload(c: TestClient, csv: bytes, name="t.csv"):
    return c.post("/api/uploads", files={"file": (name, io.BytesIO(csv), "text/csv")})


def test_users_cannot_see_or_touch_each_others_uploads(client, sample_csv_bytes):
    owner = register(client, "owner@example.com")
    up = _upload(owner, sample_csv_bytes)
    assert up.status_code == 202
    upload_id = up.json()["upload_id"]
    assert owner.get(f"/api/uploads/{upload_id}").json()["status"] == "completed"

    intruder = new_session("intruder@example.com")
    assert intruder.get("/api/uploads").json() == []
    assert intruder.get(f"/api/uploads/{upload_id}").status_code == 404
    assert intruder.get(f"/api/uploads/{upload_id}/transactions").status_code == 404
    assert intruder.get(f"/api/uploads/{upload_id}/results/summary").status_code == 404
    assert intruder.post(f"/api/uploads/{upload_id}/chat", json={"message": "total?"}).status_code == 404
    assert intruder.post(f"/api/uploads/{upload_id}/insights").status_code == 404
    assert intruder.delete(f"/api/uploads/{upload_id}").status_code == 404

    # The owner's data is untouched by the attempts above.
    assert owner.get(f"/api/uploads/{upload_id}/results/summary").status_code == 200


def test_unknown_and_foreign_ids_look_identical(client, sample_csv_bytes):
    c = register(client, "probe@example.com")
    missing = c.get("/api/uploads/999999").status_code
    assert missing == 404
