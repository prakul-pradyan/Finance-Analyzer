"""Two-factor sign-in (TOTP) and password reset, through the HTTP API."""
import logging
import re
from datetime import timedelta

import pyotp

from app.core.db import PasswordReset, SessionLocal, utcnow
from tests.conftest import PASSWORD, TestClient, new_session, register

NEW_PASSWORD = "a-brand-new-password-99"
TOKEN_RE = re.compile(r"reset\?token=([A-Za-z0-9_\-]+)")


def _enable_2fa(client: TestClient) -> str:
    setup = client.post("/api/auth/2fa/setup")
    assert setup.status_code == 200, setup.text
    secret = setup.json()["secret"]
    assert setup.json()["otpauth_uri"].startswith("otpauth://totp/")
    r = client.post("/api/auth/2fa/enable", json={"code": pyotp.TOTP(secret).now()})
    assert r.status_code == 204, r.text
    return secret


def test_two_factor_gates_sign_in(client):
    c = register(client, "mfa@example.com")
    secret = _enable_2fa(c)
    assert c.get("/api/auth/2fa/status").json() == {"enabled": True, "pending_setup": False}

    c.post("/api/auth/logout")
    fresh = TestClient(client.app)
    fresh.__enter__()
    assert fresh.post("/api/auth/login", json={"email": "mfa@example.com", "password": PASSWORD}).json()["detail"] == "TOTP_REQUIRED"
    wrong = fresh.post("/api/auth/login", json={"email": "mfa@example.com", "password": PASSWORD, "totp_code": "000000"})
    assert wrong.status_code == 401 and wrong.json()["detail"] == "TOTP_INVALID"
    ok = fresh.post("/api/auth/login", json={"email": "mfa@example.com", "password": PASSWORD,
                                              "totp_code": pyotp.TOTP(secret).now()})
    assert ok.status_code == 200
    fresh.__exit__(None, None, None)


def test_wrong_password_is_still_the_first_failure(client):
    c = register(client, "mfa2@example.com")
    _enable_2fa(c)
    c.post("/api/auth/logout")
    r = c.post("/api/auth/login", json={"email": "mfa2@example.com", "password": "wrong-password-here", "totp_code": "123456"})
    assert r.status_code == 401 and r.json()["detail"] == "Invalid email or password."


def test_enable_rejects_a_wrong_code_and_setup_cannot_repeat(client):
    c = register(client, "mfa3@example.com")
    c.post("/api/auth/2fa/setup")
    assert c.post("/api/auth/2fa/enable", json={"code": "000000"}).status_code == 400
    secret = _enable_2fa(c)
    assert c.post("/api/auth/2fa/setup").status_code == 409
    assert secret  # setup succeeded once


def test_disable_needs_a_valid_code(client):
    c = register(client, "mfa4@example.com")
    secret = _enable_2fa(c)
    assert c.post("/api/auth/2fa/disable", json={"code": "000000"}).status_code == 400
    assert c.post("/api/auth/2fa/disable", json={"code": pyotp.TOTP(secret).now()}).status_code == 204
    c.post("/api/auth/logout")
    assert c.post("/api/auth/login", json={"email": "mfa4@example.com", "password": PASSWORD}).status_code == 200


def test_password_reset_round_trip(client, caplog):
    c = register(client, "reset@example.com")
    c.post("/api/auth/logout")
    with caplog.at_level(logging.WARNING):
        r = c.post("/api/auth/password-reset/request", json={"email": "reset@example.com"})
    assert r.status_code == 202
    assert "token" not in r.text  # the token never appears in the response
    token = TOKEN_RE.search(caplog.text).group(1)

    done = c.post("/api/auth/password-reset/confirm", json={"token": token, "password": NEW_PASSWORD})
    assert done.status_code == 204
    assert c.post("/api/auth/login", json={"email": "reset@example.com", "password": PASSWORD}).status_code == 401
    assert c.post("/api/auth/login", json={"email": "reset@example.com", "password": NEW_PASSWORD}).status_code == 200
    # A used link cannot be reused.
    again = c.post("/api/auth/password-reset/confirm", json={"token": token, "password": "yet-another-password-1"})
    assert again.status_code == 400


def test_reset_signs_out_existing_sessions(client, caplog):
    c = register(client, "reset2@example.com")
    c.post("/api/auth/logout")
    with caplog.at_level(logging.WARNING):
        c.post("/api/auth/password-reset/request", json={"email": "reset2@example.com"})
    token = TOKEN_RE.search(caplog.text).group(1)
    # Sign in on a second device, then reset the password from the first.
    device = TestClient(client.app)
    device.__enter__()
    device.post("/api/auth/login", json={"email": "reset2@example.com", "password": PASSWORD})
    c.post("/api/auth/password-reset/confirm", json={"token": token, "password": NEW_PASSWORD})
    assert device.post("/api/auth/refresh").status_code == 401
    device.__exit__(None, None, None)


def test_unknown_email_gets_the_same_answer_and_no_token(client, caplog):
    with caplog.at_level(logging.WARNING):
        r = client.post("/api/auth/password-reset/request", json={"email": "nobody@example.com"})
    assert r.status_code == 202
    assert "If that email has an account" in r.json()["detail"]
    assert "PASSWORD RESET" not in caplog.text


def test_expired_reset_link_is_rejected(client, caplog):
    register(client, "reset3@example.com")
    client.post("/api/auth/logout")
    with caplog.at_level(logging.WARNING):
        client.post("/api/auth/password-reset/request", json={"email": "reset3@example.com"})
    token = TOKEN_RE.search(caplog.text).group(1)
    with SessionLocal() as db:
        row = db.query(PasswordReset).order_by(PasswordReset.id.desc()).first()
        row.expires_at = utcnow() - timedelta(minutes=1)
        db.commit()
    r = client.post("/api/auth/password-reset/confirm", json={"token": token, "password": NEW_PASSWORD})
    assert r.status_code == 400
