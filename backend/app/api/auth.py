import hashlib
import logging
import re
import secrets
from datetime import timedelta

import pyotp
from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import audit, current_user
from app.core.config import get_settings
from app.core.db import PasswordReset, RefreshToken, TwoFactor, User, get_db, utcnow
from app.core.ratelimit import check_rate_limit
from app.core.security import (
    create_access_token, hash_password, hash_refresh_token, new_refresh_token, verify_password,
)

log = logging.getLogger(__name__)
TOTP_ISSUER = "Finance Analyzer"
RESET_MINUTES = 30

router = APIRouter(prefix="/api/auth", tags=["auth"])

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
REFRESH_COOKIE = "refresh_token"
ACCESS_COOKIE = "access_token"


class Credentials(BaseModel):
    email: str = Field(max_length=255)
    password: str = Field(min_length=10, max_length=128)


class LoginIn(Credentials):
    totp_code: str | None = Field(default=None, max_length=10)


class CodeIn(BaseModel):
    code: str = Field(min_length=6, max_length=10)


class EmailIn(BaseModel):
    email: str = Field(max_length=255)


class ResetConfirmIn(BaseModel):
    token: str = Field(min_length=20, max_length=200)
    password: str = Field(min_length=10, max_length=128)


class UserOut(BaseModel):
    id: int
    email: str
    role: str


def _set_session_cookies(response: Response, user: User, refresh_raw: str) -> None:
    s = get_settings()
    response.set_cookie(
        ACCESS_COOKIE, create_access_token(user.id, user.role), httponly=True, samesite="lax",
        secure=s.cookie_secure, max_age=s.access_token_minutes * 60, path="/",
    )
    response.set_cookie(
        REFRESH_COOKIE, refresh_raw, httponly=True, samesite="lax", secure=s.cookie_secure,
        max_age=s.refresh_token_days * 86400, path="/api/auth",
    )


def _issue_refresh(db: Session, user: User) -> str:
    raw, digest = new_refresh_token()
    db.add(RefreshToken(
        user_id=user.id, token_hash=digest,
        expires_at=utcnow() + timedelta(days=get_settings().refresh_token_days),
    ))
    db.commit()
    return raw


@router.post("/register", response_model=UserOut, status_code=201)
def register(body: Credentials, request: Request, response: Response, db: Session = Depends(get_db)):
    check_rate_limit(request, "auth", get_settings().rate_limit_auth, get_settings().rate_limit_window_s)
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    # Admins are named explicitly in ADMIN_EMAILS; sign-up order never grants a role.
    role = "admin" if email in get_settings().admin_emails else "user"
    user = User(email=email, password_hash=hash_password(body.password), role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    _set_session_cookies(response, user, _issue_refresh(db, user))
    audit(db, request, "register", user.id)
    return UserOut(id=user.id, email=user.email, role=user.role)


@router.post("/login", response_model=UserOut)
def login(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    check_rate_limit(request, "auth", get_settings().rate_limit_auth, get_settings().rate_limit_window_s)
    email = body.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    # Same error for unknown email and wrong password, to avoid account enumeration.
    if user is None or not verify_password(body.password, user.password_hash):
        audit(db, request, "login_failed", user.id if user else None)
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    factor = db.get(TwoFactor, user.id)
    if factor is not None and factor.enabled:
        if not body.totp_code:
            # The client shows a code field and retries; the password was correct, nothing is issued yet.
            raise HTTPException(status_code=401, detail="TOTP_REQUIRED")
        if not _code_ok(factor.secret, body.totp_code):
            audit(db, request, "login_totp_failed", user.id)
            raise HTTPException(status_code=401, detail="TOTP_INVALID")
    _set_session_cookies(response, user, _issue_refresh(db, user))
    audit(db, request, "login", user.id)
    return UserOut(id=user.id, email=user.email, role=user.role)


@router.post("/refresh", response_model=UserOut)
def refresh(request: Request, response: Response,
            refresh_token: str | None = Cookie(default=None), db: Session = Depends(get_db)):
    if not refresh_token:
        raise HTTPException(status_code=401, detail="No refresh token")
    row = db.query(RefreshToken).filter(RefreshToken.token_hash == hash_refresh_token(refresh_token)).first()
    if row is None or row.expires_at < utcnow():
        raise HTTPException(status_code=401, detail="Session expired")
    if row.revoked:
        # A revoked token being presented again suggests theft: revoke every session for this user.
        db.query(RefreshToken).filter(RefreshToken.user_id == row.user_id).update({"revoked": True})
        db.commit()
        audit(db, request, "refresh_reuse_detected", row.user_id)
        raise HTTPException(status_code=401, detail="Session revoked. Please sign in again.")
    row.revoked = True  # rotation: each refresh token works exactly once
    db.commit()
    user = db.get(User, row.user_id)
    _set_session_cookies(response, user, _issue_refresh(db, user))
    return UserOut(id=user.id, email=user.email, role=user.role)


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response,
           refresh_token: str | None = Cookie(default=None), db: Session = Depends(get_db)):
    if refresh_token:
        row = db.query(RefreshToken).filter(RefreshToken.token_hash == hash_refresh_token(refresh_token)).first()
        if row:
            row.revoked = True
            db.commit()
    response.delete_cookie(ACCESS_COOKIE, path="/")
    response.delete_cookie(REFRESH_COOKIE, path="/api/auth")
    response.status_code = 204


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return UserOut(id=user.id, email=user.email, role=user.role)


# ---- two-factor sign-in (TOTP, free and standards-based) ------------------------------

def _code_ok(secret: str, code: str) -> bool:
    cleaned = code.replace(" ", "")
    return cleaned.isdigit() and pyotp.TOTP(secret).verify(cleaned, valid_window=1)


@router.post("/2fa/setup")
def two_factor_setup(user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Creates a secret the user adds to an authenticator app. It is not enforced until /2fa/enable."""
    factor = db.get(TwoFactor, user.id)
    if factor is not None and factor.enabled:
        raise HTTPException(status_code=409, detail="Two-factor sign-in is already on.")
    secret = pyotp.random_base32()
    if factor is None:
        db.add(TwoFactor(user_id=user.id, secret=secret, enabled=False))
    else:
        factor.secret = secret
        factor.enabled = False
    db.commit()
    uri = pyotp.TOTP(secret).provisioning_uri(name=user.email, issuer_name=TOTP_ISSUER)
    return {"secret": secret, "otpauth_uri": uri}


@router.post("/2fa/enable", status_code=204)
def two_factor_enable(body: CodeIn, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    factor = db.get(TwoFactor, user.id)
    if factor is None:
        raise HTTPException(status_code=400, detail="Start the set-up first.")
    if not _code_ok(factor.secret, body.code):
        raise HTTPException(status_code=400, detail="That code is not valid. Check the time on your device and try again.")
    factor.enabled = True
    db.commit()
    audit(db, request, "2fa_enabled", user.id)


@router.post("/2fa/disable", status_code=204)
def two_factor_disable(body: CodeIn, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    factor = db.get(TwoFactor, user.id)
    if factor is None or not factor.enabled:
        raise HTTPException(status_code=400, detail="Two-factor sign-in is not on.")
    if not _code_ok(factor.secret, body.code):
        raise HTTPException(status_code=400, detail="That code is not valid.")
    db.delete(factor)
    db.commit()
    audit(db, request, "2fa_disabled", user.id)


@router.get("/2fa/status")
def two_factor_status(user: User = Depends(current_user), db: Session = Depends(get_db)):
    factor = db.get(TwoFactor, user.id)
    return {"enabled": bool(factor and factor.enabled), "pending_setup": bool(factor and not factor.enabled)}


# ---- password reset -------------------------------------------------------------------

def _digest(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@router.post("/password-reset/request", status_code=202)
def password_reset_request(body: EmailIn, request: Request, db: Session = Depends(get_db)):
    """
    Always answers the same way, so the endpoint cannot reveal which emails have accounts.
    There is no email service in this free setup, so the reset link is written to the
    server log. Production would send it by email instead.
    """
    check_rate_limit(request, "auth", get_settings().rate_limit_auth, get_settings().rate_limit_window_s)
    email = body.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if user is not None:
        raw = secrets.token_urlsafe(32)
        db.add(PasswordReset(
            user_id=user.id, token_hash=_digest(raw),
            expires_at=utcnow() + timedelta(minutes=RESET_MINUTES),
        ))
        db.commit()
        link_base = get_settings().frontend_origins[0].rstrip("/")
        log.warning("PASSWORD RESET for %s (valid %d min): %s/reset?token=%s", email, RESET_MINUTES, link_base, raw)
        audit(db, request, "password_reset_requested", user.id)
    return {"detail": "If that email has an account, a reset link has been sent."}


@router.post("/password-reset/confirm", status_code=204)
def password_reset_confirm(body: ResetConfirmIn, request: Request, db: Session = Depends(get_db)):
    check_rate_limit(request, "auth", get_settings().rate_limit_auth, get_settings().rate_limit_window_s)
    row = db.query(PasswordReset).filter(PasswordReset.token_hash == _digest(body.token)).first()
    if row is None or row.used or row.expires_at < utcnow():
        raise HTTPException(status_code=400, detail="This reset link is invalid or has expired. Request a new one.")
    user = db.get(User, row.user_id)
    user.password_hash = hash_password(body.password)
    row.used = True
    # Sign out every existing session and invalidate any other outstanding reset links.
    db.query(RefreshToken).filter(RefreshToken.user_id == user.id).update({"revoked": True})
    db.query(PasswordReset).filter(PasswordReset.user_id == user.id, PasswordReset.id != row.id).update({"used": True})
    db.commit()
    audit(db, request, "password_reset_completed", user.id)
