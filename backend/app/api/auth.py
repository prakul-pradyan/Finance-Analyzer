import re
from datetime import timedelta

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import audit, current_user
from app.core.config import get_settings
from app.core.db import RefreshToken, User, get_db, utcnow
from app.core.ratelimit import check_rate_limit
from app.core.security import (
    create_access_token, hash_password, hash_refresh_token, new_refresh_token, verify_password,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
REFRESH_COOKIE = "refresh_token"
ACCESS_COOKIE = "access_token"


class Credentials(BaseModel):
    email: str = Field(max_length=255)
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
def login(body: Credentials, request: Request, response: Response, db: Session = Depends(get_db)):
    check_rate_limit(request, "auth", get_settings().rate_limit_auth, get_settings().rate_limit_window_s)
    email = body.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    # Same error for unknown email and wrong password, to avoid account enumeration.
    if user is None or not verify_password(body.password, user.password_hash):
        audit(db, request, "login_failed", user.id if user else None)
        raise HTTPException(status_code=401, detail="Invalid email or password.")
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
