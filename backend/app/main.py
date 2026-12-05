"""
FastAPI application entry point.

Run locally:  uvicorn app.main:app --reload --port 8000   (from the backend/ folder)
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api import admin, auth, budgets, exports, uploads
from app.core.config import get_settings
from app.core.db import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Finance Analyzer v2",
    description="Authenticated, ML-backed personal finance analysis with LLM-assisted features.",
    version="2.0.0",
    lifespan=lifespan,
)

# Explicit origins only. Credentials (cookies) are allowed, so a wildcard is never used.
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().frontend_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cross-Origin-Resource-Policy"] = "same-site"
    if request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    return response


app.include_router(auth.router)
app.include_router(uploads.router)
app.include_router(admin.router)
app.include_router(exports.router)
app.include_router(budgets.router)


@app.get("/health")
def health():
    return {"status": "ok"}
