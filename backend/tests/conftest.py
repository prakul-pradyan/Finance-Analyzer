"""
Test configuration. Environment variables are set BEFORE app modules are imported,
so every test uses a throwaway database, a throwaway model directory, and the free local LLM provider.
"""
import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="fa-tests-"))
os.environ["DATA_DIR"] = str(_TMP / "data")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP / 'test.db'}"
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{_TMP / 'mlflow.db'}"
os.environ["JWT_SECRET"] = "test-secret-with-enough-length-for-hs256-0123456789"
os.environ["LLM_PROVIDER"] = "local"
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["ADMIN_EMAILS"] = "admin@example.com"
os.environ["RATE_LIMIT_AUTH"] = "1000"
os.environ["RATE_LIMIT_UPLOAD"] = "1000"

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import BASE_DIR  # noqa: E402
from app.core.db import Base, engine, init_db  # noqa: E402
from app.core.ratelimit import reset_rate_limits  # noqa: E402
from app.main import app  # noqa: E402

SAMPLE_CSV = BASE_DIR / "data" / "sample_transactions.csv"
PASSWORD = "correct-horse-battery"


@pytest.fixture(autouse=True)
def fresh_db():
    Base.metadata.drop_all(bind=engine)
    init_db()
    reset_rate_limits()
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def register(client: TestClient, email: str, password: str = PASSWORD) -> TestClient:
    """Registers and logs in. Returns the same client, now carrying the session cookies for that user."""
    r = client.post("/api/auth/register", json={"email": email, "password": password})
    assert r.status_code == 201, r.text
    return client


def new_session(email: str) -> TestClient:
    """A separate HTTP client (separate cookie jar) signed in as `email`."""
    c = TestClient(app)
    c.__enter__()
    register(c, email)
    return c


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


@pytest.fixture
def sample_csv_bytes() -> bytes:
    return SAMPLE_CSV.read_bytes()
