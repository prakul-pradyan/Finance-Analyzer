"""
Creates a demo account with the sample dataset already analysed, so visitors can explore
the app without uploading anything.

  DEMO_PASSWORD=<at least 10 characters> python scripts/seed_demo.py

Run from the project root, with the API's database settings in the environment
(DATABASE_URL, DATA_DIR). Idempotent: re-running does nothing if the demo user exists.
"""
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app.core.db import SessionLocal, User, init_db  # noqa: E402
from app.main import app  # noqa: E402

DEMO_EMAIL = os.getenv("DEMO_EMAIL", "demo@example.com")
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "")
SAMPLE = ROOT / "data" / "sample_transactions.csv"


def main() -> None:
    if len(DEMO_PASSWORD) < 10:
        sys.exit("Set DEMO_PASSWORD to at least 10 characters.")
    init_db()
    db = SessionLocal()
    exists = db.query(User).filter(User.email == DEMO_EMAIL).first() is not None
    db.close()
    if exists:
        print(f"Demo user {DEMO_EMAIL} already exists. Nothing to do.")
        return

    with TestClient(app) as client:
        r = client.post("/api/auth/register", json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD})
        r.raise_for_status()
        up = client.post("/api/uploads", files={"file": ("sample_transactions.csv", io.BytesIO(SAMPLE.read_bytes()), "text/csv")})
        up.raise_for_status()
        print(f"Created {DEMO_EMAIL} with upload {up.json()['upload_id']} (analysis runs in the background).")


if __name__ == "__main__":
    main()
