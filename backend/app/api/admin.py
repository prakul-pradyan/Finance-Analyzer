from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.deps import admin_user
from app.core.db import AuditLog, LLMCall, Upload, User, get_db

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/stats")
def stats(_: User = Depends(admin_user), db: Session = Depends(get_db)):
    upload_status = dict(db.query(Upload.status, func.count(Upload.id)).group_by(Upload.status).all())
    llm = db.query(
        LLMCall.provider, func.count(LLMCall.id), func.sum(LLMCall.input_tokens),
        func.sum(LLMCall.output_tokens), func.sum(LLMCall.cost_usd),
    ).group_by(LLMCall.provider).all()
    return {
        "users": db.query(func.count(User.id)).scalar(),
        "uploads_by_status": upload_status,
        "llm_by_provider": [
            {"provider": p, "calls": int(c), "input_tokens": int(i or 0),
             "output_tokens": int(o or 0), "cost_usd": float(co or 0.0)}
            for p, c, i, o, co in llm
        ],
    }


@router.get("/audit")
def audit_log(limit: int = 100, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    limit = max(1, min(limit, 500))
    rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(limit).all()
    return [
        {"id": r.id, "user_id": r.user_id, "action": r.action, "target": r.target,
         "ip": r.ip, "created_at": r.created_at.isoformat() if r.created_at else None}
        for r in rows
    ]
