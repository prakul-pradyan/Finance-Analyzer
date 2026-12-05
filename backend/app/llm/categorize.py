"""
Hybrid categorization.

Order of precedence for each transaction:
  1. A category supplied in the CSV (source 'csv').
  2. The trained classifier, if its confidence clears the threshold ('classifier').
  3. The LLM provider (Claude or the local rules), for everything else ('claude' / 'local').
     Results are cached by a hash of the redacted, normalized description.
  4. If the LLM is unsure too, fall back to the classifier's best guess ('classifier_low_confidence'),
     or 'Uncategorized' when there is no classifier.

Descriptions are PII-redacted before they reach any provider.
"""
from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.core.db import CategoryCache, LLMCall
from app.core.pii import redact
from app.llm.providers import CATEGORIES, PROMPT_VERSION, Usage
from app.ml.categorizer import UNLABELED, CategorizerBundle

BATCH_SIZE = 20


def cache_key(description: str) -> str:
    normalized = " ".join(redact(description).lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def _log(db, user_id, purpose: str, provider_name: str, usage: Usage) -> None:
    if db is None:
        return
    db.add(LLMCall(
        user_id=user_id, purpose=purpose, provider=provider_name, model=usage.model,
        prompt_version=PROMPT_VERSION, input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens, latency_ms=usage.latency_ms,
        cost_usd=0.0,  # local rules cost nothing; Claude cost is estimated in estimate_cost()
    ))


def route_categories(
    df: pd.DataFrame,
    bundle: CategorizerBundle | None,
    provider,
    db=None,
    user_id: int | None = None,
    threshold: float | None = None,
) -> tuple[pd.DataFrame, Counter]:
    threshold = get_settings().llm_confidence_threshold if threshold is None else threshold
    df = df.copy()
    n = len(df)
    final = np.array([None] * n, dtype=object)
    source = np.array([None] * n, dtype=object)
    conf = np.zeros(n)
    classifier_label = np.array([None] * n, dtype=object)

    has_label = df["category"].notna() & ~df["category"].isin(UNLABELED)
    for i in np.where(has_label)[0]:
        final[i], source[i], conf[i] = df["category"].iloc[i], "csv", 1.0

    pending = np.where(~has_label)[0]
    if bundle is not None and len(pending):
        labels, probs = bundle.predict(df.iloc[pending])
        for j, i in enumerate(pending):
            classifier_label[i] = labels[j]
            if probs[j] >= threshold:
                final[i], source[i], conf[i] = labels[j], "classifier", float(probs[j])
        pending = np.array([i for i in pending if source[i] is None], dtype=int)

    # ---- LLM / rules for the rest, cached and batched -----------------------
    keys = {int(i): cache_key(df["description"].iloc[i]) for i in pending}
    cached: dict[str, tuple[str | None, float]] = {}
    if db is not None:
        for row in db.query(CategoryCache).filter(CategoryCache.key.in_(list(set(keys.values())))).all() if keys else []:
            cached[row.key] = (row.category, row.confidence or 0.0)

    to_resolve: dict[str, str] = {}  # key -> redacted description
    for i, k in keys.items():
        if k in cached:
            continue
        to_resolve.setdefault(k, redact(df["description"].iloc[i]) or "(empty)")

    resolved: dict[str, tuple[str | None, float]] = dict(cached)
    keys_list = list(to_resolve.keys())
    for start in range(0, len(keys_list), BATCH_SIZE):
        batch_keys = keys_list[start:start + BATCH_SIZE]
        texts = [to_resolve[k] for k in batch_keys]
        results, usage = provider.categorize(texts, CATEGORIES)
        _log(db, user_id, "categorize", provider.name, usage)
        for k, (cat, c) in zip(batch_keys, results):
            resolved[k] = (cat, c)
            if db is not None and cat is not None:
                db.merge(CategoryCache(key=k, category=cat, confidence=float(c), provider=provider.name))

    for i, k in keys.items():
        cat, c = resolved.get(k, (None, 0.0))
        if cat is not None:
            final[i], source[i], conf[i] = cat, provider.name, float(c)
        elif classifier_label[i] is not None:
            final[i], source[i], conf[i] = classifier_label[i], "classifier_low_confidence", 0.0
        else:
            final[i], source[i], conf[i] = "Uncategorized", "unresolved", 0.0

    # Classifier-labelled rows that never went to the LLM still need a final label.
    for i in range(n):
        if final[i] is None:
            final[i] = classifier_label[i] or "Uncategorized"
            source[i] = "classifier_low_confidence" if classifier_label[i] else "unresolved"

    df["predicted_category"] = final
    df["category_source"] = source
    df["category_confidence"] = conf
    return df, Counter(source.tolist())
