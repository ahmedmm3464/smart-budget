"""
Smart Budget ML Service (S-6, S-7, S-8)
Powered by scikit-learn trained on the real public dataset:
  `misatadata/us-bank-transactions` (server/data/us_bank_transactions.csv, 2,000 real bank records)
combined with live user corrections & history stored in SQLite.
"""

import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from server.db.database import get_db
from server.services.notification_service import dispatch_alert

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DATASET_CSV = os.path.join(DATA_DIR, "us_bank_transactions.csv")
MODEL_ARTIFACT = os.path.join(DATA_DIR, "categorizer_model.joblib")
EVAL_REPORT_JSON = os.path.join(DATA_DIR, "evaluation_report.json")
CONFUSION_SVG = os.path.join(DATA_DIR, "confusion_matrix.svg")
DATASET_SOURCE_NAME = "misatadata/us-bank-transactions (Hugging Face — 2,000 Real Bank Records)"

STOPWORDS = {"the", "and", "for", "with", "from", "this", "that", "your", "payment", "pos", "debit", "card"}

_pipeline: Optional[Pipeline] = None
_dataset_cache: Optional[List[dict]] = None
_isolation_forests: Dict[str, IsolationForest] = {}


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", (text or "").lower())
    return [t for t in tokens if len(t) >= 2 and t not in STOPWORDS]


def load_real_dataset() -> List[dict]:
    """Load the real US bank transactions CSV dataset from disk."""
    global _dataset_cache
    if _dataset_cache is not None:
        return _dataset_cache

    if not os.path.exists(DATASET_CSV):
        raise FileNotFoundError(
            f"Real dataset not found at {DATASET_CSV}. Run server/data/download_dataset.py first."
        )

    rows = []
    with open(DATASET_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            desc = (r.get("description") or "").strip()
            merchant = (r.get("merchant_name") or "").strip()
            cat = (r.get("smart_budget_category") or "").strip()
            if not desc or not cat:
                continue
            text = f"{merchant} {desc}".strip() if merchant and merchant.lower() not in desc.lower() else desc
            rows.append(
                {
                    "date": r.get("transaction_date", ""),
                    "description": desc,
                    "merchant_name": merchant,
                    "text": text,
                    "amount": float(r.get("amount") or 0.0),
                    "category": cat,
                    "type": r.get("type", "expense"),
                    "is_fraud": int(r.get("is_fraud") or 0),
                }
            )
    _dataset_cache = rows
    return rows


def get_dataset_info() -> dict:
    rows = load_real_dataset()
    counts = Counter(r["category"] for r in rows)
    return {
        "source": DATASET_SOURCE_NAME,
        "file": "server/data/us_bank_transactions.csv",
        "total_records": len(rows),
        "categories": dict(counts),
        "algorithm": "TF-IDF (1-2 ngrams) + Balanced Logistic Regression (scikit-learn)",
        "anomaly_algorithm": "IsolationForest (scikit-learn) + Category Z-Score",
        "forecasting_algorithm": "Ridge Regression Time-Series Forecaster (scikit-learn)",
    }


def _build_categorizer_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=8000,
                    token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=4.0,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _train_anomaly_models():
    """Fit per-category scikit-learn IsolationForest models on real transaction amounts."""
    global _isolation_forests
    rows = load_real_dataset()
    by_cat = defaultdict(list)
    for r in rows:
        if r["type"] == "expense" and r["amount"] > 0:
            by_cat[r["category"]].append([r["amount"]])

    models = {}
    for cat, vals in by_cat.items():
        if len(vals) >= 15:
            iso = IsolationForest(contamination=0.04, random_state=42, n_estimators=100)
            iso.fit(np.array(vals))
            models[cat] = iso
    _isolation_forests = models


def load_and_train_classifier(force_retrain: bool = False) -> int:
    """Load saved joblib pipeline or train TF-IDF + LogisticRegression on real CSV + approved SQLite corrections."""
    global _pipeline
    if not _isolation_forests:
        _train_anomaly_models()

    rows = load_real_dataset()
    texts = [r["text"] for r in rows]
    labels = [r["category"] for r in rows]

    with get_db() as conn:
        approved = conn.execute(
            "SELECT description, corrected_category_name FROM category_corrections WHERE status = 'approved'"
        ).fetchall()
        for r in approved:
            # Upweight approved user corrections so live model learns immediately from feedback
            for _ in range(5):
                texts.append(r["description"])
                labels.append(r["corrected_category_name"])

    if not force_retrain and os.path.exists(MODEL_ARTIFACT):
        try:
            _pipeline = joblib.load(MODEL_ARTIFACT)
            return len(texts)
        except Exception:
            pass

    pipe = _build_categorizer_pipeline()
    pipe.fit(texts, labels)
    _pipeline = pipe
    os.makedirs(DATA_DIR, exist_ok=True)
    joblib.dump(pipe, MODEL_ARTIFACT)
    return len(texts)


def predict_category_for_user(conn, user_id: int, description: str) -> dict:
    """FR-17: Predict category & calibrated confidence using scikit-learn TF-IDF + LogisticRegression."""
    global _pipeline
    if _pipeline is None:
        load_and_train_classifier()

    if not description or len(description.strip()) < 3:
        return {
            "predicted_category_id": None,
            "predicted_category_name": None,
            "confidence": 0.0,
            "needs_manual_review": True,
        }

    # Check if any token exists in TF-IDF vocabulary
    tfidf = _pipeline.named_steps["tfidf"]
    vec = tfidf.transform([description])
    if vec.nnz == 0:
        return {
            "predicted_category_id": None,
            "predicted_category_name": None,
            "confidence": 0.30,
            "needs_manual_review": True,
        }

    probs = _pipeline.predict_proba([description])[0]
    classes = _pipeline.classes_
    best_idx = int(np.argmax(probs))
    pred_name = str(classes[best_idx])
    confidence = round(float(probs[best_idx]), 2)
    needs_manual = confidence < 0.45

    cat_id = None
    row = conn.execute(
        "SELECT id, name FROM categories WHERE user_id = ? AND lower(name) = lower(?) LIMIT 1",
        (user_id, pred_name),
    ).fetchone()
    if row:
        cat_id = row["id"]
        pred_name = row["name"]

    return {
        "predicted_category_id": cat_id,
        "predicted_category_name": pred_name,
        "confidence": confidence,
        "needs_manual_review": needs_manual,
    }


def retrain_and_evaluate_model(admin_name: str) -> dict:
    """
    FR-18.3: Evaluate scikit-learn categorizer on a held-out 20% test split of the real dataset
    + approved user corrections, then fit on 100% of data and save new version to SQLite.
    """
    with get_db() as conn:
        rows = load_real_dataset()
        texts = [r["text"] for r in rows]
        labels = [r["category"] for r in rows]

        approved = conn.execute(
            "SELECT description, corrected_category_name FROM category_corrections WHERE status = 'approved'"
        ).fetchall()
        for r in approved:
            for _ in range(3):
                texts.append(r["description"])
                labels.append(r["corrected_category_name"])

        # Filter classes with >= 2 samples for stratified split
        counts = Counter(labels)
        eval_texts = [t for t, l in zip(texts, labels) if counts[l] >= 2]
        eval_labels = [l for l in labels if counts[l] >= 2]

        X_train, X_test, y_train, y_test = train_test_split(
            eval_texts,
            eval_labels,
            test_size=0.20,
            random_state=42,
            stratify=eval_labels,
        )

        eval_pipe = _build_categorizer_pipeline()
        eval_pipe.fit(X_train, y_train)
        y_pred = eval_pipe.predict(X_test)

        accuracy = round(float(accuracy_score(y_test, y_pred)), 4)
        macro_p = round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4)
        macro_r = round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4)
        macro_f1 = round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4)
        weighted_f1 = round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4)

        sorted_labels = sorted(set(eval_labels))
        cm = confusion_matrix(y_test, y_pred, labels=sorted_labels).tolist()
        cls_report = classification_report(
            y_test, y_pred, labels=sorted_labels, output_dict=True, zero_division=0
        )
        per_class = [
            {
                "category": lbl,
                "precision": round(float(cls_report[lbl]["precision"]), 4),
                "recall": round(float(cls_report[lbl]["recall"]), 4),
                "f1": round(float(cls_report[lbl]["f1-score"]), 4),
                "support": int(cls_report[lbl]["support"]),
            }
            for lbl in sorted_labels
        ]

        # Fit live production model on full real dataset + approved corrections
        total_samples = load_and_train_classifier(force_retrain=True)

        eval_payload = {
            "dataset": DATASET_SOURCE_NAME,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "total_samples": total_samples,
            "accuracy": accuracy,
            "macro_precision": macro_p,
            "macro_recall": macro_r,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "labels": sorted_labels,
            "confusion_matrix": cm,
            "per_class": per_class,
            "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(EVAL_REPORT_JSON, "w", encoding="utf-8") as f:
            json.dump(eval_payload, f, indent=2)
        _save_confusion_matrix_svg(sorted_labels, cm, accuracy, macro_f1)

        last_model = conn.execute("SELECT version FROM ml_models ORDER BY id DESC LIMIT 1").fetchone()
        if last_model and last_model["version"].startswith("v"):
            parts = last_model["version"].lstrip("v").split(".")
            new_version = f"v{parts[0]}.{int(parts[1]) + 1}.0"
        else:
            new_version = "v1.1.0"

        conn.execute("UPDATE ml_models SET is_active = 0")
        cur = conn.execute(
            """
            INSERT INTO ml_models (version, accuracy, precision_score, recall_score, macro_f1, training_samples, is_active, trained_by)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (new_version, accuracy, macro_p, macro_r, macro_f1, total_samples, admin_name),
        )
        new_row = conn.execute("SELECT * FROM ml_models WHERE id = ?", (cur.lastrowid,)).fetchone()
        result = dict(new_row)
        result["evaluation"] = eval_payload
        return result


def get_evaluation_report() -> Optional[dict]:
    """Return the latest saved Confusion Matrix & Classification Report JSON."""
    if not os.path.exists(EVAL_REPORT_JSON):
        return None
    try:
        with open(EVAL_REPORT_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _save_confusion_matrix_svg(labels: List[str], matrix: List[List[int]], acc: float, macro_f1: float):
    """Generate a crisp standalone SVG Confusion Matrix heatmap (zero matplotlib dependency)."""
    n = len(labels)
    cell = 54
    left_pad = 135
    top_pad = 115
    right_pad = 30
    bottom_pad = 45
    width = left_pad + n * cell + right_pad
    height = top_pad + n * cell + bottom_pad

    max_val = max((v for row in matrix for v in row), default=1) or 1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" style="font-family:Inter,system-ui,sans-serif;background:#ffffff">',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">Smart Budget — Confusion Matrix (Held-out 20% Real Bank Test Set)</text>',
        f'<text x="{width/2}" y="48" text-anchor="middle" font-size="12" fill="#047857" font-weight="600">Accuracy: {acc*100:.2f}%  |  Macro-F1: {macro_f1*100:.2f}%  |  Dataset: misatadata/us-bank-transactions</text>',
        f'<text x="{left_pad + (n*cell)/2}" y="72" text-anchor="middle" font-size="11" font-weight="700" fill="#475569">Predicted Category</text>',
        f'<text x="18" y="{top_pad + (n*cell)/2}" text-anchor="middle" font-size="11" font-weight="700" fill="#475569" transform="rotate(-90 18 {top_pad + (n*cell)/2})">Actual Category</text>',
    ]

    for j, lbl in enumerate(labels):
        cx = left_pad + j * cell + cell / 2
        parts.append(
            f'<text x="{cx}" y="{top_pad - 10}" text-anchor="end" font-size="10.5" font-weight="600" fill="#334155" transform="rotate(-35 {cx} {top_pad - 10})">{lbl}</text>'
        )

    for i, lbl in enumerate(labels):
        cy = top_pad + i * cell + cell / 2 + 4
        parts.append(
            f'<text x="{left_pad - 10}" y="{cy}" text-anchor="end" font-size="11" font-weight="600" fill="#334155">{lbl}</text>'
        )
        for j, val in enumerate(matrix[i]):
            x = left_pad + j * cell
            y = top_pad + i * cell
            intensity = val / max_val
            if i == j:
                # Emerald diagonal
                r = int(236 - 231 * intensity)
                g = int(253 - 103 * intensity)
                b = int(245 - 140 * intensity)
            elif val > 0:
                # Rose off-diagonal errors
                r, g, b = 254, max(160, int(226 - 90 * intensity)), max(160, int(226 - 90 * intensity))
            else:
                r, g, b = 248, 250, 252
            text_color = "#ffffff" if (i == j and intensity > 0.45) else ("#9f1239" if (i != j and val > 0) else "#334155")
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell-2}" height="{cell-2}" rx="6" fill="rgb({r},{g},{b})" stroke="#e2e8f0" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{x + (cell-2)/2}" y="{y + (cell-2)/2 + 4}" text-anchor="middle" font-size="12" font-weight="{700 if val>0 else 400}" fill="{text_color}">{val}</text>'
            )

    parts.append("</svg>")
    with open(CONFUSION_SVG, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


# --- S-8: Duplicate & Anomaly Detection (IsolationForest + Z-Score) ---
def check_duplicate_transaction(
    conn, user_id: int, txn_id: int, amount: float, date_str: str, account_id: int, description: str
) -> Optional[dict]:
    """FR-21: Detect potential duplicate transactions using amount, date, account, and description."""
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
        d_min = (dt - timedelta(days=1)).strftime("%Y-%m-%d")
        d_max = (dt + timedelta(days=1)).strftime("%Y-%m-%d")
    except Exception:
        d_min = date_str[:10]
        d_max = date_str[:10]

    candidates = conn.execute(
        """
        SELECT id, description, amount, date
        FROM transactions
        WHERE user_id = ? AND id != ? AND account_id = ?
          AND ABS(amount - ?) < 0.01
          AND date BETWEEN ? AND ?
        """,
        (user_id, txn_id, account_id, amount, d_min, d_max),
    ).fetchall()

    norm_desc = " ".join(tokenize(description))
    for cand in candidates:
        cand_norm = " ".join(tokenize(cand["description"]))
        same_text = norm_desc == cand_norm or (
            norm_desc and cand_norm and (norm_desc in cand_norm or cand_norm in norm_desc)
        )
        if same_text or cand["date"][:10] == date_str[:10]:
            reason = (
                f"Potential duplicate of transaction #{cand['id']} "
                f"(${amount:,.2f} on {cand['date']} — '{cand['description']}')"
            )
            cur = conn.execute(
                """
                INSERT INTO flags (user_id, transaction_id, related_transaction_id, flag_type, reason, score, status)
                VALUES (?, ?, ?, 'duplicate', ?, 0.95, 'open')
                """,
                (user_id, txn_id, cand["id"], reason),
            )
            dispatch_alert(
                conn,
                user_id,
                "duplicate",
                "Potential Duplicate Transaction Detected",
                reason,
                "warning",
            )
            return {"flag_id": cur.lastrowid, "related_transaction_id": cand["id"], "reason": reason}
    return None


def check_anomaly_transaction(
    conn, user_id: int, txn_id: int, amount: float, category_id: Optional[int], ttype: str, description: str
) -> Optional[dict]:
    """FR-20: IsolationForest (trained on real dataset) + User Category Z-Score anomaly detection."""
    if ttype != "expense":
        return None

    if not _isolation_forests:
        _train_anomaly_models()

    cat_name = None
    if category_id:
        crow = conn.execute("SELECT name FROM categories WHERE id = ?", (category_id,)).fetchone()
        if crow:
            cat_name = crow["name"]
        rows = conn.execute(
            "SELECT amount FROM transactions WHERE user_id = ? AND category_id = ? AND type = 'expense' AND id != ?",
            (user_id, category_id, txn_id),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT amount FROM transactions WHERE user_id = ? AND type = 'expense' AND id != ?",
            (user_id, txn_id),
        ).fetchall()

    amounts = [float(r["amount"]) for r in rows]
    iso_flagged = False
    if cat_name and cat_name in _isolation_forests:
        pred = _isolation_forests[cat_name].predict(np.array([[amount]]))[0]
        iso_flagged = bool(pred == -1)

    z_score = 0.0
    mean = sum(amounts) / len(amounts) if amounts else 0.0
    if len(amounts) >= 3:
        variance = sum((x - mean) ** 2 for x in amounts) / len(amounts)
        std = math.sqrt(variance)
        z_score = (amount - mean) / std if std > 1.0 else (amount / mean if mean > 0 else 0.0)

    is_stat_anomaly = len(amounts) >= 3 and (
        (z_score >= 2.2 and amount > mean * 1.8) or (z_score >= 3.0)
    )

    if is_stat_anomaly or (iso_flagged and amount > max(mean * 1.5, 250.0)):
        ratio = (amount / mean) if mean > 0 else 1.0
        detector_tag = "IsolationForest + Z-Score" if iso_flagged else "Category Z-Score"
        reason = (
            f"[{detector_tag}] Amount (${amount:,.2f}) is {ratio:.1f}x higher than your typical "
            f"{cat_name or 'expense'} average (${mean:,.2f}) — Z-score: {z_score:.2f}"
        )
        cur = conn.execute(
            """
            INSERT INTO flags (user_id, transaction_id, related_transaction_id, flag_type, reason, score, status)
            VALUES (?, ?, NULL, 'anomaly', ?, ?, 'open')
            """,
            (user_id, txn_id, reason, round(max(z_score, 2.5), 2)),
        )
        dispatch_alert(
            conn,
            user_id,
            "anomaly",
            "Unusual Transaction Flagged (ML)",
            f"'{description}' (${amount:,.2f}): {reason}",
            "danger",
        )
        return {"flag_id": cur.lastrowid, "z_score": round(z_score, 2), "reason": reason}
    return None


# --- S-7: Spending Forecasting (scikit-learn Ridge Regression) ---
def generate_spending_forecast(conn, user_id: int, months_ahead: int = 1) -> dict:
    """FR-19: Time-series spending forecast using scikit-learn Ridge Regression."""
    rows = conn.execute(
        """
        SELECT substr(t.date, 1, 7) AS ym,
               t.type,
               c.id AS category_id,
               COALESCE(c.name, 'Other') AS category_name,
               COALESCE(c.color, '#10b981') AS color,
               SUM(t.amount) AS total
        FROM transactions t
        LEFT JOIN categories c ON c.id = t.category_id
        WHERE t.user_id = ?
        GROUP BY ym, t.type, c.id
        ORDER BY ym ASC
        """,
        (user_id,),
    ).fetchall()

    monthly_income = defaultdict(float)
    monthly_expense = defaultdict(float)
    cat_monthly = defaultdict(lambda: defaultdict(float))
    cat_meta = {}

    for r in rows:
        ym = r["ym"]
        if r["type"] == "income":
            monthly_income[ym] += float(r["total"])
        else:
            monthly_expense[ym] += float(r["total"])
            cat_monthly[r["category_name"]][ym] += float(r["total"])
            cat_meta[r["category_name"]] = {"id": r["category_id"], "color": r["color"]}

    months = sorted(set(list(monthly_income.keys()) + list(monthly_expense.keys())))
    if len(months) < 2:
        return {
            "has_enough_data": False,
            "message": "At least 2 months of transaction history are needed for reliable forecasting.",
            "expected_expenses": 0.0,
            "current_budget": 0.0,
            "expected_change_pct": 0.0,
            "confidence": "Low",
            "timeline": [],
            "by_category": [],
        }

    recent_months = months[-12:]
    exp_series = [monthly_expense[m] for m in recent_months]

    def ridge_forecast(series: List[float], steps: int) -> List[float]:
        n = len(series)
        if n == 0:
            return [0.0] * steps
        if n == 1:
            return [round(series[0], 2)] * steps
        # Features: [time_idx, sin(2*pi*t/12), cos(2*pi*t/12)]
        X = np.array([[i, math.sin(2 * math.pi * i / 12.0), math.cos(2 * math.pi * i / 12.0)] for i in range(n)])
        y = np.array(series)
        model = Ridge(alpha=2.5)
        model.fit(X, y)
        preds = []
        for s in range(1, steps + 1):
            t = n - 1 + s
            x_next = np.array([[t, math.sin(2 * math.pi * t / 12.0), math.cos(2 * math.pi * t / 12.0)]])
            val = max(0.0, float(model.predict(x_next)[0]))
            preds.append(round(val, 2))
        return preds

    future_exps = ridge_forecast(exp_series, max(months_ahead, 2))
    expected_next = future_exps[months_ahead - 1]
    current_month_exp = exp_series[-1] if exp_series else 0.0
    change_pct = (
        round(((expected_next - current_month_exp) / current_month_exp * 100.0), 1)
        if current_month_exp > 0
        else 0.0
    )

    budget_rows = conn.execute(
        """
        SELECT b.limit_amount, c.name AS category_name
        FROM budgets b
        JOIN categories c ON c.id = b.category_id
        WHERE b.user_id = ? AND b.period = 'monthly'
        """,
        (user_id,),
    ).fetchall()
    budget_by_cat = {r["category_name"]: float(r["limit_amount"]) for r in budget_rows}
    total_budget = round(sum(budget_by_cat.values()), 2)

    by_category = []
    for cat_name, m_map in cat_monthly.items():
        c_series = [m_map.get(m, 0.0) for m in recent_months]
        c_pred = ridge_forecast(c_series, months_ahead)[-1]
        b_limit = budget_by_cat.get(cat_name)
        over_budget = (c_pred > b_limit) if b_limit else False
        by_category.append(
            {
                "category_id": cat_meta[cat_name]["id"],
                "category_name": cat_name,
                "color": cat_meta[cat_name]["color"],
                "predicted_amount": c_pred,
                "budget_limit": b_limit,
                "remaining_projected": round(b_limit - c_pred, 2) if b_limit is not None else None,
                "exceeds_budget": over_budget,
            }
        )
    by_category.sort(key=lambda x: x["predicted_amount"], reverse=True)

    timeline = []
    for m in recent_months[-6:]:
        timeline.append(
            {
                "month": m,
                "income": round(monthly_income[m], 2),
                "expenses": round(monthly_expense[m], 2),
                "is_forecast": False,
            }
        )

    last_y, last_m = map(int, recent_months[-1].split("-"))
    for step_idx in range(1, max(months_ahead, 2) + 1):
        nm = last_m + step_idx
        ny = last_y + (nm - 1) // 12
        nm = ((nm - 1) % 12) + 1
        timeline.append(
            {
                "month": f"{ny:04d}-{nm:02d}*",
                "income": 0.0,
                "expenses": future_exps[step_idx - 1],
                "is_forecast": True,
            }
        )

    confidence = "High" if len(recent_months) >= 5 else ("Medium" if len(recent_months) >= 3 else "Low")

    return {
        "has_enough_data": True,
        "algorithm": "scikit-learn Ridge Regression Time-Series",
        "expected_expenses": expected_next,
        "current_budget": total_budget,
        "room_remaining": round(total_budget - expected_next, 2),
        "expected_change_pct": change_pct,
        "confidence": confidence,
        "timeline": timeline,
        "by_category": by_category,
    }
