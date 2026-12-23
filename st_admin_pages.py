import pandas as pd
import plotly.express as px
import streamlit as st

from server.db.database import get_db
from server.services.ml_service import (
    get_dataset_info,
    get_evaluation_report,
    retrain_and_evaluate_model,
)


def render_admin_portal(admin: dict):
    with st.sidebar:
        st.markdown("### 🛡️ Smart Budget Admin")
        st.caption(f"Signed in as **{admin['name']}**\n`{admin['email']}`")
        st.divider()
        page = st.radio(
            "Administration",
            [
                "System Overview",
                "ML Model & Retraining",
                "Users Directory",
                "SQLite DB & Email Logs",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        if st.button("🚪 Log out", use_container_width=True):
            st.session_state.pop("user", None)
            st.rerun()

    if page == "System Overview":
        _page_overview()
    elif page == "ML Model & Retraining":
        _page_ml_model(admin)
    elif page == "Users Directory":
        _page_users(admin)
    elif page == "SQLite DB & Email Logs":
        _page_logs()


def _page_overview():
    st.markdown(
        """
        <div class="sb-banner">
          <h2>Administrator System Overview</h2>
          <p>Monitor platform usage, scikit-learn ML categorization performance, and system services.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with get_db() as conn:
        total_users = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
        total_txns = conn.execute("SELECT COUNT(*) AS c FROM transactions").fetchone()["c"]
        pending_corr = conn.execute(
            "SELECT COUNT(*) AS c FROM category_corrections WHERE status = 'pending'"
        ).fetchone()["c"]
        open_anom = conn.execute(
            "SELECT COUNT(*) AS c FROM flags WHERE flag_type = 'anomaly' AND status = 'open'"
        ).fetchone()["c"]
        emails = conn.execute("SELECT COUNT(*) AS c FROM email_logs").fetchone()["c"]
        active_model = conn.execute(
            "SELECT * FROM ml_models WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Registered Users", total_users)
    c2.metric("Total Transactions", total_txns)
    c3.metric("Pending Corrections", pending_corr)
    c4.metric("Open Anomalies", open_anom)
    c5.metric("Emails Dispatched", emails)

    if active_model:
        st.subheader(f"Active Production ML Model — {active_model['version']}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{active_model['accuracy']*100:.2f}%")
        m2.metric("Macro Precision", f"{active_model['precision_score']*100:.2f}%")
        m3.metric("Macro Recall", f"{active_model['recall_score']*100:.2f}%")
        m4.metric("Macro F1-Score", f"{active_model['macro_f1']*100:.2f}%")
        st.caption(
            f"Trained by **{active_model['trained_by']}** on **{active_model['training_samples']:,}** samples ({active_model['trained_at']})"
        )


def _page_ml_model(admin: dict):
    st.title("ML Model Governance & Retraining")
    ds_info = get_dataset_info()

    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.info(
            f"**Real Dataset:** {ds_info['source']}  \n"
            f"**Categorization:** {ds_info['algorithm']}  \n"
            f"**Anomaly:** {ds_info['anomaly_algorithm']} · **Forecasting:** {ds_info['forecasting_algorithm']}"
        )
    with col_b:
        if st.button("🔄 Retrain ML Model Now", type="primary", use_container_width=True):
            with st.spinner("Retraining scikit-learn pipeline & evaluating 20% test split..."):
                res = retrain_and_evaluate_model(admin["name"])
            st.success(
                f"Trained **{res['version']}** — Accuracy: **{res['accuracy']*100:.2f}%**, Macro-F1: **{res['macro_f1']*100:.2f}%**"
            )
            st.rerun()

    # Confusion Matrix & Per-Class Report
    ev = get_evaluation_report()
    if ev:
        st.subheader("Confusion Matrix & Per-Class Classification Report (Held-out 20% Real Test Set)")
        cm_col, rep_col = st.columns([1.4, 1])
        with cm_col:
            fig = px.imshow(
                ev["confusion_matrix"],
                x=ev["labels"],
                y=ev["labels"],
                text_auto=True,
                color_continuous_scale="Greens",
                labels=dict(x="Predicted Category", y="Actual Category", color="Count"),
                title=f"Confusion Matrix (Accuracy {ev['accuracy']*100:.2f}% | Macro-F1 {ev['macro_f1']*100:.2f}%)",
            )
            fig.update_layout(height=470, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)
        with rep_col:
            df_rep = pd.DataFrame(ev["per_class"])
            df_rep["precision"] = (df_rep["precision"] * 100).round(2).astype(str) + "%"
            df_rep["recall"] = (df_rep["recall"] * 100).round(2).astype(str) + "%"
            df_rep["f1"] = (df_rep["f1"] * 100).round(2).astype(str) + "%"
            st.dataframe(df_rep, use_container_width=True, hide_index=True, height=430)

    # User Corrections Queue
    st.subheader("User Category Corrections Queue")
    with get_db() as conn:
        corrections = [
            dict(r)
            for r in conn.execute(
                """
                SELECT cc.*, u.name AS user_name, u.email AS user_email
                FROM category_corrections cc
                JOIN users u ON u.id = cc.user_id
                ORDER BY CASE WHEN cc.status = 'pending' THEN 0 ELSE 1 END, cc.id DESC
                """
            ).fetchall()
        ]
        models = [dict(r) for r in conn.execute("SELECT * FROM ml_models ORDER BY id DESC").fetchall()]

    for c in corrections:
        with st.container(border=True):
            x1, x2, x3 = st.columns([3, 1.5, 1.5])
            x1.markdown(
                f"**{c['description']}**  \n"
                f"~~{c['predicted_category_name']}~~ → **{c['corrected_category_name']}** "
                f"*(by {c['user_name']} — {c['feedback_reason'] or 'Manual correction'})*"
            )
            x2.markdown(f"Status: **`{c['status'].upper()}`**")
            with x3:
                b1, b2 = st.columns(2)
                if b1.button("✅ Approve", key=f"app_{c['id']}", use_container_width=True):
                    with get_db() as conn:
                        conn.execute("UPDATE category_corrections SET status='approved' WHERE id=?", (c["id"],))
                    st.rerun()
                if b2.button("❌ Reject", key=f"rej_{c['id']}", use_container_width=True):
                    with get_db() as conn:
                        conn.execute("UPDATE category_corrections SET status='rejected' WHERE id=?", (c["id"],))
                    st.rerun()

    st.subheader("ML Model Version History")
    if models:
        st.dataframe(
            pd.DataFrame(models)[
                ["version", "training_samples", "accuracy", "precision_score", "recall_score", "macro_f1", "trained_by", "is_active", "trained_at"]
            ],
            use_container_width=True,
            hide_index=True,
        )


def _page_users(admin: dict):
    st.title("Users Directory")
    with get_db() as conn:
        users = [
            dict(r)
            for r in conn.execute(
                """
                SELECT u.id, u.name, u.email, u.role, u.preferred_currency, u.created_at,
                       (SELECT COUNT(*) FROM financial_accounts a WHERE a.user_id = u.id) AS accounts,
                       (SELECT COUNT(*) FROM transactions t WHERE t.user_id = u.id) AS transactions,
                       (SELECT COUNT(*) FROM budgets b WHERE b.user_id = u.id) AS budgets
                FROM users u ORDER BY u.id ASC
                """
            ).fetchall()
        ]
    st.dataframe(pd.DataFrame(users), use_container_width=True, hide_index=True)

    st.subheader("Change User Role")
    other_users = [u for u in users if u["id"] != admin["id"]]
    if other_users:
        sel = st.selectbox("Select User", other_users, format_func=lambda u: f"{u['name']} ({u['email']}) — {u['role']}")
        new_role = st.selectbox("New Role", ["user", "admin"], index=0 if sel["role"] == "user" else 1)
        if st.button("Update Role", type="primary"):
            with get_db() as conn:
                conn.execute("UPDATE users SET role = ? WHERE id = ?", (new_role, sel["id"]))
            st.success(f"Updated {sel['name']} to {new_role}.")
            st.rerun()


def _page_logs():
    st.title("Live SQLite Database & Email Gateway Logs")
    tables = [
        "users", "financial_accounts", "categories", "transactions",
        "budgets", "savings_goals", "shared_budgets", "shared_expenses",
        "alerts", "flags", "category_corrections", "ml_models", "email_logs"
    ]
    with get_db() as conn:
        stats = [{"Table": t, "Persisted Rows": conn.execute(f"SELECT COUNT(*) AS c FROM {t}").fetchone()["c"]} for t in tables]
        emails = [dict(r) for r in conn.execute("SELECT recipient_email, type, subject, body, sent_at FROM email_logs ORDER BY id DESC LIMIT 40").fetchall()]

    st.subheader("Live SQLite Tables (`smart_budget.db`)")
    st.dataframe(pd.DataFrame(stats), use_container_width=True, hide_index=True)

    st.subheader("Email Gateway Delivery Log")
    if emails:
        st.dataframe(pd.DataFrame(emails), use_container_width=True, hide_index=True)
    else:
        st.info("No emails logged yet.")
