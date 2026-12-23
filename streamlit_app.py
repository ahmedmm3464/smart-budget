import os
import secrets
import sys
from datetime import datetime, timedelta

import streamlit as st

# Ensure repo root is on PYTHONPATH on Streamlit Community Cloud
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from server.core.security import hash_password, verify_password
from server.db.database import get_db
from server.db.seed import seed_database
from server.services.ml_service import (
    get_evaluation_report,
    load_and_train_classifier,
    retrain_and_evaluate_model,
)
from server.services.notification_service import send_email
from st_admin_pages import render_admin_portal
from st_user_pages import render_user_portal

st.set_page_config(
    page_title="Smart Budget — Intelligent Personal Finance",
    page_icon="💚",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
  div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 14px 18px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .sb-banner {
    background: linear-gradient(135deg, #0d1914 0%, #064e3b 100%);
    color: #ecfdf5;
    padding: 1.4rem 1.8rem;
    border-radius: 16px;
    margin-bottom: 1.2rem;
  }
  .sb-banner h2 { color: #ffffff; margin: 0 0 0.25rem 0; }
  .sb-banner p { color: #a7f3d0; margin: 0; font-size: 0.9rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing Smart Budget SQLite DB & scikit-learn ML models...")
def bootstrap_app():
    seed_database(force=False)
    load_and_train_classifier()
    if get_evaluation_report() is None:
        retrain_and_evaluate_model("Streamlit Cloud Bootstrap")
    return True


bootstrap_app()


def _seed_default_categories(conn, user_id: int):
    defaults = [
        ("Food", "expense", "utensils", "#10b981"),
        ("Transport", "expense", "car", "#3b82f6"),
        ("Utilities", "expense", "zap", "#f59e0b"),
        ("Shopping", "expense", "shopping-bag", "#8b5cf6"),
        ("Entertainment", "expense", "gamepad-2", "#ec4899"),
        ("Healthcare", "expense", "heart-pulse", "#ef4444"),
        ("Education", "expense", "graduation-cap", "#06b6d4"),
        ("Housing", "expense", "home", "#6366f1"),
        ("Salary", "income", "briefcase", "#059669"),
        ("Freelance", "income", "laptop", "#14b8a6"),
    ]
    conn.executemany(
        "INSERT INTO categories (user_id, name, type, icon, color, is_default) VALUES (?, ?, ?, ?, ?, 1)",
        [(user_id, n, t, i, c) for n, t, i, c in defaults],
    )


def login_user(email: str, password: str):
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE lower(email) = ?", (email.strip().lower(),)
        ).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "role": row["role"],
            "preferred_currency": row["preferred_currency"],
            "reporting_period": row["reporting_period"],
            "data_sharing_enabled": row["data_sharing_enabled"],
        }


def render_auth_screen():
    col_l, col_c, col_r = st.columns([1, 1.4, 1])
    with col_c:
        st.markdown(
            """
            <div class="sb-banner" style="text-align:center;">
              <h2>💚 Smart Budget</h2>
              <p>Intelligent Personal Finance Management System (SQLite + scikit-learn ML)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_login, tab_reg, tab_forgot = st.tabs(["Log in", "Register", "Forgot Password"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email", value=st.session_state.get("prefill_email", ""))
                password = st.text_input(
                    "Password", type="password", value=st.session_state.get("prefill_pw", "")
                )
                submitted = st.form_submit_button("Log in", use_container_width=True, type="primary")
                if submitted:
                    user = login_user(email, password)
                    if user:
                        st.session_state["user"] = user
                        st.rerun()
                    else:
                        st.error("Invalid email or password")

            st.caption("Quick Demo Accounts (click to sign in instantly):")
            d1, d2, d3 = st.columns(3)
            if d1.button("👤 User (Ahmed)", use_container_width=True):
                st.session_state["user"] = login_user("ahmed@smartbudget.ai", "SmartBudget@123")
                st.rerun()
            if d2.button("👥 Member (Salah)", use_container_width=True):
                st.session_state["user"] = login_user("salah@smartbudget.ai", "SmartBudget@123")
                st.rerun()
            if d3.button("🛡️ Admin Portal", use_container_width=True):
                st.session_state["user"] = login_user("admin@smartbudget.ai", "Admin@123")
                st.rerun()

        with tab_reg:
            with st.form("register_form"):
                r_name = st.text_input("Full Name")
                r_email = st.text_input("Email Address")
                r_pw = st.text_input("Password (min 6 chars)", type="password")
                r_pw2 = st.text_input("Confirm Password", type="password")
                if st.form_submit_button("Create Account", use_container_width=True, type="primary"):
                    if not r_name.strip() or "@" not in r_email or len(r_pw) < 6:
                        st.error("Please fill all fields with a valid email and password (6+ chars).")
                    elif r_pw != r_pw2:
                        st.error("Password and confirm password do not match.")
                    else:
                        with get_db() as conn:
                            exists = conn.execute(
                                "SELECT id FROM users WHERE lower(email) = ?",
                                (r_email.strip().lower(),),
                            ).fetchone()
                            if exists:
                                st.error("An account with this email is already registered.")
                            else:
                                cur = conn.execute(
                                    "INSERT INTO users (name, email, password_hash, role) VALUES (?, ?, ?, 'user')",
                                    (r_name.strip(), r_email.strip().lower(), hash_password(r_pw)),
                                )
                                uid = cur.lastrowid
                                conn.execute("INSERT INTO notification_preferences (user_id) VALUES (?)", (uid,))
                                _seed_default_categories(conn, uid)
                                conn.execute(
                                    "INSERT INTO financial_accounts (user_id, name, type, balance, currency) VALUES (?, 'Main Bank Account', 'Bank Account', 1000.0, 'USD')",
                                    (uid,),
                                )
                        st.session_state["user"] = login_user(r_email, r_pw)
                        st.rerun()

        with tab_forgot:
            with st.form("forgot_form"):
                f_email = st.text_input("Registered Email")
                if st.form_submit_button("Send Reset Link", use_container_width=True):
                    with get_db() as conn:
                        u = conn.execute(
                            "SELECT id, email FROM users WHERE lower(email) = ?",
                            (f_email.strip().lower(),),
                        ).fetchone()
                        if u:
                            tok = secrets.token_urlsafe(16)
                            exp = (datetime.now() + timedelta(minutes=30)).isoformat()
                            conn.execute(
                                "INSERT INTO password_resets (user_id, token, expires_at) VALUES (?, ?, ?)",
                                (u["id"], tok, exp),
                            )
                            send_email(
                                conn,
                                u["id"],
                                u["email"],
                                "Smart Budget Password Reset",
                                f"Reset token: {tok}",
                                "password_reset",
                            )
                            st.info(f"Demo Reset Token (from Email Gateway): `{tok}`")
                    st.success("If an account exists for that email, a password reset link has been sent.")


def main():
    user = st.session_state.get("user")
    if not user:
        render_auth_screen()
        return

    if user.get("role") == "admin":
        render_admin_portal(user)
    else:
        render_user_portal(user)


if __name__ == "__main__":
    main()
