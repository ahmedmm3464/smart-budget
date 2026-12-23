import csv
import io
import json
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from server.core.security import hash_password, verify_password
from server.db.database import get_db
from server.services.ml_service import (
    check_anomaly_transaction,
    check_duplicate_transaction,
    generate_spending_forecast,
    predict_category_for_user,
)
from server.services.notification_service import (
    dispatch_alert,
    evaluate_budget_alerts,
    get_preferences,
)


def fmt(amount: float, currency: str = "USD") -> str:
    syms = {"USD": "$", "EGP": "EGP ", "EUR": "€", "GBP": "£", "SAR": "SAR "}
    return f"{syms.get(currency, '$')}{float(amount or 0):,.2f}"


def render_user_portal(user: dict):
    with st.sidebar:
        st.markdown("### 💚 Smart Budget")
        st.caption(f"**{user['name']}**  \n`{user['email']}` · `{user['preferred_currency']}`")
        st.divider()
        page = st.radio(
            "Navigation",
            [
                "📊 Dashboard",
                "💳 Transactions",
                "🏷️ Categories",
                "🏦 Accounts & Currency",
                "🎯 Budgets & Alerts",
                "🐷 Savings Goals",
                "📈 Analytics & Reports",
                "✨ AI Categorization",
                "🔮 Spending Forecast",
                "⚠️ Anomalies & Duplicates",
                "💡 Smart Insights",
                "👥 Shared Budgets",
                "⚙️ Profile & Settings",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        if st.button("🚪 Log out", use_container_width=True):
            st.session_state.pop("user", None)
            st.rerun()

    if page == "📊 Dashboard":
        _page_dashboard(user)
    elif page == "💳 Transactions":
        _page_transactions(user)
    elif page == "🏷️ Categories":
        _page_categories(user)
    elif page == "🏦 Accounts & Currency":
        _page_accounts(user)
    elif page == "🎯 Budgets & Alerts":
        _page_budgets(user)
    elif page == "🐷 Savings Goals":
        _page_savings(user)
    elif page == "📈 Analytics & Reports":
        _page_analytics(user)
    elif page == "✨ AI Categorization":
        _page_ai_categorization(user)
    elif page == "🔮 Spending Forecast":
        _page_forecasting(user)
    elif page == "⚠️ Anomalies & Duplicates":
        _page_anomalies(user)
    elif page == "💡 Smart Insights":
        _page_insights(user)
    elif page == "👥 Shared Budgets":
        _page_shared_budgets(user)
    elif page == "⚙️ Profile & Settings":
        _page_settings(user)


def _page_dashboard(user: dict):
    cur = user["preferred_currency"]
    month = st.sidebar.text_input("Dashboard Month (YYYY-MM)", value=datetime.now().strftime("%Y-%m"))
    st.markdown(
        f"""
        <div class="sb-banner">
          <h2>Good day, {user['name'].split()[0]}</h2>
          <p>Your personal financial overview for {month}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with get_db() as conn:
        bal = conn.execute(
            "SELECT COALESCE(SUM(balance), 0) AS v FROM financial_accounts WHERE user_id = ?", (user["id"],)
        ).fetchone()["v"]
        inc = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS v FROM transactions WHERE user_id = ? AND type='income' AND substr(date,1,7)=?",
            (user["id"], month),
        ).fetchone()["v"]
        exp = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS v FROM transactions WHERE user_id = ? AND type='expense' AND substr(date,1,7)=?",
            (user["id"], month),
        ).fetchone()["v"]
        sav = conn.execute(
            "SELECT COALESCE(SUM(current_amount), 0) AS v FROM savings_goals WHERE user_id = ?", (user["id"],)
        ).fetchone()["v"]

        cf_rows = conn.execute(
            "SELECT substr(date,1,7) AS month, type, SUM(amount) AS total FROM transactions WHERE user_id=? GROUP BY month, type ORDER BY month ASC",
            (user["id"],),
        ).fetchall()
        cat_rows = conn.execute(
            """
            SELECT COALESCE(c.name,'Other') AS Category, SUM(t.amount) AS Amount
            FROM transactions t LEFT JOIN categories c ON c.id = t.category_id
            WHERE t.user_id=? AND t.type='expense' AND substr(t.date,1,7)=?
            GROUP BY Category ORDER BY Amount DESC
            """,
            (user["id"], month),
        ).fetchall()
        recent = conn.execute(
            """
            SELECT t.date AS Date, t.description AS Description, COALESCE(c.name,'Uncategorized') AS Category,
                   t.type AS Type, a.name AS Account, t.amount AS Amount
            FROM transactions t
            LEFT JOIN categories c ON c.id = t.category_id
            LEFT JOIN financial_accounts a ON a.id = t.account_id
            WHERE t.user_id=? ORDER BY t.date DESC, t.id DESC LIMIT 8
            """,
            (user["id"],),
        ).fetchall()
        budgets = conn.execute(
            "SELECT b.limit_amount, c.id AS cid, c.name FROM budgets b JOIN categories c ON c.id=b.category_id WHERE b.user_id=? AND b.period='monthly'",
            (user["id"],),
        ).fetchall()
        b_health = []
        for b in budgets:
            sp = conn.execute(
                "SELECT COALESCE(SUM(amount),0) AS s FROM transactions WHERE user_id=? AND category_id=? AND type='expense' AND substr(date,1,7)=?",
                (user["id"], b["cid"], month),
            ).fetchone()["s"]
            b_health.append((b["name"], float(sp), float(b["limit_amount"])))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Balance", fmt(bal, cur))
    k2.metric("Monthly Income", fmt(inc, cur))
    k3.metric("Monthly Expenses", fmt(exp, cur))
    k4.metric("Total Savings", fmt(sav, cur))

    c_left, c_right = st.columns([1.6, 1])
    with c_left:
        if cf_rows:
            df_cf = pd.DataFrame([dict(r) for r in cf_rows])
            fig = px.bar(
                df_cf, x="month", y="total", color="type", barmode="group",
                color_discrete_map={"income": "#10b981", "expense": "#f43f5e"},
                title="Cash Flow (Income vs Expenses)",
            )
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
    with c_right:
        if cat_rows:
            df_cat = pd.DataFrame([dict(r) for r in cat_rows])
            fig2 = px.pie(df_cat, names="Category", values="Amount", hole=0.55, title=f"Spending by Category ({month})")
            fig2.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info(f"No expense records for {month}.")

    b_left, b_right = st.columns([1.6, 1])
    with b_left:
        st.subheader("Recent Transactions")
        if recent:
            st.dataframe(pd.DataFrame([dict(r) for r in recent]), use_container_width=True, hide_index=True)
    with b_right:
        st.subheader("Budget Health")
        for name, sp, lim in b_health:
            pct = min(sp / lim, 1.0) if lim > 0 else 0.0
            st.write(f"**{name}** — {fmt(sp, cur)} / {fmt(lim, cur)} ({(sp/lim*100) if lim else 0:.0f}%)")
            st.progress(pct)


def _page_transactions(user: dict):
    st.title("Transactions")
    with get_db() as conn:
        accounts = [dict(r) for r in conn.execute("SELECT * FROM financial_accounts WHERE user_id=?", (user["id"],)).fetchall()]
        categories = [dict(r) for r in conn.execute("SELECT * FROM categories WHERE user_id=? ORDER BY name", (user["id"],)).fetchall()]

    with st.expander("➕ Add New Transaction (with Live ML Categorization)", expanded=False):
        desc_live = st.text_input("Description", placeholder="e.g., UBER TRIP AIRPORT, STARBUCKS COFFEE, CVS PHARMACY")
        pred_cat_id = None
        if len(desc_live.strip()) >= 3:
            with get_db() as conn:
                pred = predict_category_for_user(conn, user["id"], desc_live)
            if pred["predicted_category_name"]:
                st.success(
                    f"✨ ML Suggestion: **{pred['predicted_category_name']}** ({int(pred['confidence']*100)}% confidence)"
                )
                pred_cat_id = pred["predicted_category_id"]

        with st.form("add_txn_form"):
            c1, c2, c3 = st.columns(3)
            ttype = c1.selectbox("Type", ["expense", "income"])
            amount = c2.number_input("Amount", min_value=0.01, value=50.0, step=1.0)
            dt = c3.date_input("Date", value=datetime.now().date())
            c4, c5 = st.columns(2)
            acc = c4.selectbox("Account", accounts, format_func=lambda a: f"{a['name']} ({fmt(a['balance'], a['currency'])})")
            cat_opts = [None] + [c for c in categories if c["type"] == ttype]
            cat = c5.selectbox(
                "Category (blank = Auto ML)",
                cat_opts,
                format_func=lambda c: "✨ Auto-predict with ML" if c is None else c["name"],
            )
            if st.form_submit_button("Save Transaction", type="primary"):
                if not desc_live.strip():
                    st.error("Please enter a description above first.")
                else:
                    with get_db() as conn:
                        pred = predict_category_for_user(conn, user["id"], desc_live)
                        final_cat = cat["id"] if cat else pred["predicted_category_id"]
                        needs_rev = 1 if (cat is None and pred["needs_manual_review"]) else 0
                        cur = conn.execute(
                            """
                            INSERT INTO transactions
                                (user_id, account_id, category_id, type, amount, currency, date, description,
                                 predicted_category_id, prediction_confidence, needs_manual_review)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                user["id"], acc["id"], final_cat, ttype, float(amount),
                                user["preferred_currency"], dt.strftime("%Y-%m-%d"), desc_live.strip(),
                                pred["predicted_category_id"], pred["confidence"], needs_rev,
                            ),
                        )
                        tid = cur.lastrowid
                        delta = float(amount) if ttype == "income" else -float(amount)
                        conn.execute("UPDATE financial_accounts SET balance = ROUND(balance + ?, 2) WHERE id = ?", (delta, acc["id"]))
                        dup = check_duplicate_transaction(conn, user["id"], tid, float(amount), dt.strftime("%Y-%m-%d"), acc["id"], desc_live.strip())
                        anom = check_anomaly_transaction(conn, user["id"], tid, float(amount), final_cat, ttype, desc_live.strip())
                        if ttype == "expense" and final_cat:
                            evaluate_budget_alerts(conn, user["id"], final_cat, dt.strftime("%Y-%m-%d"))
                    msg = "Transaction saved and account balance updated!"
                    if dup:
                        st.warning(f"Duplicate flagged: {dup['reason']}")
                    if anom:
                        st.warning(f"Anomaly flagged: {anom['reason']}")
                    st.success(msg)
                    st.rerun()

    # Search & Filter bar
    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    q = f1.text_input("🔍 Search description or category")
    f_type = f2.selectbox("Type", ["All", "income", "expense"])
    f_cat = f3.selectbox("Category", ["All"] + [c["name"] for c in categories])
    sort_by = f4.selectbox("Sort", ["Newest", "Oldest", "Highest Amount", "Lowest Amount"])

    query = """
        SELECT t.id, t.date, t.description, COALESCE(c.name,'Uncategorized') AS category,
               t.type, a.name AS account, t.amount, t.currency
        FROM transactions t
        LEFT JOIN categories c ON c.id = t.category_id
        LEFT JOIN financial_accounts a ON a.id = t.account_id
        WHERE t.user_id = ?
    """
    params = [user["id"]]
    if q.strip():
        query += " AND (lower(t.description) LIKE ? OR lower(COALESCE(c.name,'')) LIKE ?)"
        params.extend([f"%{q.strip().lower()}%", f"%{q.strip().lower()}%"])
    if f_type != "All":
        query += " AND t.type = ?"
        params.append(f_type)
    if f_cat != "All":
        query += " AND c.name = ?"
        params.append(f_cat)
    order_map = {
        "Newest": "t.date DESC, t.id DESC",
        "Oldest": "t.date ASC",
        "Highest Amount": "t.amount DESC",
        "Lowest Amount": "t.amount ASC",
    }
    query += f" ORDER BY {order_map[sort_by]}"

    with get_db() as conn:
        rows = [dict(r) for r in conn.execute(query, params).fetchall()]

    df = pd.DataFrame(rows)
    if not df.empty:
        st.dataframe(df, use_container_width=True, hide_index=True)
        col_dl, col_del = st.columns([1, 2])
        col_dl.download_button(
            "⬇️ Export CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="smart_budget_transactions.csv",
            mime="text/csv",
        )
        with col_del:
            del_id = st.selectbox("Delete Transaction by ID", [None] + df["id"].tolist())
            if del_id and st.button("🗑️ Confirm Delete"):
                with get_db() as conn:
                    old = conn.execute("SELECT * FROM transactions WHERE id=? AND user_id=?", (del_id, user["id"])).fetchone()
                    if old:
                        delta = old["amount"] if old["type"] == "income" else -old["amount"]
                        conn.execute("UPDATE financial_accounts SET balance = ROUND(balance - ?, 2) WHERE id=?", (delta, old["account_id"]))
                        conn.execute("DELETE FROM transactions WHERE id=?", (del_id,))
                st.success("Transaction deleted and account balance recalculated.")
                st.rerun()
    else:
        st.info("No transactions match your filters.")

    # CSV Import
    with st.expander("📤 Import CSV with ML Categorization"):
        up = st.file_uploader("Upload CSV (columns: date,description,type,amount)", type=["csv"])
        if up:
            reader = csv.DictReader(io.StringIO(up.getvalue().decode("utf-8-sig")))
            preview = []
            with get_db() as conn:
                for r in reader:
                    n = {k.strip().lower(): (v.strip() if v else "") for k, v in r.items() if k}
                    try:
                        amt = float(n.get("amount", 0))
                        if amt > 0 and n.get("description"):
                            p = predict_category_for_user(conn, user["id"], n["description"])
                            preview.append({
                                "date": n.get("date", datetime.now().strftime("%Y-%m-%d"))[:10],
                                "description": n["description"],
                                "type": n.get("type", "expense").lower(),
                                "amount": amt,
                                "predicted_category": p["predicted_category_name"] or "Manual",
                                "cat_id": p["predicted_category_id"],
                                "conf": p["confidence"],
                            })
                    except Exception:
                        pass
            if preview:
                st.dataframe(pd.DataFrame(preview)[["date", "description", "type", "amount", "predicted_category"]], use_container_width=True, hide_index=True)
                if st.button(f"Confirm Import ({len(preview)} records)", type="primary"):
                    with get_db() as conn:
                        acc_id = accounts[0]["id"]
                        for item in preview:
                            conn.execute(
                                "INSERT INTO transactions (user_id, account_id, category_id, type, amount, currency, date, description, predicted_category_id, prediction_confidence) VALUES (?,?,?,?,?,?,?,?,?,?)",
                                (user["id"], acc_id, item["cat_id"], item["type"], item["amount"], user["preferred_currency"], item["date"], item["description"], item["cat_id"], item["conf"]),
                            )
                            delta = item["amount"] if item["type"] == "income" else -item["amount"]
                            conn.execute("UPDATE financial_accounts SET balance = ROUND(balance + ?, 2) WHERE id=?", (delta, acc_id))
                    st.success(f"Imported {len(preview)} transactions!")
                    st.rerun()


def _page_categories(user: dict):
    st.title("Categories")
    with st.form("new_cat"):
        c1, c2, c3 = st.columns([2, 1, 1])
        name = c1.text_input("Category Name", placeholder="e.g., Fitness, Subscriptions")
        ctype = c2.selectbox("Type", ["expense", "income"])
        color = c3.color_picker("Color", "#10b981")
        if st.form_submit_button("Add Category", type="primary") and name.strip():
            with get_db() as conn:
                conn.execute("INSERT INTO categories (user_id, name, type, color, is_default) VALUES (?,?,?,?,0)", (user["id"], name.strip(), ctype, color))
            st.success(f"Category '{name}' created.")
            st.rerun()

    with get_db() as conn:
        cats = [
            dict(r)
            for r in conn.execute(
                "SELECT c.id, c.name, c.type, (SELECT COUNT(*) FROM transactions t WHERE t.category_id=c.id AND t.user_id=?) AS transactions FROM categories c WHERE c.user_id=? ORDER BY c.type DESC, c.name",
                (user["id"], user["id"]),
            ).fetchall()
        ]
    st.dataframe(pd.DataFrame(cats), use_container_width=True, hide_index=True)


def _page_accounts(user: dict):
    st.title("Financial Accounts & Currency Converter")
    with get_db() as conn:
        accs = [dict(r) for r in conn.execute("SELECT * FROM financial_accounts WHERE user_id=?", (user["id"],)).fetchall()]
    total = sum(float(a["balance"]) for a in accs)
    st.metric("Consolidated Net Balance", fmt(total, "USD"))

    cols = st.columns(max(len(accs), 1))
    for idx, a in enumerate(accs):
        with cols[idx % len(cols)]:
            st.metric(f"{a['name']} ({a['type']})", fmt(a["balance"], a["currency"]))

    with st.expander("➕ Add Financial Account"):
        with st.form("add_acc"):
            a1, a2, a3, a4 = st.columns(4)
            aname = a1.text_input("Account Name")
            atype = a2.selectbox("Type", ["Bank Account", "Credit Card", "Cash", "Savings", "Investment"])
            abal = a3.number_input("Initial Balance", value=0.0)
            acur = a4.selectbox("Currency", ["USD", "EGP", "EUR", "GBP", "SAR"])
            if st.form_submit_button("Add Account", type="primary") and aname.strip():
                with get_db() as conn:
                    conn.execute("INSERT INTO financial_accounts (user_id, name, type, balance, currency) VALUES (?,?,?,?,?)", (user["id"], aname.strip(), atype, abal, acur))
                st.rerun()

    st.subheader("Live Currency Converter")
    cv1, cv2, cv3 = st.columns(3)
    amt = cv1.number_input("Amount", min_value=0.01, value=100.0)
    f_c = cv2.selectbox("From", ["USD", "EGP", "EUR", "GBP", "SAR"], index=0)
    t_c = cv3.selectbox("To", ["USD", "EGP", "EUR", "GBP", "SAR"], index=1)
    with get_db() as conn:
        r = conn.execute("SELECT rate FROM exchange_rates WHERE base_currency=? AND target_currency=?", (f_c, t_c)).fetchone()
    if r:
        st.success(f"**{fmt(amt, f_c)}** = **{fmt(amt * float(r['rate']), t_c)}** *(Rate: 1 {f_c} = {r['rate']} {t_c})*")


def _page_budgets(user: dict):
    st.title("Budgets & Alerts")
    month = datetime.now().strftime("%Y-%m")
    with get_db() as conn:
        cats = [dict(r) for r in conn.execute("SELECT * FROM categories WHERE user_id=? AND type='expense'", (user["id"],)).fetchall()]
        budgets = [
            dict(r)
            for r in conn.execute(
                "SELECT b.*, c.name AS category_name FROM budgets b JOIN categories c ON c.id=b.category_id WHERE b.user_id=?",
                (user["id"],),
            ).fetchall()
        ]
        alerts = [dict(r) for r in conn.execute("SELECT * FROM alerts WHERE user_id=? ORDER BY id DESC LIMIT 20", (user["id"],)).fetchall()]
        prefs = get_preferences(conn, user["id"])

    with st.expander("➕ Create Budget"):
        with st.form("add_budget"):
            b1, b2, b3 = st.columns(3)
            cat = b1.selectbox("Category", cats, format_func=lambda c: c["name"])
            lim = b2.number_input("Monthly Limit ($)", min_value=1.0, value=300.0)
            thr = b3.slider("Alert Threshold (%)", 50, 95, 80)
            if st.form_submit_button("Save Budget", type="primary"):
                with get_db() as conn:
                    exists = conn.execute("SELECT id FROM budgets WHERE user_id=? AND category_id=? AND period='monthly'", (user["id"], cat["id"])).fetchone()
                    if exists:
                        st.error("A monthly budget already exists for this category.")
                    else:
                        conn.execute("INSERT INTO budgets (user_id, category_id, period, limit_amount, alert_threshold) VALUES (?,?,'monthly',?,?)", (user["id"], cat["id"], lim, thr))
                        st.rerun()

    for b in budgets:
        with get_db() as conn:
            sp = conn.execute(
                "SELECT COALESCE(SUM(amount),0) AS s FROM transactions WHERE user_id=? AND category_id=? AND type='expense' AND substr(date,1,7)=?",
                (user["id"], b["category_id"], month),
            ).fetchone()["s"]
        pct = (float(sp) / float(b["limit_amount"])) * 100 if b["limit_amount"] > 0 else 0
        status = "🔴 Exceeded" if pct >= 100 else ("🟠 Warning" if pct >= b["alert_threshold"] else "🟢 Healthy")
        with st.container(border=True):
            st.write(f"**{b['category_name']}** ({status}) — Spent **{fmt(sp)}** / **{fmt(b['limit_amount'])}** ({pct:.1f}%)")
            st.progress(min(pct / 100.0, 1.0))

    c_al, c_pr = st.columns([2, 1])
    with c_al:
        st.subheader("Recent Alerts")
        for a in alerts[:10]:
            st.warning(f"**{a['title']}** — {a['message']} *({a['created_at'][:16]})*") if a["severity"] in ("danger", "warning") else st.info(f"**{a['title']}** — {a['message']}")
    with c_pr:
        st.subheader("Notification Preferences")
        with st.form("prefs_form"):
            p1 = st.checkbox("Budget Alerts", value=bool(prefs["budget_alerts"]))
            p2 = st.checkbox("Anomaly Alerts", value=bool(prefs["anomaly_alerts"]))
            p3 = st.checkbox("Duplicate Alerts", value=bool(prefs["duplicate_alerts"]))
            p4 = st.checkbox("Shared Invites", value=bool(prefs["shared_invites"]))
            p5 = st.checkbox("Email Delivery", value=bool(prefs["email_enabled"]))
            if st.form_submit_button("Save Preferences"):
                with get_db() as conn:
                    conn.execute(
                        "UPDATE notification_preferences SET budget_alerts=?, anomaly_alerts=?, duplicate_alerts=?, shared_invites=?, email_enabled=? WHERE user_id=?",
                        (int(p1), int(p2), int(p3), int(p4), int(p5), user["id"]),
                    )
                st.success("Preferences updated.")


def _page_savings(user: dict):
    st.title("Savings Goals")
    with st.expander("➕ Create Savings Goal"):
        with st.form("new_goal"):
            g1, g2, g3 = st.columns(3)
            gname = g1.text_input("Goal Name")
            gtarg = g2.number_input("Target Amount ($)", min_value=10.0, value=1000.0)
            gdate = g3.date_input("Target Date", value=datetime.now().date() + timedelta(days=120))
            if st.form_submit_button("Create Goal", type="primary") and gname.strip():
                with get_db() as conn:
                    conn.execute("INSERT INTO savings_goals (user_id, name, target_amount, current_amount, target_date, status) VALUES (?,?,?,0,?,'active')", (user["id"], gname.strip(), gtarg, gdate.strftime("%Y-%m-%d")))
                st.rerun()

    with get_db() as conn:
        goals = [dict(r) for r in conn.execute("SELECT * FROM savings_goals WHERE user_id=? ORDER BY status ASC", (user["id"],)).fetchall()]

    for g in goals:
        pct = min(float(g["current_amount"]) / float(g["target_amount"]), 1.0) if g["target_amount"] > 0 else 0
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"**{g['name']}** — {fmt(g['current_amount'])} / {fmt(g['target_amount'])} ({pct*100:.1f}%) · Target: `{g['target_date']}`")
            c1.progress(pct)
            if g["status"] == "achieved":
                c2.success("✅ Achieved!")
            else:
                if c2.button("+$100 Contribute", key=f"c_{g['id']}", use_container_width=True):
                    new_amt = float(g["current_amount"]) + 100.0
                    st_val = "achieved" if new_amt >= float(g["target_amount"]) else "active"
                    with get_db() as conn:
                        conn.execute("UPDATE savings_goals SET current_amount=?, status=? WHERE id=?", (new_amt, st_val, g["id"]))
                    st.rerun()


def _page_analytics(user: dict):
    st.title("Analytics & Financial Reports")
    d1, d2 = st.columns(2)
    date_from = d1.date_input("From", value=datetime.now().date() - timedelta(days=180))
    date_to = d2.date_input("To", value=datetime.now().date())

    with get_db() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT t.date, t.description, COALESCE(c.name,'Uncategorized') AS category, t.type, t.amount
                FROM transactions t LEFT JOIN categories c ON c.id=t.category_id
                WHERE t.user_id=? AND t.date BETWEEN ? AND ? ORDER BY t.date DESC
                """,
                (user["id"], date_from.strftime("%Y-%m-%d"), date_to.strftime("%Y-%m-%d")),
            ).fetchall()
        ]

    if not rows:
        st.info("No records for the selected period.")
        return

    df = pd.DataFrame(rows)
    tot_inc = df[df["type"] == "income"]["amount"].sum()
    tot_exp = df[df["type"] == "expense"]["amount"].sum()
    m1, m2, m3 = st.columns(3)
    m1.metric("Report Income", fmt(tot_inc))
    m2.metric("Report Expenses", fmt(tot_exp))
    m3.metric("Net Balance", fmt(tot_inc - tot_exp))

    cat_df = df[df["type"] == "expense"].groupby("category", as_index=False)["amount"].sum().sort_values("amount", ascending=False)
    fig = px.bar(cat_df, x="category", y="amount", color="category", title="Expense Breakdown by Category")
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "⬇️ Download Financial Report (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        file_name=f"smart_budget_report_{date_from}_{date_to}.csv",
        mime="text/csv",
    )


def _page_ai_categorization(user: dict):
    st.title("AI Transaction Categorization")
    st.caption("Powered by scikit-learn TF-IDF + Logistic Regression trained on 2,000 real US bank transactions (`misatadata/us-bank-transactions`).")

    test_txt = st.text_input("🧪 Test Live ML Predictor", placeholder="Try: 'WHOLE FOODS MARKET #1024', 'UBER TRIP AIRPORT', 'CVS PHARMACY'")
    if test_txt.strip():
        with get_db() as conn:
            res = predict_category_for_user(conn, user["id"], test_txt)
        st.success(
            f"Predicted Category: **{res['predicted_category_name'] or 'Manual Review'}** · "
            f"Confidence: **{int(res['confidence']*100)}%**"
        )

    with get_db() as conn:
        txns = [
            dict(r)
            for r in conn.execute(
                """
                SELECT t.id, t.description, t.amount, c.name AS current_cat, pc.name AS pred_cat, t.prediction_confidence
                FROM transactions t
                LEFT JOIN categories c ON c.id=t.category_id
                LEFT JOIN categories pc ON pc.id=t.predicted_category_id
                WHERE t.user_id=? ORDER BY t.needs_manual_review DESC, t.id DESC LIMIT 12
                """,
                (user["id"],),
            ).fetchall()
        ]
        cats = [dict(r) for r in conn.execute("SELECT id, name FROM categories WHERE user_id=?", (user["id"],)).fetchall()]

    st.subheader("Submit a Category Correction (Feeds Admin Retraining)")
    if txns and cats:
        sel_t = st.selectbox("Select Transaction", txns, format_func=lambda t: f"{t['description']} ({fmt(t['amount'])}) — Predicted: {t['pred_cat']}")
        sel_c = st.selectbox("Correct Category", cats, format_func=lambda c: c["name"])
        reason = st.text_input("Reason (optional)", value="User manual correction")
        if st.button("Save Correction to SQLite", type="primary"):
            with get_db() as conn:
                conn.execute("UPDATE transactions SET category_id=?, needs_manual_review=0 WHERE id=?", (sel_c["id"], sel_t["id"]))
                conn.execute(
                    "INSERT INTO category_corrections (user_id, transaction_id, description, predicted_category_name, corrected_category_name, feedback_reason, status) VALUES (?,?,?,?,?,?,'pending')",
                    (user["id"], sel_t["id"], sel_t["description"], sel_t["pred_cat"] or "Unpredicted", sel_c["name"], reason),
                )
            st.success(f"Updated to '{sel_c['name']}' and queued correction for Admin ML retraining!")
            st.rerun()


def _page_forecasting(user: dict):
    st.title("Spending Forecast")
    months_ahead = st.selectbox("Forecast Horizon", [1, 2, 3], format_func=lambda m: f"Next {m} month(s)")
    with get_db() as conn:
        fc = generate_spending_forecast(conn, user["id"], months_ahead=months_ahead)

    if not fc["has_enough_data"]:
        st.info(fc["message"])
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Expected Expenses", fmt(fc["expected_expenses"]))
    k2.metric("Current Budget", fmt(fc["current_budget"]), delta=f"Room: {fmt(fc['room_remaining'])}")
    k3.metric("Expected Change", f"{fc['expected_change_pct']:+.1f}%")
    k4.metric("Confidence", fc["confidence"])

    df_t = pd.DataFrame(fc["timeline"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df_t["month"], y=df_t["income"], name="Income", marker_color="#10b981"))
    fig.add_trace(go.Bar(x=df_t["month"], y=df_t["expenses"], name="Expenses / Forecast*", marker_color="#f43f5e"))
    fig.update_layout(barmode="group", title=f"Actual vs Forecast ({fc['algorithm']})", height=360)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Forecast by Category vs Budget")
    st.dataframe(pd.DataFrame(fc["by_category"])[["category_name", "predicted_amount", "budget_limit", "remaining_projected", "exceeds_budget"]], use_container_width=True, hide_index=True)


def _page_anomalies(user: dict):
    st.title("Anomalies & Duplicate Transactions")
    with get_db() as conn:
        flags = [
            dict(r)
            for r in conn.execute(
                """
                SELECT f.*, t.description AS txn_desc, t.amount AS txn_amt, t.date AS txn_date
                FROM flags f JOIN transactions t ON t.id = f.transaction_id
                WHERE f.user_id = ? ORDER BY CASE WHEN f.status='open' THEN 0 ELSE 1 END, f.id DESC
                """,
                (user["id"],),
            ).fetchall()
        ]
    if not flags:
        st.success("No anomalies or duplicates detected.")
        return

    for f in flags:
        with st.container(border=True):
            badge = "🔴 Anomaly" if f["flag_type"] == "anomaly" else "🟠 Duplicate"
            st.markdown(f"**{badge}** (`{f['status'].upper()}`) — **{f['txn_desc']}** ({fmt(f['txn_amt'])} on {f['txn_date']})")
            st.caption(f["reason"])
            if f["status"] == "open":
                b1, b2 = st.columns(2)
                if f["flag_type"] == "anomaly":
                    if b1.button("✅ Legitimate (Mark Reviewed)", key=f"rev_{f['id']}"):
                        with get_db() as conn:
                            conn.execute("UPDATE flags SET status='reviewed' WHERE id=?", (f["id"],))
                        st.rerun()
                else:
                    if b1.button("✅ Keep Both", key=f"kb_{f['id']}"):
                        with get_db() as conn:
                            conn.execute("UPDATE flags SET status='reviewed' WHERE id=?", (f["id"],))
                        st.rerun()
                    if b2.button("🗑️ Remove Duplicate", key=f"rd_{f['id']}"):
                        with get_db() as conn:
                            txn = conn.execute("SELECT * FROM transactions WHERE id=?", (f["transaction_id"],)).fetchone()
                            if txn:
                                delta = txn["amount"] if txn["type"] == "income" else -txn["amount"]
                                conn.execute("UPDATE financial_accounts SET balance = ROUND(balance - ?, 2) WHERE id=?", (delta, txn["account_id"]))
                                conn.execute("UPDATE flags SET status='resolved' WHERE id=?", (f["id"],))
                                conn.execute("DELETE FROM transactions WHERE id=?", (f["transaction_id"],))
                        st.rerun()


def _page_insights(user: dict):
    st.title("Smart Insights & Saving Suggestions")
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT substr(t.date,1,7) AS ym, COALESCE(c.name,'Other') AS cat, SUM(t.amount) AS total
            FROM transactions t LEFT JOIN categories c ON c.id=t.category_id
            WHERE t.user_id=? AND t.type='expense' GROUP BY ym, cat ORDER BY ym ASC
            """,
            (user["id"],),
        ).fetchall()
    by_m = defaultdict(lambda: defaultdict(float))
    for r in rows:
        by_m[r["ym"]][r["cat"]] = float(r["total"])
    months = sorted(by_m.keys())
    if len(months) < 2:
        st.info("Add at least 2 months of expenses to unlock spending insights.")
        return

    cm, pm = months[-1], months[-2]
    trends = []
    for cat in sorted(set(list(by_m[cm].keys()) + list(by_m[pm].keys()))):
        cv, pv = by_m[cm].get(cat, 0.0), by_m[pm].get(cat, 0.0)
        diff = cv - pv
        pct = (diff / pv * 100) if pv > 0 else (100.0 if cv > 0 else 0.0)
        trends.append({"Category": cat, pm: round(pv, 2), cm: round(cv, 2), "Diff ($)": round(diff, 2), "Change (%)": round(pct, 1)})
        if pct >= 20 and diff >= 40:
            st.warning(f"**{cat} jumped {pct:.1f}% (+{fmt(diff)})** — Trimming 15% could save **~{fmt(cv*0.15)}/month**.")
    st.dataframe(pd.DataFrame(trends), use_container_width=True, hide_index=True)


def _page_shared_budgets(user: dict):
    st.title("Shared Budgets & Expense Splitting")
    with st.expander("➕ Create Shared Budget"):
        with st.form("new_sb"):
            s1, s2 = st.columns(2)
            sname = s1.text_input("Shared Budget Name")
            slim = s2.number_input("Monthly Limit ($)", min_value=10.0, value=1000.0)
            if st.form_submit_button("Create Shared Budget", type="primary") and sname.strip():
                with get_db() as conn:
                    cid = conn.execute("INSERT INTO shared_budgets (owner_id, name, limit_amount, period) VALUES (?,?,?,'monthly')", (user["id"], sname.strip(), slim)).lastrowid
                    conn.execute("INSERT INTO shared_budget_members (shared_budget_id, user_id, role, status) VALUES (?,?,'owner','accepted')", (cid, user["id"]))
                st.rerun()

    with get_db() as conn:
        mems = [
            dict(r)
            for r in conn.execute(
                """
                SELECT sb.*, m.role AS my_role, m.status AS my_status, u.name AS owner_name
                FROM shared_budget_members m
                JOIN shared_budgets sb ON sb.id=m.shared_budget_id
                JOIN users u ON u.id=sb.owner_id
                WHERE m.user_id=? AND m.status != 'declined'
                """,
                (user["id"],),
            ).fetchall()
        ]

    for sb in mems:
        with st.container(border=True):
            st.subheader(f"{sb['name']}  —  `{sb['my_role'].upper()}` ({sb['my_status']})")
            if sb["my_status"] == "pending":
                b1, b2 = st.columns(2)
                if b1.button("✅ Accept Invitation", key=f"acc_{sb['id']}", type="primary"):
                    with get_db() as conn:
                        conn.execute("UPDATE shared_budget_members SET status='accepted' WHERE shared_budget_id=? AND user_id=?", (sb["id"], user["id"]))
                    st.rerun()
                if b2.button("❌ Decline", key=f"dec_{sb['id']}"):
                    with get_db() as conn:
                        conn.execute("UPDATE shared_budget_members SET status='declined' WHERE shared_budget_id=? AND user_id=?", (sb["id"], user["id"]))
                    st.rerun()
                continue

            with get_db() as conn:
                members = [dict(r) for r in conn.execute("SELECT m.user_id, m.role, m.status, u.name, u.email FROM shared_budget_members m JOIN users u ON u.id=m.user_id WHERE m.shared_budget_id=?", (sb["id"],)).fetchall()]
                expenses = [dict(r) for r in conn.execute("SELECT e.*, u.name AS paid_by FROM shared_expenses e JOIN users u ON u.id=e.paid_by_user_id WHERE e.shared_budget_id=? ORDER BY e.id DESC", (sb["id"],)).fetchall()]
            spent = sum(float(e["amount"]) for e in expenses)
            st.write(f"Spent **{fmt(spent)}** / **{fmt(sb['limit_amount'])}** · Remaining: **{fmt(float(sb['limit_amount']) - spent)}**")
            st.progress(min(spent / float(sb["limit_amount"]), 1.0) if sb["limit_amount"] else 0.0)

            c_m, c_e = st.columns([1, 1.5])
            with c_m:
                st.write("**Participants:**")
                for m in members:
                    st.write(f"- {m['name']} (`{m['email']}`) — *{m['role']}/{m['status']}*")
                if sb["my_role"] == "owner":
                    inv_email = st.text_input("Invite user email", key=f"inv_{sb['id']}", placeholder="rana@smartbudget.ai")
                    if st.button("Send Invite", key=f"invb_{sb['id']}") and inv_email.strip():
                        with get_db() as conn:
                            t = conn.execute("SELECT id FROM users WHERE lower(email)=?", (inv_email.strip().lower(),)).fetchone()
                            if not t:
                                st.error("No registered user with that email.")
                            else:
                                conn.execute("INSERT OR REPLACE INTO shared_budget_members (shared_budget_id, user_id, role, status) VALUES (?,?,'member','pending')", (sb["id"], t["id"]))
                                dispatch_alert(conn, t["id"], "shared_invite", f"Invited to {sb['name']}", f"{user['name']} invited you.", "info")
                                st.success("Invitation sent!")
                                st.rerun()
            with c_e:
                st.write("**Shared Expenses:**")
                for e in expenses:
                    st.write(f"- **{e['description']}**: {fmt(e['amount'])} *(paid by {e['paid_by']} on {e['date']})*")
                with st.form(f"se_{sb['id']}"):
                    ed = st.text_input("Expense Description")
                    ea = st.number_input("Amount ($)", min_value=1.0, value=60.0)
                    if st.form_submit_button("Record & Split Equally") and ed.strip():
                        with get_db() as conn:
                            acc_m = [r["user_id"] for r in conn.execute("SELECT user_id FROM shared_budget_members WHERE shared_budget_id=? AND status='accepted'", (sb["id"],)).fetchall()]
                            eid = conn.execute("INSERT INTO shared_expenses (shared_budget_id, paid_by_user_id, description, amount, date, split_type) VALUES (?,?,?,?,?,'equal')", (sb["id"], user["id"], ed.strip(), ea, datetime.now().strftime("%Y-%m-%d"))).lastrowid
                            share = round(ea / max(len(acc_m), 1), 2)
                            for uid in acc_m:
                                conn.execute("INSERT INTO shared_expense_splits (shared_expense_id, user_id, share_amount, is_settled) VALUES (?,?,?,?)", (eid, uid, share, 1 if uid == user["id"] else 0))
                        st.rerun()


def _page_settings(user: dict):
    st.title("Profile, Backup & Settings")
    with st.form("prof_form"):
        name = st.text_input("Full Name", value=user["name"])
        cur = st.selectbox("Preferred Currency", ["USD", "EGP", "EUR", "GBP", "SAR"], index=["USD", "EGP", "EUR", "GBP", "SAR"].index(user["preferred_currency"]))
        if st.form_submit_button("Save Profile", type="primary"):
            with get_db() as conn:
                conn.execute("UPDATE users SET name=?, preferred_currency=? WHERE id=?", (name.strip(), cur, user["id"]))
            user["name"] = name.strip()
            user["preferred_currency"] = cur
            st.session_state["user"] = user
            st.success("Profile updated!")
            st.rerun()

    st.subheader("Data Backup (JSON)")
    with get_db() as conn:
        backup = {
            "accounts": [dict(r) for r in conn.execute("SELECT * FROM financial_accounts WHERE user_id=?", (user["id"],)).fetchall()],
            "transactions": [dict(r) for r in conn.execute("SELECT * FROM transactions WHERE user_id=?", (user["id"],)).fetchall()],
            "budgets": [dict(r) for r in conn.execute("SELECT * FROM budgets WHERE user_id=?", (user["id"],)).fetchall()],
            "savings_goals": [dict(r) for r in conn.execute("SELECT * FROM savings_goals WHERE user_id=?", (user["id"],)).fetchall()],
        }
    st.download_button(
        "⬇️ Download Full JSON Backup",
        json.dumps(backup, indent=2).encode("utf-8"),
        file_name="smart_budget_backup.json",
        mime="application/json",
    )
