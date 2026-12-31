from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# App configuration and model loading
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "model.joblib")


try:
    model = load_model()
except Exception as exc:
    st.error("The churn model could not be loaded. Check that model.joblib is present and compatible with the installed scikit-learn version.")
    st.exception(exc)
    st.stop()


# ---------------------------------------------------------------------
# Theme and visual system
# ---------------------------------------------------------------------
if "churn_theme" not in st.session_state:
    st.session_state.churn_theme = "Dark"

theme = st.session_state.churn_theme
dark = theme == "Dark"

if dark:
    bg = "#080D18"
    surface = "#101827"
    surface2 = "#151F31"
    ink = "#F3F6FC"
    muted = "#9AA8BC"
    border = "rgba(148, 163, 184, .16)"
    input_bg = "#111C2C"
else:
    bg = "#F4F7FB"
    surface = "#FFFFFF"
    surface2 = "#F0F4F9"
    ink = "#172235"
    muted = "#65748A"
    border = "rgba(30, 50, 80, .13)"
    input_bg = "#FFFFFF"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {{
        --app-bg: {bg};
        --surface: {surface};
        --surface-2: {surface2};
        --ink: {ink};
        --muted: {muted};
        --line: {border};
        --input-bg: {input_bg};
        --accent: #35D0B0;
        --accent-2: #6B8CFF;
    }}

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
    }}
    .stApp {{
        background:
            radial-gradient(ellipse at 80% 0%, rgba(53,208,176,.10), transparent 30%),
            radial-gradient(ellipse at 0% 45%, rgba(107,140,255,.07), transparent 28%),
            var(--app-bg);
        color: var(--ink);
    }}
    [data-testid="stHeader"] {{
        background: transparent;
    }}
    .block-container {{
        max-width: 1380px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }}
    [data-testid="stSidebar"] {{
        background: var(--surface);
        border-right: 1px solid var(--line);
    }}
    [data-testid="stSidebar"] * {{
        color: var(--ink);
    }}
    h1, h2, h3 {{
        font-family: 'Manrope', sans-serif !important;
        color: var(--ink);
        letter-spacing: -.035em;
    }}
    p, label, [data-testid="stCaptionContainer"] {{
        color: var(--muted);
    }}
    .brand {{
        display:flex; align-items:center; gap:11px;
        padding: 8px 4px 22px;
    }}
    .brand-mark {{
        width:42px; height:42px; display:flex; align-items:center;
        justify-content:center; border-radius:13px;
        color:#06151A; font-size:21px; font-weight:900;
        background:linear-gradient(135deg,#35D0B0,#8CE8D5);
        box-shadow:0 8px 24px rgba(53,208,176,.18);
    }}
    .brand-name {{font-family:Manrope,sans-serif;font-size:19px;font-weight:800;color:var(--ink);line-height:1.1}}
    .brand-sub {{font-size:10px;letter-spacing:1.7px;color:var(--muted);font-weight:700;margin-top:4px}}
    .eyebrow {{
        color:#35D0B0; font-size:11px; letter-spacing:2px;
        font-weight:800; text-transform:uppercase;
    }}
    .hero {{
        position:relative; overflow:hidden; padding:34px 36px;
        border:1px solid rgba(53,208,176,.22); border-radius:24px;
        background:linear-gradient(115deg,rgba(53,208,176,.14),rgba(107,140,255,.08) 58%,var(--surface));
        margin: 4px 0 25px;
    }}
    .hero:after {{
        content:' '; position:absolute; width:230px;height:230px;
        right:-65px;top:-110px;border-radius:50%;
        border:1px solid rgba(53,208,176,.18);
        box-shadow:0 0 0 28px rgba(53,208,176,.025),0 0 0 58px rgba(107,140,255,.025);
    }}
    .hero h1 {{font-size:clamp(28px,4vw,43px);line-height:1.12;margin:9px 0 10px;max-width:760px}}
    .hero p {{font-size:14px;max-width:720px;margin:0;line-height:1.7}}
    .section-kicker {{font-size:11px;letter-spacing:1.6px;text-transform:uppercase;color:#35D0B0;font-weight:800}}
    .metric-card {{
        background:var(--surface); border:1px solid var(--line);
        border-radius:17px; padding:19px 20px; min-height:122px;
    }}
    .metric-label {{font-size:12px;color:var(--muted);font-weight:600}}
    .metric-value {{font-family:Manrope,sans-serif;font-size:28px;font-weight:800;color:var(--ink);margin:7px 0 2px}}
    .metric-note {{font-size:11px;color:var(--muted)}}
    .panel {{
        background:var(--surface); border:1px solid var(--line);
        border-radius:18px; padding:22px 23px; margin:10px 0;
    }}
    .panel-title {{font-family:Manrope,sans-serif;font-size:17px;font-weight:800;color:var(--ink);margin-bottom:5px}}
    .panel-copy {{font-size:13px;color:var(--muted);line-height:1.65}}
    .pill {{
        display:inline-block; padding:5px 10px; border-radius:99px;
        background:rgba(53,208,176,.12); color:#35D0B0;
        font-size:10px; letter-spacing:1px; font-weight:800;
    }}
    .result {{
        padding:24px; border-radius:18px; border:1px solid var(--line);
        background:var(--surface); margin-top:18px;
    }}
    .result-risk {{border-color:rgba(248,113,113,.45);background:linear-gradient(120deg,rgba(248,113,113,.10),var(--surface))}}
    .result-safe {{border-color:rgba(53,208,176,.4);background:linear-gradient(120deg,rgba(53,208,176,.10),var(--surface))}}
    div.stButton > button, div[data-testid="stFormSubmitButton"] button {{
        border-radius:11px; min-height:45px; font-weight:800;
        border:1px solid rgba(53,208,176,.35);
    }}
    div[data-testid="stFormSubmitButton"] button[kind="primary"] {{
        background:linear-gradient(110deg,#35D0B0,#61DCC4);
        color:#06201B;
    }}
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    div[data-testid="stNumberInput"] input {{
        background:var(--input-bg); border-color:var(--line); border-radius:10px;
    }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        border-color:var(--line); border-radius:16px;
    }}
    hr {{border-color:var(--line);}}
    .footer {{text-align:center;color:var(--muted);font-size:11px;padding:22px 0 4px}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------
if "nav_override" in st.session_state:
    st.session_state["page_nav"] = st.session_state.pop("nav_override")

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">✦</div>
          <div><div class="brand-name">ChurnIQ</div><div class="brand-sub">CUSTOMER INTELLIGENCE</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-kicker">WORKSPACE</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Overview", "Predict Customer", "Model Insights", "About"],
        label_visibility="collapsed",
        key="page_nav",
        format_func=lambda x: {
            "Overview": "⌂   Overview",
            "Predict Customer": "◈   Predict customer",
            "Model Insights": "▥   Model insights",
            "About": "ⓘ   About",
        }[x],
    )
    st.divider()
    st.markdown('<div class="section-kicker">APPEARANCE</div>', unsafe_allow_html=True)
    st.session_state.churn_theme = st.selectbox(
        "Theme", ["Dark", "Light"], index=0 if theme == "Dark" else 1,
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("TELCO CUSTOMER CHURN")
    st.caption("Machine learning · Logistic Regression")
    st.markdown(
        '<div class="footer">CHURNIQ · CUSTOMER ANALYTICS</div>',
        unsafe_allow_html=True,
    )

# Theme selection takes effect on the next rerun. Streamlit reruns on selectbox changes.


def hero(kicker, title, description):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{description}</p></div>',
        unsafe_allow_html=True,
    )


def metric(label, value, note):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def panel(title, copy, badge=None):
    tag = f'<span class="pill">{badge}</span>' if badge else ""
    st.markdown(
        f'<div class="panel">{tag}<div class="panel-title">{title}</div><div class="panel-copy">{copy}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------
if page == "Overview":
    hero(
        "CUSTOMER ANALYTICS  /  CHURN RISK",
        "See churn before it becomes a lost customer.",
        "A focused customer intelligence workspace to assess telecom churn risk using a trained Logistic Regression model.",
    )

    a, b, c, d = st.columns(4)
    with a:
        metric("MODEL ACCURACY", "81.6%", "Documented evaluation result")
    with b:
        metric("INPUT FEATURES", "19", "Customer, service & billing")
    with c:
        metric("ML APPROACH", "Binary", "Classification task")
    with d:
        metric("PREDICTION", "Live", "On-demand customer scoring")

    st.markdown("")
    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        st.markdown('<div class="section-kicker">WORKFLOW</div>', unsafe_allow_html=True)
        st.markdown("## From customer profile to churn signal")
        panel("01 · Build a customer profile", "Enter customer demographics, subscription services, contract details and billing information.")
        panel("02 · Run the prediction", "The saved Logistic Regression model evaluates the 19 encoded input features.")
        panel("03 · Review the result", "See whether the model classifies the customer as likely to churn. A probability is shown when the model supports it.")
    with right:
        st.markdown('<div class="section-kicker">MODEL SNAPSHOT</div>', unsafe_allow_html=True)
        panel("Logistic Regression", "A supervised classification model trained for telecom customer churn prediction.", "CURRENT MODEL")
        panel("Telco Customer Churn", "The application uses customer profile, service, contract and payment attributes from the Telco Customer Churn dataset.")
        panel("Decision support", "Use the prediction as a signal for further review and customer-retention planning, not as a guarantee of future behaviour.")

    st.markdown("")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("### Explore the workspace")
        st.write("Start with a single-customer assessment or review the model information.")
        if st.button("Open customer predictor →", type="primary", use_container_width=True):
            st.session_state["nav_override"] = "Predict Customer"
            st.rerun()
    with col2:
        st.markdown("### Built for clarity")
        st.write("A streamlined interface keeps customer attributes grouped into logical sections and makes the model output easy to interpret.")


# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------
elif page == "Predict Customer":
    hero(
        "PREDICTION WORKSPACE  /  CUSTOMER PROFILE",
        "Assess an individual customer.",
        "Complete the profile below. The trained model will classify the customer using the same feature encoding used by the original application.",
    )

    with st.form("customer_churn_form"):
        st.markdown("### 01 · Customer information")
        st.caption("Basic demographic and household details.")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
        with c2:
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
        with c3:
            partner = st.selectbox("Partner", ["No", "Yes"])
        with c4:
            dependents = st.selectbox("Dependents", ["No", "Yes"])

        st.divider()
        st.markdown("### 02 · Subscription & services")
        st.caption("Current telecom services and add-ons.")
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12, step=1)
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        with c2:
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        with c3:
            device_protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])

        st.divider()
        st.markdown("### 03 · Contract & billing")
        st.caption("Contract commitment and payment profile.")
        c1, c2, c3 = st.columns(3)
        with c1:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        with c2:
            paperless = st.selectbox("Paperless billing", ["No", "Yes"])
        with c3:
            payment = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
        c1, c2 = st.columns(2)
        with c1:
            monthly = st.number_input("Monthly charges", min_value=0.0, value=70.0, step=1.0, format="%.2f")
        with c2:
            total = st.number_input("Total charges", min_value=0.0, value=1000.0, step=10.0, format="%.2f")

        submitted = st.form_submit_button("Run churn assessment  →", type="primary", use_container_width=True)

    if submitted:
        # Preserve the original application's categorical encoding exactly.
        values = [
            1 if gender == "Male" else 0,
            1 if senior == "Yes" else 0,
            1 if partner == "Yes" else 0,
            1 if dependents == "Yes" else 0,
            tenure,
            1 if phone == "Yes" else 0,
            {"No": 0, "No phone service": 1, "Yes": 2}[multiple_lines],
            {"DSL": 0, "Fiber optic": 1, "No": 2}[internet],
            {"No": 0, "No internet service": 1, "Yes": 2}[online_security],
            {"No": 0, "No internet service": 1, "Yes": 2}[online_backup],
            {"No": 0, "No internet service": 1, "Yes": 2}[device_protection],
            {"No": 0, "No internet service": 1, "Yes": 2}[tech_support],
            {"No": 0, "No internet service": 1, "Yes": 2}[streaming_tv],
            {"No": 0, "No internet service": 1, "Yes": 2}[streaming_movies],
            {"Month-to-month": 0, "One year": 1, "Two year": 2}[contract],
            1 if paperless == "Yes" else 0,
            {
                "Bank transfer (automatic)": 0,
                "Credit card (automatic)": 1,
                "Electronic check": 2,
                "Mailed check": 3,
            }[payment],
            monthly,
            total,
        ]
        columns = [
            "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
            "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
            "MonthlyCharges", "TotalCharges",
        ]
        input_data = pd.DataFrame([values], columns=columns)

        try:
            prediction = model.predict(input_data)[0]
            churn = str(prediction) in ("1", "Yes", "True")
            probability = None
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_data)[0]
                classes = list(model.classes_)
                if 1 in classes:
                    probability = float(probabilities[classes.index(1)]) * 100

            st.markdown("---")
            st.markdown('<div class="section-kicker">ASSESSMENT RESULT</div>', unsafe_allow_html=True)
            if churn:
                st.markdown(
                    '<div class="result result-risk"><span class="pill" style="background:rgba(248,113,113,.14);color:#F87171">ELEVATED CHURN SIGNAL</span><h2 style="margin:12px 0 5px">Customer is likely to churn</h2><p>The model classified this customer in the churn class. Consider reviewing their service experience and retention needs.</p></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="result result-safe"><span class="pill">LOWER CHURN SIGNAL</span><h2 style="margin:12px 0 5px">Customer is not likely to churn</h2><p>The model classified this customer in the non-churn class. Continue monitoring the customer relationship.</p></div>',
                    unsafe_allow_html=True,
                )
            if probability is not None:
                st.markdown("#### Estimated churn probability")
                st.progress(max(0.0, min(1.0, probability / 100)))
                st.markdown(f"**{probability:.1f}%** estimated probability of churn")
            else:
                st.caption("The saved model does not expose probability estimates; only the predicted class is available.")
            with st.expander("Review encoded model input"):
                st.dataframe(input_data, use_container_width=True, hide_index=True)
            st.caption("Model predictions are estimates and should be considered alongside customer context.")
        except Exception as exc:
            st.error("The model could not complete this assessment.")
            st.exception(exc)


# ---------------------------------------------------------------------
# Model insights
# ---------------------------------------------------------------------
elif page == "Model Insights":
    hero(
        "MODEL INFORMATION  /  PERFORMANCE",
        "Understand the model behind the score.",
        "A transparent overview of the model type, evaluation result and information supplied to the classifier.",
    )
    a, b, c = st.columns(3)
    with a:
        metric("MODEL", "Logistic Regression", "Supervised classification")
    with b:
        metric("REPORTED ACCURACY", "81.6%", "As documented in the project README")
    with c:
        metric("FEATURES", "19", "Encoded input variables")

    st.markdown("## How the model works")
    x, y = st.columns(2, gap="large")
    with x:
        panel("Input layer", "The application collects customer demographics, service subscriptions, contract type, payment method and billing amounts.")
        panel("Feature preparation", "Categorical fields are mapped to integer values using the original application's fixed category mappings before inference.")
    with y:
        panel("Classifier", "The saved Logistic Regression estimator produces a binary churn prediction.")
        panel("Output", "The app displays the predicted class and, when predict_proba is available, the model's estimated churn probability.")

    st.markdown("## Input feature groups")
    feature_groups = {
        "Customer profile": ["Gender", "Senior citizen", "Partner", "Dependents", "Tenure"],
        "Services": ["Phone service", "Multiple lines", "Internet service", "Online security", "Online backup", "Device protection", "Tech support", "Streaming TV", "Streaming movies"],
        "Contract & billing": ["Contract", "Paperless billing", "Payment method", "Monthly charges", "Total charges"],
    }
    cols = st.columns(3)
    for col, (group, items) in zip(cols, feature_groups.items()):
        with col:
            st.markdown(f"**{group}**")
            for item in items:
                st.markdown(f"- {item}")

    st.info("The 81.6% accuracy is the value documented in the repository README. This page does not calculate new evaluation metrics or imply that the model has been retrained.")


# ---------------------------------------------------------------------
# About
# ---------------------------------------------------------------------
else:
    hero(
        "ABOUT THE PROJECT  /  CUSTOMER RETENTION",
        "A practical machine learning application for churn analysis.",
        "Customer Churn Prediction demonstrates how a trained classification model can be packaged into an interactive decision-support experience.",
    )
    st.markdown("## Project overview")
    st.write(
        "This application uses the Telco Customer Churn dataset and a saved Logistic Regression model to estimate whether an individual telecom customer is likely to leave."
    )
    st.markdown("## Technology stack")
    tech = st.columns(4)
    for col, name, detail in zip(
        tech,
        ["Python", "Streamlit", "Scikit-learn", "Pandas & Joblib"],
        ["Application logic", "Interactive web interface", "Machine learning", "Data preparation & model loading"],
    ):
        with col:
            panel(name, detail)
    st.markdown("## Project resources")
    st.markdown(
        "- [GitHub repository](https://github.com/Rohama789-blip/Customer-Churn-Streamlit-App)\n"
        "- [Live application](https://customer-churn-predictor-r789.streamlit.app)\n"
        "- Dataset: Telco Customer Churn"
    )
    st.caption("The application is intended for educational and decision-support use. It should not be treated as a definitive prediction of an individual customer's future behaviour.")

st.markdown('<div class="footer">CHURNIQ · TELECOM CUSTOMER CHURN INTELLIGENCE</div>', unsafe_allow_html=True)
