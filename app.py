
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from pathlib import Path
from datetime import date, time, datetime

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# PREMIUM UI THEME
# ==========================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    :root { --ink:#172033; --muted:#667085; --primary:#635BFF; --line:#E8ECF4; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #F5F7FC; color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(245,247,252,.88); }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { padding-top: 2rem; padding-bottom: 2.5rem; max-width: 1500px; }
    section[data-testid="stSidebar"] { background: #111827; border-right: 1px solid #202B3D; }
    section[data-testid="stSidebar"] * { color: #E5EAF4; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
      background: transparent; border-radius: 10px; padding: 9px 12px; margin: 3px 0;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#253149; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] + div { color:#fff; }
    section[data-testid="stSidebar"] hr { border-color:#344054; }
    section[data-testid="stSidebar"] [data-testid="stAlert"] { background:#1E293B; border:1px solid #34445D; }
    h1, h2, h3 { color:#172033 !important; letter-spacing:-.035em; }
    h1 { font-weight:800 !important; }
    h2 { font-weight:750 !important; }
    h3 { font-weight:700 !important; }
    p, label, [data-testid="stCaptionContainer"] { color:#667085; }
    [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:18px 20px; box-shadow:0 5px 18px rgba(25,42,70,.045); }
    [data-testid="stMetricLabel"] { color:#667085; font-size:.86rem; font-weight:600; }
    [data-testid="stMetricValue"] { color:#172033; font-weight:800; }
    [data-testid="stMetricDelta"] { font-size:.78rem; }
    div[data-testid="stForm"] { background:#fff; border:1px solid var(--line); border-radius:18px; padding:24px; box-shadow:0 8px 28px rgba(25,42,70,.045); }
    [data-testid="stVerticalBlockBorderWrapper"] { border-radius:16px; }
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div,
    [data-testid="stNumberInput"] input, [data-testid="stDateInput"] input,
    [data-testid="stTimeInput"] input { border-radius:10px !important; }
    .stButton button, [data-testid="stFormSubmitButton"] button {
      background:linear-gradient(135deg,#635BFF,#4F46E5); color:white; border:0;
      border-radius:11px; padding:.65rem 1.2rem; font-weight:700;
      box-shadow:0 7px 16px rgba(99,91,255,.20); transition:all .2s ease;
    }
    .stButton button:hover, [data-testid="stFormSubmitButton"] button:hover {
      background:linear-gradient(135deg,#5148F5,#4338CA); color:white; transform:translateY(-1px);
    }
    [data-testid="stAlert"] { border-radius:12px; }
    [data-testid="stPlotlyChart"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:10px; }
    [data-testid="stDataFrame"] { background:#fff; border:1px solid var(--line); border-radius:14px; overflow:hidden; }
    .hero { background:linear-gradient(115deg,#171F38 0%,#252D55 55%,#5148B8 100%); border-radius:22px; padding:28px 32px; color:white; margin-bottom:26px; box-shadow:0 12px 30px rgba(31,41,80,.16); }
    .hero-kicker { color:#BFC7FF; text-transform:uppercase; letter-spacing:.13em; font-size:.72rem; font-weight:800; margin-bottom:8px; }
    .hero-title { color:white !important; font-size:2rem; line-height:1.15; font-weight:800; margin:0 0 9px 0; }
    .hero-copy { color:#D7DDF4; font-size:.96rem; margin:0; max-width:780px; }
    .section-kicker { color:#635BFF; font-size:.72rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; margin-bottom:4px; }
    .result-panel { background:linear-gradient(135deg,#fff,#F6F7FF); border:1px solid #E4E6FF; border-radius:18px; padding:20px 22px; }
    .risk-pill { display:inline-block; border-radius:999px; padding:6px 12px; font-weight:800; font-size:.82rem; background:#EEF2FF; color:#4F46E5; }
    .small-note { color:#98A2B3; font-size:.78rem; }
    @media (max-width: 800px) { .block-container{padding:1rem;} .hero{padding:22px;} .hero-title{font-size:1.55rem;} }
    </style>
    """,
    unsafe_allow_html=True
)

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_FILE = PROJECT_ROOT / "models" / "best_model.joblib"

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_churn_feature_engineered.csv"
)

CLEANED_DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_churn_negative_treated.csv"
)

REFERENCE_DATE = pd.Timestamp("2017-12-31")

# ==========================================
# 2. LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "best_model.joblib not found. Run training first."
        )
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Feature engineered dataset not found."
        )

    return pd.read_csv(DATA_FILE)


@st.cache_data
def load_cleaned_data():
    if not CLEANED_DATA_FILE.exists():
        return None

    return pd.read_csv(CLEANED_DATA_FILE)


try:
    model = load_model()
    df = load_data()
    cleaned_df = load_cleaned_data()

except Exception as error:
    st.error(f"Application loading error: {error}")
    st.stop()


FEATURE_COLUMNS = list(model.feature_names_in_)

# ==========================================
# 3. PAGE HEADER
# ==========================================

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Customer intelligence · AI powered</div>
      <div class="hero-title">Customer Churn Intelligence</div>
      <p class="hero-copy">Predict customer churn, understand retention patterns, and turn model insights into proactive customer experiences.</p>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.markdown("<div style='font-size:1.35rem;font-weight:800;letter-spacing:-.04em;margin:8px 0 2px'>✦ ChurnIQ</div><div style='font-size:.72rem;color:#98A6BD;letter-spacing:.12em;text-transform:uppercase;margin-bottom:22px'>Customer intelligence</div>", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Select a section",
    [
        "Dashboard Overview",
        "Predict Customer Churn",
        "Customer Analytics"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    "<div style='background:#1D293B;border:1px solid #34445D;border-radius:12px;padding:14px 15px;margin-top:18px'>"
    "<div style='font-size:.68rem;color:#98A6BD;text-transform:uppercase;letter-spacing:.1em;font-weight:700'>Model status</div>"
    "<div style='font-size:.92rem;color:#F8FAFC;font-weight:700;margin-top:7px'>● XGBoost active</div>"
    "<div style='font-size:.76rem;color:#AAB6C8;margin-top:4px'>Scikit-learn prediction pipeline</div></div>",
    unsafe_allow_html=True
)

# ==========================================
# 5. HELPER FUNCTIONS
# ==========================================

def get_category_options(column):

    if cleaned_df is None or column not in cleaned_df.columns:
        return ["Not provided"]

    values = cleaned_df[column].dropna().astype(str).unique()

    return ["Not provided"] + sorted(values.tolist())


def category_input(label, column):

    options = get_category_options(column)

    selected = st.selectbox(label, options)

    if selected == "Not provided":
        return np.nan

    return selected


def create_model_features(raw):

    joining_date = pd.Timestamp(raw["joining_date"])

    # Customer tenure using original training reference date
    tenure = (REFERENCE_DATE - joining_date).days

    # Parse last visit time
    visit = pd.to_datetime(
        str(raw["last_visit_time"]),
        format="%H:%M:%S",
        errors="coerce"
    )

    if pd.isna(visit):
        visit_hour = np.nan
        visit_minute = np.nan
        visit_period = "Unknown"

    else:
        visit_hour = visit.hour
        visit_minute = visit.minute

        if 5 <= visit_hour <= 11:
            visit_period = "Morning"

        elif 12 <= visit_hour <= 16:
            visit_period = "Afternoon"

        elif 17 <= visit_hour <= 20:
            visit_period = "Evening"

        else:
            visit_period = "Night"

    avg_time = raw["avg_time_spent"]
    wallet = raw["points_in_wallet"]
    frequency = raw["avg_frequency_login_days"]

    features = {

        "age": raw["age"],
        "gender": raw["gender"],
        "region_category": raw["region_category"],
        "membership_category": raw["membership_category"],
        "joined_through_referral": raw["joined_through_referral"],
        "preferred_offer_types": raw["preferred_offer_types"],
        "medium_of_operation": raw["medium_of_operation"],
        "internet_option": raw["internet_option"],

        "days_since_last_login": raw["days_since_last_login"],
        "avg_time_spent": avg_time,
        "avg_transaction_value": raw["avg_transaction_value"],
        "avg_frequency_login_days": frequency,
        "points_in_wallet": wallet,

        "used_special_discount": raw["used_special_discount"],
        "offer_application_preference": raw["offer_application_preference"],
        "past_complaint": raw["past_complaint"],

        # Original engineered feature
        "has_referral_id": raw["has_referral_id"],

        # Negative-value flags
        "negative_time_flag": int(
            pd.notna(avg_time) and avg_time < 0
        ),

        "negative_wallet_flag": int(
            pd.notna(wallet) and wallet < 0
        ),

        "negative_avg_time_spent_flag": int(
            pd.notna(avg_time) and avg_time < 0
        ),

        "negative_points_in_wallet_flag": int(
            pd.notna(wallet) and wallet < 0
        ),

        "negative_avg_frequency_login_days_flag": int(
            pd.notna(frequency) and frequency < 0
        ),

        # Joining date features
        "joining_year": joining_date.year,
        "joining_month": joining_date.month,
        "joining_day": joining_date.day,
        "joining_day_of_week": joining_date.dayofweek,
        "customer_tenure_days": tenure,

        # Last visit features
        "last_visit_hour": visit_hour,
        "last_visit_minute": visit_minute,
        "last_visit_period": visit_period
    }

    return features


def predict_churn(features):

    input_df = pd.DataFrame(
        [features]
    ).reindex(columns=FEATURE_COLUMNS)

    prediction = int(model.predict(input_df)[0])

    probabilities = model.predict_proba(input_df)[0]

    churn_index = list(model.classes_).index(1)

    probability = float(probabilities[churn_index]) * 100

    return prediction, probability


def get_risk_level(probability):

    # Initial operational risk bands.
    # These thresholds can be calibrated later.

    if probability < 30:
        return "Low Risk", "🟢"

    elif probability < 60:
        return "Medium Risk", "🟡"

    return "High Risk", "🔴"


def get_recommendations(raw, probability):

    recommendations = []

    if probability >= 60:
        recommendations.append(
            "Prioritize this customer for a retention campaign."
        )

    if raw["days_since_last_login"] is not None:
        if raw["days_since_last_login"] > 14:
            recommendations.append(
                "Send a personalized re-engagement notification."
            )

    if raw["points_in_wallet"] is not None:
        if raw["points_in_wallet"] < 100:
            recommendations.append(
                "Consider offering bonus loyalty points."
            )

    if raw["past_complaint"] == "Yes":
        recommendations.append(
            "Contact the customer to resolve previous complaints."
        )

    if raw["used_special_discount"] == "No":
        recommendations.append(
            "Consider testing a personalized promotional offer."
        )

    if not recommendations:
        recommendations.append(
            "Maintain engagement through personalized offers "
            "and regular communication."
        )

    return recommendations


# ==========================================
# 6. DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.markdown("<div class='section-kicker'>At a glance</div>", unsafe_allow_html=True)
    st.header("Dashboard Overview")
    st.caption("A high-level view of customer retention and churn patterns in your dataset.")

    total_customers = len(df)

    churned_customers = int(
        (df["churn_risk_score"] == 1).sum()
    )

    retained_customers = int(
        (df["churn_risk_score"] == 0).sum()
    )

    churn_rate = (
        churned_customers / total_customers * 100
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Retained Customers",
        f"{retained_customers:,}"
    )

    col4.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Customer Churn Distribution")

        churn_counts = pd.DataFrame({
            "Customer Status": ["Churned", "Retained"],
            "Customers": [
                churned_customers,
                retained_customers
            ]
        })

        fig = px.pie(
            churn_counts,
            names="Customer Status",
            values="Customers",
            hole=0.62,
            color="Customer Status",
            color_discrete_map={"Churned": "#635BFF", "Retained": "#16B8A6"}
        )
        fig.update_traces(textposition="inside", textinfo="percent", marker=dict(line=dict(color="#FFFFFF", width=3)))
        fig.update_layout(margin=dict(l=10, r=10, t=15, b=10), legend_title_text="", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col2:

        st.subheader("Churn by Membership Category")

        membership_data = (
            df.groupby("membership_category")["churn_risk_score"]
            .mean()
            .reset_index()
        )

        membership_data["Churn Percentage"] = (
            membership_data["churn_risk_score"] * 100
        )

        fig = px.bar(
            membership_data,
            x="membership_category",
            y="Churn Percentage",
            labels={
                "membership_category": "Membership",
                "Churn Percentage": "Churn Percentage"
            }
        )

        fig.update_layout(margin=dict(l=15, r=15, t=25, b=15), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#475467"), xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#EEF0F5"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.divider()

    st.subheader("Dataset Information")

    st.write(f"Dataset records: {len(df):,}")
    st.write(f"Model input features: {len(FEATURE_COLUMNS)}")
    st.write("Selected model: XGBoost")

# ==========================================
# 7. CUSTOMER CHURN PREDICTION
# ==========================================

elif page == "Predict Customer Churn":

    st.markdown("<div class='section-kicker'>Prediction workspace</div>", unsafe_allow_html=True)
    st.header("Customer Churn Prediction")

    st.write(
        "Enter customer details below to estimate "
        "their probability of churn."
    )

    with st.form("customer_prediction_form"):

        st.subheader("Basic Customer Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            age = st.number_input(
                "Customer Age",
                min_value=0,
                max_value=120,
                value=30
            )

            gender = category_input(
                "Gender",
                "gender"
            )

        with col2:

            region = category_input(
                "Region Category",
                "region_category"
            )

            membership = category_input(
                "Membership Category",
                "membership_category"
            )

        with col3:

            referral = st.checkbox(
                "Customer has referral ID",
                value=False
            )

            joined_referral = category_input(
                "Joined Through Referral",
                "joined_through_referral"
            )

        st.divider()

        st.subheader("Customer Engagement")

        col1, col2, col3 = st.columns(3)

        with col1:

            days_login = st.number_input(
                "Days Since Last Login",
                min_value=0,
                max_value=3650,
                value=5
            )

            avg_time = st.number_input(
                "Average Time Spent",
                value=200.0
            )

        with col2:

            avg_transaction = st.number_input(
                "Average Transaction Value",
                min_value=0.0,
                value=500.0
            )

            avg_frequency = st.number_input(
                "Average Frequency Login Days",
                value=5.0
            )

        with col3:

            wallet = st.number_input(
                "Points in Wallet",
                value=500.0
            )

            internet = category_input(
                "Internet Option",
                "internet_option"
            )

        st.divider()

        st.subheader("Customer Preferences")

        col1, col2 = st.columns(2)

        with col1:

            preferred_offer = category_input(
                "Preferred Offer Types",
                "preferred_offer_types"
            )

            operation = category_input(
                "Medium of Operation",
                "medium_of_operation"
            )

            special_discount = category_input(
                "Used Special Discount",
                "used_special_discount"
            )

        with col2:

            offer_preference = category_input(
                "Offer Application Preference",
                "offer_application_preference"
            )

            complaint = category_input(
                "Past Complaint",
                "past_complaint"
            )

        st.divider()

        st.subheader("Customer Dates")

        col1, col2 = st.columns(2)

        with col1:

            joining_date = st.date_input(
                "Customer Joining Date",
                value=date(2017, 1, 1),
                min_value=date(2000, 1, 1),
                max_value=REFERENCE_DATE.date()
            )

        with col2:

            last_visit_time = st.time_input(
                "Last Visit Time",
                value=time(12, 0)
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            type="primary",
            use_container_width=True
        )

    if submitted:

        raw_customer = {

            "age": age,
            "gender": gender,
            "region_category": region,
            "membership_category": membership,
            "joined_through_referral": joined_referral,

            "preferred_offer_types": preferred_offer,
            "medium_of_operation": operation,
            "internet_option": internet,

            "days_since_last_login": days_login,
            "avg_time_spent": avg_time,
            "avg_transaction_value": avg_transaction,
            "avg_frequency_login_days": avg_frequency,
            "points_in_wallet": wallet,

            "used_special_discount": special_discount,
            "offer_application_preference": offer_preference,
            "past_complaint": complaint,

            "has_referral_id": int(referral),

            "joining_date": joining_date,
            "last_visit_time": last_visit_time.strftime("%H:%M:%S")
        }

        try:

            features = create_model_features(raw_customer)

            prediction, probability = predict_churn(features)

            risk, emoji = get_risk_level(probability)

            st.divider()

            st.header("Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Prediction",
                "Churn" if prediction == 1 else "No Churn"
            )

            col2.metric(
                "Churn Probability",
                f"{probability:.2f}%"
            )

            col3.metric(
                "Customer Risk",
                f"{emoji} {risk}"
            )

            st.markdown("<div class='section-kicker'>Model output</div>", unsafe_allow_html=True)
            st.subheader("Churn probability")

            gauge = {
                "data": [{
                    "type": "indicator", "mode": "gauge+number",
                    "value": probability, "number": {"suffix": "%", "font": {"size": 34, "color": "#172033"}},
                    "title": {"text": "Estimated likelihood of churn", "font": {"size": 14, "color": "#667085"}},
                    "gauge": {
                        "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": "#98A2B3"},
                        "bar": {"color": "#635BFF", "thickness": .28},
                        "bgcolor": "#F1F3F9", "borderwidth": 0,
                        "steps": [
                            {"range": [0, 30], "color": "#DDF5E8"},
                            {"range": [30, 60], "color": "#FFF1CC"},
                            {"range": [60, 100], "color": "#FCE1E1"}
                        ]
                    }
                }],
                "layout": {"height": 260, "margin": {"l": 25, "r": 25, "t": 55, "b": 15}, "paper_bgcolor": "rgba(0,0,0,0)"}
            }
            st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
            st.markdown(
                f"<div class='result-panel'><span class='risk-pill'>{emoji} {risk}</span> "
                f"<span style='color:#667085;font-size:.9rem;margin-left:8px'>Prediction: <b style='color:#172033'>{'Likely to churn' if prediction == 1 else 'Likely to stay'}</b></span></div>",
                unsafe_allow_html=True
            )

            st.divider()

            st.subheader("Recommended retention actions")

            recommendations = get_recommendations(
                raw_customer,
                probability
            )

            for recommendation in recommendations:
                st.info("💡 " + recommendation)

            st.caption(
                "Predictions are estimates from the trained model, "
                "not guarantees of future customer behavior."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")

# ==========================================
# 8. CUSTOMER ANALYTICS
# ==========================================

elif page == "Customer Analytics":

    st.markdown("<div class='section-kicker'>Explore your customers</div>", unsafe_allow_html=True)
    st.header("Customer Analytics")
    st.caption("Explore how churn patterns vary across customer groups and demographics.")

    st.subheader("Churn by Region")

    region_data = (
        df.groupby("region_category")["churn_risk_score"]
        .mean()
        .reset_index()
    )

    region_data["Churn Percentage"] = (
        region_data["churn_risk_score"] * 100
    )

    fig = px.bar(
        region_data,
        x="region_category",
        y="Churn Percentage",
        labels={
            "region_category": "Region",
            "Churn Percentage": "Churn Percentage"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Churn by Age")

    age_data = (
        df.groupby("age")["churn_risk_score"]
        .mean()
        .reset_index()
    )

    age_data["Churn Percentage"] = (
        age_data["churn_risk_score"] * 100
    )

    fig = px.line(
        age_data,
        x="age",
        y="Churn Percentage",
        labels={
            "age": "Customer Age",
            "Churn Percentage": "Churn Percentage"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Churn by Membership")

    membership_data = (
        df.groupby("membership_category")
        .agg(
            Total_Customers=("churn_risk_score", "count"),
            Churn_Rate=("churn_risk_score", "mean")
        )
        .reset_index()
    )

    membership_data["Churn_Rate"] *= 100

    st.dataframe(
        membership_data,
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.markdown(
    "<div style='text-align:center;padding:14px 0 4px;color:#98A2B3;font-size:.76rem'>CHURNIQ · Customer Churn Intelligence &nbsp;|&nbsp; Machine Learning · Streamlit · Google Cloud</div>",
    unsafe_allow_html=True
)
