
import streamlit as st
import pandas as pd
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CLUSTER_DATA_PATH = OUTPUTS_DIR / "mutual_fund_clusters.csv"


# Page setup
st.set_page_config(
    page_title="Mutual Fund Recommender",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Mutual Fund Recommendation System")
st.write(
    "Discover mutual funds based on your investment "
    "horizon, risk tolerance and fund preferences."
)


# Load data
@st.cache_data
def load_data():

    if not CLUSTER_DATA_PATH.exists():
        raise FileNotFoundError(
            f"File not found: {CLUSTER_DATA_PATH}"
        )

    return pd.read_csv(CLUSTER_DATA_PATH)


try:
    model_data = load_data()
except Exception as error:
    st.error(f"Unable to load data: {error}")
    st.stop()


# Prepare recommendation data
recommender_data = model_data.copy()

if "fund_house" not in recommender_data.columns:
    recommender_data["fund_house"] = "Unknown"


# Investor inputs
st.sidebar.header("Investor Profile")

goal = st.sidebar.selectbox(
    "Investment Goal",
    [
        "Wealth Creation",
        "Retirement Planning",
        "Child Education",
        "House Purchase",
        "Short-term Savings"
    ]
)

horizon = st.sidebar.selectbox(
    "Investment Horizon",
    ["1-3 years", "3-5 years", "5-10 years", "10+ years"]
)

monthly_budget = st.sidebar.selectbox(
    "Monthly SIP Budget (₹)",
    [2000, 5000, 10000, 15000, 20000, 25000, 50000, 100000],
    index=2
)

risk = st.sidebar.selectbox(
    "Risk Tolerance",
    ["Low", "Moderate", "High"],
    index=1
)

loss = st.sidebar.selectbox(
    "Maximum Loss Tolerance",
    ["5%", "10%", "15%", "20%", "30% or more"],
    index=1
)

preference = st.sidebar.selectbox(
    "Fund Preference",
    [
        "No Preference",
        "Equity",
        "Debt",
        "Hybrid",
        "Index Funds",
        "International Funds"
    ]
)

top_n = st.sidebar.selectbox(
    "Number of Recommendations",
    [5, 10],
    index=0
)


# Recommendation engine
def run_recommender(funds, horizon, risk, preference, top_n):

    funds = funds.copy()

    horizon_mapping = {
        "1-3 years": 2,
        "3-5 years": 4,
        "5-10 years": 7.5,
        "10+ years": 12
    }

    horizon_years = horizon_mapping[horizon]

    # Category filtering
    if horizon_years <= 3:
        keywords = [
            "liquid fund", "ultra short", "low duration",
            "money market", "short duration", "overnight",
            "banking and psu"
        ]

    elif horizon_years <= 5:
        keywords = [
            "debt", "hybrid", "balanced advantage",
            "equity savings"
        ]

    else:
        keywords = [
            "equity", "hybrid", "index",
            "large cap", "flexi cap", "debt"
        ]

    funds["category_lower"] = (
        funds["category"].fillna("").str.lower()
    )

    funds = funds[
        funds["category_lower"].apply(
            lambda category: any(
                keyword in category for keyword in keywords
            )
        )
    ].copy()

    # Fund preference
    preference_keywords = {
        "Equity": ["equity"],
        "Debt": ["debt", "income/debt"],
        "Hybrid": ["hybrid"],
        "Index Funds": ["index"],
        "International Funds": ["overseas", "international"]
    }

    if preference != "No Preference":

        selected_keywords = preference_keywords[preference]

        funds = funds[
            funds["category_lower"].apply(
                lambda category: any(
                    keyword in category
                    for keyword in selected_keywords
                )
            )
        ].copy()

    # Risk filtering
    volatility_limits = {
        "Low": 0.10,
        "Moderate": 0.20,
        "High": 0.40
    }

    funds = funds[
        funds["volatility_3y"] <= volatility_limits[risk]
    ].copy()

    if funds.empty:
        return pd.DataFrame()

    # Ranking weights
    if risk == "Low":
        weights = {
            "cagr": 0.15,
            "sharpe": 0.30,
            "return": 0.10,
            "volatility": 0.25,
            "drawdown": 0.20
        }

    elif risk == "Moderate":
        weights = {
            "cagr": 0.20,
            "sharpe": 0.25,
            "return": 0.10,
            "volatility": 0.25,
            "drawdown": 0.20
        }

    else:
        weights = {
            "cagr": 0.30,
            "sharpe": 0.20,
            "return": 0.25,
            "volatility": 0.10,
            "drawdown": 0.15
        }

    if horizon_years <= 3:
        weights["volatility"] += 0.05
        weights["drawdown"] += 0.05
        weights["cagr"] -= 0.05
        weights["return"] -= 0.05

    # Calculate scores
    funds["cagr_score"] = funds["cagr_3y"].rank(pct=True)
    funds["sharpe_score"] = funds["sharpe_ratio_3y"].rank(pct=True)
    funds["return_score"] = funds["return_1y"].rank(pct=True)

    funds["volatility_score"] = (
        1 - funds["volatility_3y"].rank(pct=True)
    )

    funds["drawdown_score"] = (
        funds["max_drawdown"].rank(pct=True)
    )

    funds["recommendation_score"] = (
        weights["cagr"] * funds["cagr_score"]
        + weights["sharpe"] * funds["sharpe_score"]
        + weights["return"] * funds["return_score"]
        + weights["volatility"] * funds["volatility_score"]
        + weights["drawdown"] * funds["drawdown_score"]
    )

    funds = funds.sort_values(
        "recommendation_score",
        ascending=False
    )

    # Diversification
    selected = []
    category_count = {}

    for _, fund in funds.iterrows():

        category = fund["category"]

        if category_count.get(category, 0) >= 2:
            continue

        selected.append(fund)

        category_count[category] = (
            category_count.get(category, 0) + 1
        )

        if len(selected) == top_n:
            break

    recommendations = pd.DataFrame(selected)

    if recommendations.empty:
        return recommendations

    # Generate explanations
    median_sharpe = funds["sharpe_ratio_3y"].median()
    median_volatility = funds["volatility_3y"].median()
    median_cagr = funds["cagr_3y"].median()
    median_drawdown = funds["max_drawdown"].median()

    def generate_explanation(fund):

        reasons = []

        if fund["sharpe_ratio_3y"] >= median_sharpe:
            reasons.append("Strong relative risk-adjusted performance")

        if fund["volatility_3y"] <= median_volatility:
            reasons.append("Lower historical volatility")

        if fund["cagr_3y"] >= median_cagr:
            reasons.append("Above-median 3-year CAGR")

        if fund["max_drawdown"] >= median_drawdown:
            reasons.append("Better historical drawdown")

        if not reasons:
            reasons.append("Selected through personalised ranking")

        return "; ".join(reasons)

    recommendations["why_recommended"] = (
        recommendations.apply(generate_explanation, axis=1)
    )

    return recommendations


# Display recommendations
st.divider()
st.subheader("Your Mutual Fund Recommendations")

if st.button("Generate Recommendations", type="primary"):

    recommendations = run_recommender(
        recommender_data,
        horizon,
        risk,
        preference,
        top_n
    )

    if recommendations.empty:

        st.warning(
            "No funds matched your preferences. "
            "Try changing your investment horizon, risk "
            "or fund preference."
        )

    else:

        st.success(
            f"{len(recommendations)} recommendations generated."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Investment Goal", goal)
        col2.metric("Monthly SIP", f"₹{monthly_budget:,}")
        col3.metric("Risk Profile", risk)

        display_columns = [
            "scheme_name",
            "fund_house",
            "category",
            "return_1y",
            "cagr_3y",
            "volatility_3y",
            "sharpe_ratio_3y",
            "max_drawdown",
            "recommendation_score",
            "why_recommended"
        ]

        st.dataframe(
            recommendations[display_columns].style.format({
                "return_1y": "{:.2%}",
                "cagr_3y": "{:.2%}",
                "volatility_3y": "{:.2%}",
                "max_drawdown": "{:.2%}",
                "sharpe_ratio_3y": "{:.2f}",
                "recommendation_score": "{:.3f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Recommendations CSV",
            data=recommendations.to_csv(index=False).encode("utf-8"),
            file_name="mutual_fund_recommendations.csv",
            mime="text/csv"
        )


# Disclaimer
st.divider()

st.caption(
    "For educational and research purposes only. "
    "Past performance does not guarantee future returns. "
    "This is not financial advice."
)
