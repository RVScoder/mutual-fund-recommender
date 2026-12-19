
import pandas as pd


# Investment horizon mapping
HORIZON_MAPPING = {
    "1-3 years": 2,
    "3-5 years": 4,
    "5-10 years": 7.5,
    "10+ years": 12
}


# Category keywords based on investment horizon
HORIZON_KEYWORDS = {
    "short": [
        "liquid fund",
        "ultra short",
        "low duration",
        "money market",
        "short duration",
        "overnight",
        "banking and psu"
    ],
    "medium": [
        "debt",
        "hybrid",
        "balanced advantage",
        "equity savings"
    ],
    "long": [
        "equity",
        "hybrid",
        "index",
        "large cap",
        "flexi cap",
        "debt"
    ]
}


# Volatility limits based on risk tolerance
VOLATILITY_LIMITS = {
    "Low": 0.10,
    "Moderate": 0.20,
    "High": 0.40
}


# Preferred fund category keywords
PREFERENCE_KEYWORDS = {
    "Equity": ["equity"],
    "Debt": ["debt", "income/debt"],
    "Hybrid": ["hybrid"],
    "Index Funds": ["index"],
    "International Funds": ["overseas", "international"]
}


# Ranking weights based on risk tolerance
RISK_WEIGHTS = {
    "Low": {
        "cagr": 0.15,
        "sharpe": 0.30,
        "return": 0.10,
        "volatility": 0.25,
        "drawdown": 0.20
    },
    "Moderate": {
        "cagr": 0.20,
        "sharpe": 0.25,
        "return": 0.10,
        "volatility": 0.25,
        "drawdown": 0.20
    },
    "High": {
        "cagr": 0.30,
        "sharpe": 0.20,
        "return": 0.25,
        "volatility": 0.10,
        "drawdown": 0.15
    }
}


# Filter funds based on investor preferences
def filter_eligible_funds(data, investor_preferences):

    funds = data.copy()

    required_columns = [
        "scheme_code",
        "scheme_name",
        "category",
        "history_years",
        "volatility_3y",
        "cagr_3y",
        "return_1y",
        "sharpe_ratio_3y",
        "max_drawdown",
        "cluster",
        "fund_house"
    ]

    missing_columns = set(required_columns) - set(funds.columns)

    if missing_columns:
        raise ValueError(
            f"Missing recommendation columns: {missing_columns}"
        )

    # Remove funds without sufficient historical data
    funds = funds[
        funds["history_years"].ge(3)
    ].copy()

    if "has_3y_history" in funds.columns:
        funds = funds[
            funds["has_3y_history"].fillna(False)
        ].copy()

    # Identify eligible categories
    funds["category_lower"] = (
        funds["category"].fillna("").str.lower()
    )

    horizon = investor_preferences["horizon_years"]
    risk = investor_preferences["risk_tolerance"]

    if horizon <= 3:
        allowed_keywords = HORIZON_KEYWORDS["short"]

    elif horizon <= 5:
        allowed_keywords = HORIZON_KEYWORDS["medium"]

    else:
        allowed_keywords = HORIZON_KEYWORDS["long"]

    funds = funds[
        funds["category_lower"].apply(
            lambda category: any(
                keyword in category
                for keyword in allowed_keywords
            )
        )
    ].copy()

    # Apply preferred fund type
    preference = investor_preferences["fund_preference"]

    if preference != "No Preference":

        selected_keywords = PREFERENCE_KEYWORDS.get(preference)

        if selected_keywords is None:
            raise ValueError(
                f"Invalid fund preference: {preference}"
            )

        funds = funds[
            funds["category_lower"].apply(
                lambda category: any(
                    keyword in category
                    for keyword in selected_keywords
                )
            )
        ].copy()

    # Apply risk-based volatility filter
    funds = funds[
        funds["volatility_3y"] <= VOLATILITY_LIMITS[risk]
    ].copy()

    return funds.drop_duplicates(
        subset="scheme_code"
    ).reset_index(drop=True)


# Calculate cluster statistics
def analyze_clusters(eligible_funds):

    if eligible_funds.empty:
        return pd.DataFrame()

    return (
        eligible_funds
        .groupby("cluster")
        .agg(
            fund_count=("scheme_code", "count"),
            avg_return=("return_1y", "mean"),
            avg_cagr=("cagr_3y", "mean"),
            avg_volatility=("volatility_3y", "mean"),
            avg_sharpe=("sharpe_ratio_3y", "mean"),
            avg_drawdown=("max_drawdown", "mean")
        )
        .round(4)
    )


# Calculate personalised ranking scores
def rank_funds(eligible_funds, investor_preferences):

    if eligible_funds.empty:
        return eligible_funds.copy()

    ranked_funds = eligible_funds.copy()

    risk = investor_preferences["risk_tolerance"]
    horizon = investor_preferences["horizon_years"]

    weights = RISK_WEIGHTS[risk].copy()

    # Adjust ranking weights for shorter investment horizons
    if horizon <= 3:
        weights["volatility"] += 0.05
        weights["drawdown"] += 0.05
        weights["cagr"] -= 0.05
        weights["return"] -= 0.05

    # Calculate percentile scores
    ranked_funds["cagr_score"] = (
        ranked_funds["cagr_3y"].rank(pct=True)
    )

    ranked_funds["sharpe_score"] = (
        ranked_funds["sharpe_ratio_3y"].rank(pct=True)
    )

    ranked_funds["return_score"] = (
        ranked_funds["return_1y"].rank(pct=True)
    )

    ranked_funds["volatility_score"] = (
        1 - ranked_funds["volatility_3y"].rank(pct=True)
    )

    ranked_funds["drawdown_score"] = (
        ranked_funds["max_drawdown"].rank(pct=True)
    )

    # Calculate recommendation score
    ranked_funds["recommendation_score"] = (
        weights["cagr"] * ranked_funds["cagr_score"]
        + weights["sharpe"] * ranked_funds["sharpe_score"]
        + weights["return"] * ranked_funds["return_score"]
        + weights["volatility"] * ranked_funds["volatility_score"]
        + weights["drawdown"] * ranked_funds["drawdown_score"]
    )

    ranked_funds = ranked_funds.sort_values(
        "recommendation_score",
        ascending=False
    ).reset_index(drop=True)

    return ranked_funds


# Select diversified recommendations
def diversify_recommendations(ranked_funds, top_n=5):

    selected = []
    category_count = {}
    fund_house_count = {}

    for _, fund in ranked_funds.iterrows():

        category = fund["category"]
        house = fund["fund_house"]

        if category_count.get(category, 0) >= 2:
            continue

        if fund_house_count.get(house, 0) >= 2:
            continue

        selected.append(fund)

        category_count[category] = (
            category_count.get(category, 0) + 1
        )

        fund_house_count[house] = (
            fund_house_count.get(house, 0) + 1
        )

        if len(selected) == top_n:
            break

    return pd.DataFrame(selected).reset_index(drop=True)


# Generate recommendation explanations
def generate_explanations(recommendations, ranked_funds):

    if recommendations.empty:
        return recommendations

    median_sharpe = ranked_funds["sharpe_ratio_3y"].median()
    median_volatility = ranked_funds["volatility_3y"].median()
    median_cagr = ranked_funds["cagr_3y"].median()
    median_drawdown = ranked_funds["max_drawdown"].median()

    def explain(fund):

        reasons = []

        if fund["sharpe_ratio_3y"] >= median_sharpe:
            reasons.append(
                "Strong relative risk-adjusted performance"
            )

        if fund["volatility_3y"] <= median_volatility:
            reasons.append(
                "Lower-than-median historical volatility"
            )

        if fund["cagr_3y"] >= median_cagr:
            reasons.append(
                "Above-median historical 3-year CAGR"
            )

        if fund["max_drawdown"] >= median_drawdown:
            reasons.append(
                "Better historical drawdown than the candidate median"
            )

        if not reasons:
            reasons.append(
                "Selected through personalised fund ranking"
            )

        return "; ".join(reasons)

    recommendations["why_recommended"] = (
        recommendations.apply(explain, axis=1)
    )

    return recommendations


# Run complete recommendation pipeline
def run_recommender(
    recommender_data,
    investor_preferences,
    top_n=5
):

    if investor_preferences["risk_tolerance"] not in VOLATILITY_LIMITS:
        raise ValueError("Invalid investor risk tolerance.")

    if investor_preferences["fund_preference"] not in (
        ["No Preference"] + list(PREFERENCE_KEYWORDS)
    ):
        raise ValueError("Invalid fund preference.")

    eligible_funds = filter_eligible_funds(
        recommender_data,
        investor_preferences
    )

    if eligible_funds.empty:
        return None, "No funds matched the investor preferences."

    cluster_comparison = analyze_clusters(eligible_funds)

    ranked_funds = rank_funds(
        eligible_funds,
        investor_preferences
    )

    recommendations = diversify_recommendations(
        ranked_funds,
        top_n
    )

    if recommendations.empty:
        return None, "No diversified recommendations could be generated."

    recommendations = generate_explanations(
        recommendations,
        ranked_funds
    )

    return {
        "eligible_funds": eligible_funds,
        "cluster_comparison": cluster_comparison,
        "ranked_funds": ranked_funds,
        "recommendations": recommendations
    }, None
