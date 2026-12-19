
import pandas as pd

from config import (
    EXCLUDED_SCHEME_CODES,
    CLUSTERING_FEATURES
)


# Clean mutual fund scheme data
def preprocess_schemes(data):

    schemes = data.copy()

    required_columns = [
        "scheme_code",
        "scheme_name",
        "category"
    ] + CLUSTERING_FEATURES

    missing_columns = set(required_columns) - set(schemes.columns)

    if missing_columns:
        raise ValueError(
            f"Missing scheme columns: {missing_columns}"
        )

    schemes["scheme_code"] = pd.to_numeric(
        schemes["scheme_code"],
        errors="coerce"
    )

    schemes = schemes.dropna(
        subset=["scheme_code", "scheme_name", "category"]
    ).copy()

    schemes["scheme_code"] = schemes["scheme_code"].astype(int)

    schemes = schemes[
        ~schemes["scheme_code"].isin(EXCLUDED_SCHEME_CODES)
    ].copy()

    schemes = schemes.drop_duplicates(
        subset="scheme_code",
        keep="last"
    )

    for column in CLUSTERING_FEATURES:
        schemes[column] = pd.to_numeric(
            schemes[column],
            errors="coerce"
        )

    schemes = schemes.dropna(
        subset=CLUSTERING_FEATURES
    )

    schemes = schemes.reset_index(drop=True)

    return schemes


# Clean historical NAV data
def preprocess_nav(data):

    nav = data.copy()

    required_columns = [
        "scheme_code",
        "date",
        "nav"
    ]

    missing_columns = set(required_columns) - set(nav.columns)

    if missing_columns:
        raise ValueError(
            f"Missing NAV columns: {missing_columns}"
        )

    nav["scheme_code"] = pd.to_numeric(
        nav["scheme_code"],
        errors="coerce"
    )

    nav["date"] = pd.to_datetime(
        nav["date"],
        errors="coerce"
    )

    nav["nav"] = pd.to_numeric(
        nav["nav"],
        errors="coerce"
    )

    nav = nav.dropna(
        subset=["scheme_code", "date", "nav"]
    ).copy()

    nav["scheme_code"] = nav["scheme_code"].astype(int)

    nav = nav[
        ~nav["scheme_code"].isin(EXCLUDED_SCHEME_CODES)
    ].copy()

    nav = nav[nav["nav"] > 0].copy()

    nav = nav.drop_duplicates(
        subset=["scheme_code", "date"],
        keep="last"
    )

    nav = nav.sort_values(
        ["scheme_code", "date"]
    ).reset_index(drop=True)

    return nav
