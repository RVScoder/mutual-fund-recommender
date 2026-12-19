
import numpy as np
import pandas as pd

from config import (
    EXCLUDED_SCHEME_CODES,
    MODEL_READY_DATA_DIR
)


# Generate historical NAV-based features
def create_historical_features(nav, valid_scheme_codes=None):

    nav_data = nav.copy()

    nav_data["date"] = pd.to_datetime(nav_data["date"])

    nav_data = nav_data.sort_values(
        ["scheme_code", "date"]
    )

    nav_data = nav_data[
        ~nav_data["scheme_code"].isin(EXCLUDED_SCHEME_CODES)
    ].copy()

    if valid_scheme_codes is not None:
        nav_data = nav_data[
            nav_data["scheme_code"].isin(valid_scheme_codes)
        ]

    records = []

    for code, fund in nav_data.groupby("scheme_code"):

        fund = fund.sort_values("date").reset_index(drop=True)

        dates = fund["date"].values
        prices = fund["nav"].values

        if len(fund) < 750:
            continue

        for year in range(2010, 2026):

            anchor_date = np.datetime64(f"{year}-12-31")

            anchor_idx = np.searchsorted(
                dates, anchor_date, side="right"
            ) - 1

            if anchor_idx < 0:
                continue

            actual_date = dates[anchor_idx]

            idx_1y = np.searchsorted(
                dates,
                actual_date - np.timedelta64(365, "D"),
                side="right"
            ) - 1

            idx_3y = np.searchsorted(
                dates,
                actual_date - np.timedelta64(1095, "D"),
                side="right"
            ) - 1

            target_idx = np.searchsorted(
                dates,
                actual_date + np.timedelta64(365, "D"),
                side="left"
            )

            if min(idx_1y, idx_3y) < 0 or target_idx >= len(fund):
                continue

            target_days = (
                dates[target_idx] - actual_date
            ) / np.timedelta64(1, "D")

            if target_days > 370:
                continue

            nav_1y = prices[idx_1y]
            nav_3y = prices[idx_3y]
            current_nav = prices[anchor_idx]

            if min(nav_1y, nav_3y, current_nav) <= 0:
                continue

            history = prices[idx_3y:anchor_idx + 1]

            daily_returns = (
                pd.Series(history)
                .pct_change()
                .dropna()
            )

            future_returns = prices[anchor_idx:target_idx + 1]

            all_returns = np.concatenate([
                daily_returns.values,
                pd.Series(future_returns)
                .pct_change()
                .dropna()
                .values
            ])

            if np.any(~np.isfinite(all_returns)):
                continue

            if np.any(np.abs(all_returns) > 0.50):
                continue

            volatility = daily_returns.std() * np.sqrt(252)

            if not np.isfinite(volatility) or volatility == 0:
                continue

            return_1y = current_nav / nav_1y - 1

            cagr_3y = (
                (current_nav / nav_3y) ** (1 / 3) - 1
            )

            sharpe_ratio = (
                daily_returns.mean() / daily_returns.std()
            ) * np.sqrt(252)

            max_drawdown = (
                pd.Series(history) /
                pd.Series(history).cummax() - 1
            ).min()

            future_return = (
                prices[target_idx] / current_nav - 1
            )

            records.append({
                "scheme_code": code,
                "year": year,
                "return_1y": return_1y,
                "cagr_3y": cagr_3y,
                "volatility_3y": volatility,
                "sharpe_ratio_3y": sharpe_ratio,
                "max_drawdown": max_drawdown,
                "future_return_1y": future_return
            })

    rf_data = pd.DataFrame(records)

    return rf_data


# Save historical training dataset
def save_historical_features(rf_data):

    MODEL_READY_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = MODEL_READY_DATA_DIR / "rf_training_data.csv"

    rf_data.to_csv(
        output_path,
        index=False
    )

    print("Historical training dataset saved:", output_path)
    print("Dataset shape:", rf_data.shape)
