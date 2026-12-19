from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_READY_DATA_DIR = DATA_DIR / "model_ready"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_EVALUATION_DIR = REPORTS_DIR / "model_evaluation"

# Dataset paths
SCHEMES_DATA_PATH = PROCESSED_DATA_DIR / "schemes.csv"
NAV_DATA_PATH = PROCESSED_DATA_DIR / "nav_data.csv"

MODEL_READY_CLUSTERING_PATH = MODEL_READY_DATA_DIR / "model_ready_clustering.csv"
MUTUAL_FUND_CLUSTERS_PATH = MODEL_READY_DATA_DIR / "mutual_fund_clusters.csv"

# Model artifact paths
KMEANS_MODEL_PATH = OUTPUTS_DIR / "kmeans_model.pkl"
KMEANS_SCALER_PATH = OUTPUTS_DIR / "kmeans_scaler.pkl"
KMEANS_PCA_PATH = OUTPUTS_DIR / "kmeans_pca.pkl"

RANDOM_FOREST_MODEL_PATH = OUTPUTS_DIR / "random_forest_model.pkl"

# Model features
CLUSTERING_FEATURES = [
    "return_1y",
    "cagr_3y",
    "volatility_3y",
    "sharpe_ratio_3y",
    "max_drawdown"
]

REGRESSION_FEATURES = [
    "return_1y",
    "cagr_3y",
    "volatility_3y",
    "sharpe_ratio_3y",
    "max_drawdown"
]

REGRESSION_TARGET = "future_return_1y"


# Data cleaning
EXCLUDED_SCHEME_CODES = [
    148101,
    148080,
    147697,
    147689,
    120304
]


# Model configuration
RANDOM_STATE = 42
N_CLUSTERS = 4
KMEANS_N_INIT = 20

RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_split": 10,
    "min_samples_leaf": 4,
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}


# Regression training period
TRAIN_END_YEAR = 2021
TEST_START_YEAR = 2023
TEST_END_YEAR = 2024
