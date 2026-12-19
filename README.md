# Mutual Fund Recommender

An end-to-end machine learning-based mutual fund recommendation system that analyses Indian mutual funds and generates personalised fund recommendations based on an investor's risk tolerance, investment horizon and fund preferences.

The project combines **K-Means clustering and a personalised ranking-based recommendation engine** to identify and shortlist mutual funds using historical performance and risk metrics.

A Streamlit application provides an interactive interface for users to enter their investment preferences and explore recommended mutual funds.


## Features

- Historical mutual fund data analysis
- Mutual fund categorisation and preprocessing
- Feature engineering using historical NAV data
- K-Means clustering to group similar mutual funds
- Chronological model evaluation
- Investor profile-based fund filtering
- Risk-adjusted personalised fund ranking
- Diversification across fund categories and fund houses
- Explainable recommendations
- Interactive Streamlit application
- CSV export of recommendations

## Project Overview

The project is divided into five major stages:

1. **Data Collection:** Collecting mutual fund scheme information and historical NAV data.
2. **Exploratory Data Analysis and Feature Engineering:** Understanding fund characteristics and preparing model-ready features.
3. **Machine Learning:** Applying K-Means clustering.
4. **Recommendation Engine:** Filtering, ranking and diversifying funds based on investor preferences.
5. **Application:** Building an interactive Streamlit interface for generating recommendations.

## Machine Learning Models

### 1. K-Means Clustering

K-Means clustering is used to group mutual funds with similar performance and risk characteristics.

The clustering model uses five features:

- `return_1y`
- `cagr_3y`
- `volatility_3y`
- `sharpe_ratio_3y`
- `max_drawdown`

The features are standardised using `StandardScaler` before applying K-Means.

The final configuration uses:

| Parameter | Value |
|---|---|
| Algorithm | K-Means |
| Number of clusters | 4 |
| Random state | 42 |
| Initialisations | 20 |
| Feature scaling | StandardScaler |

PCA is used to reduce the scaled feature space to two dimensions for cluster visualisation.

The resulting clusters help identify groups of funds with comparable historical characteristics.

## Recommendation Engine

The recommendation engine uses investor preferences and historical fund characteristics to generate a diversified shortlist.

### Investor Profile

Users provide the following information:

- Investment goal
- Investment horizon
- Monthly SIP budget
- Risk tolerance
- Maximum loss tolerance
- Preferred fund category

### Recommendation Process

1. Investment Horizon Filtering
2. Fund Preference Filtering
3. Risk Filtering
4. Personalised Ranking
5. Diversification

The current Streamlit application implements the clustering-based weighted ranking and recommendation explanation process.

## Dataset

The project uses Indian mutual fund scheme information and historical Net Asset Value (NAV) data.

The dataset contains information required to calculate historical performance and risk metrics for mutual fund schemes.

The data collection process uses:

- **AMFI:** Association of Mutual Funds in India.
- **MFAPI:** Mutual Fund API for scheme information and historical NAV data.

The processed dataset includes information such as:

- Scheme code
- Scheme name
- Fund category
- Historical NAV
- One-year return
- Three-year CAGR
- Three-year volatility
- Sharpe ratio
- Maximum drawdown

### Mutual Funds Recommender dataset

The final dataset used for training is available on Kaggle:

**[Mutual Funds Dataset – Kaggle](https://www.kaggle.com/datasets/rvshekar/mutual-funds-dataset)**

*Note: The original datasets are not included in the repository. The model outputs and processed files must be available locally where required by the application.*

## Visual Results

### 1. Mutual Fund Category Distribution

Distribution of mutual fund schemes across different categories.

![Category Distribution](reports/figures/category_distribution.png)

### 2. Risk vs Return Analysis

Relationship between historical volatility and three-year CAGR across mutual fund schemes.

![Risk vs Return](reports/figures/risk_return_scatter.png)

### 3. K-Means Clustering

The four clusters identified by the K-Means model after reducing the feature space to two dimensions using PCA.

![K-Means Clustering](reports/figures/kmeans_cluster_visualization.png)

### 4. Cluster Profiles

The average historical performance and risk characteristics of the four identified clusters.

![Cluster Profiles](reports/figures/cluster_profiles.png)


## Streamlit Application

The project includes a Streamlit application that allows users to interact with the recommendation engine.

Run the application locally using:

```bash
streamlit run app.py
```

The application allows users to:

1. Enter their investment profile.
2. Select an investment horizon.
3. Choose their risk tolerance.
4. Select their preferred fund category.
5. Generate personalised recommendations.
6. Compare historical fund performance and risk metrics.
7. Download the recommended funds as a CSV file.


## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/mutual-fund-recommender.git
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```


## Project Structure

```text
mutual-fund-recommender/
│
├── models/
│   ├── __init__.py
│   ├── clustering.py
│   └── regression.py
│
├── notebooks/
│   └── mutual_funds_recommender.ipynb
│
├── outputs/
│   ├── kmeans_model.pkl
│   ├── kmeans_pca.pkl
│   ├── kmeans_scaler.pkl
│   ├── model_ready_clustering.csv
│   ├── mutual_fund_clusters.csv
│   └── rf_training_data.csv
│
├── reports/
│   ├── figures/
│   └── model_evaluation/
│
├── src/
│   ├── __init__.py
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── clustering.py
│   ├── regression_pipeline.py
│   ├── recommender.py
│   └── utils.py
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
└── .gitignore
```



## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Clustering | K-Means |
| Dimensionality Reduction | PCA |
| Model Persistence | Joblib |


## Disclaimer

This project is developed for educational and research purposes only.

The recommendations are based on historical mutual fund performance and quantitative risk metrics. Past performance does not guarantee future returns.

The application does not provide professional financial advice. Investors should conduct their own research and consider their financial circumstances before making investment decisions.