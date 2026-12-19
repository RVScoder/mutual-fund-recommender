import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import (
    CLUSTERING_FEATURES,
    KMEANS_MODEL_PATH,
    KMEANS_SCALER_PATH,
    KMEANS_PCA_PATH,
    KMEANS_N_INIT,
    N_CLUSTERS,
    RANDOM_STATE,
    MUTUAL_FUND_CLUSTERS_PATH
)


def train_clustering_model(data):

    X = data[CLUSTERING_FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=KMEANS_N_INIT
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    clustered_data = data.copy()
    clustered_data["cluster"] = cluster_labels

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    silhouette = silhouette_score(X_scaled, cluster_labels)

    joblib.dump(kmeans, KMEANS_MODEL_PATH)
    joblib.dump(scaler, KMEANS_SCALER_PATH)
    joblib.dump(pca, KMEANS_PCA_PATH)

    clustered_data.to_csv(
        MUTUAL_FUND_CLUSTERS_PATH,
        index=False
    )

    return clustered_data, scaler, kmeans, pca, silhouette


def load_clustering_model():

    kmeans = joblib.load(KMEANS_MODEL_PATH)
    scaler = joblib.load(KMEANS_SCALER_PATH)
    pca = joblib.load(KMEANS_PCA_PATH)

    return scaler, kmeans, pca


def predict_clusters(data, scaler=None, kmeans=None):

    if scaler is None or kmeans is None:
        scaler, kmeans, _ = load_clustering_model()

    X = data[CLUSTERING_FEATURES].copy()
    X_scaled = scaler.transform(X)

    return kmeans.predict(X_scaled)


def get_cluster_profiles(data):

    return (
        data.groupby("cluster")[CLUSTERING_FEATURES]
        .mean()
        .round(4)
    )
