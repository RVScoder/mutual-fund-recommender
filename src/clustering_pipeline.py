
import pandas as pd

from models.clustering import (
    train_clustering_model,
    predict_clusters,
    get_cluster_profiles
)

from config import (
    CLUSTERING_FEATURES,
    MODEL_READY_CLUSTERING_PATH
)


# Prepare clustering dataset
def prepare_clustering_data(schemes):

    model_data = schemes[
        ["scheme_code", "scheme_name", "category"] +
        CLUSTERING_FEATURES
    ].copy()

    model_data = model_data.dropna(
        subset=CLUSTERING_FEATURES
    )

    return model_data.reset_index(drop=True)


# Run clustering pipeline
def run_clustering_pipeline(schemes):

    model_data = prepare_clustering_data(schemes)

    clustered_data, scaler, kmeans, pca, silhouette = (
        train_clustering_model(model_data)
    )

    MODEL_READY_CLUSTERING_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    clustered_data.to_csv(
        MODEL_READY_CLUSTERING_PATH,
        index=False
    )

    cluster_profiles = get_cluster_profiles(clustered_data)

    print("Clustering completed successfully.")
    print("Total schemes:", len(clustered_data))
    print("Number of clusters:", kmeans.n_clusters)
    print("Silhouette Score:", round(silhouette, 4))

    return clustered_data, cluster_profiles, silhouette


# Assign clusters to new funds
def assign_clusters(data):
    data = data.copy()
    data["cluster"] = predict_clusters(data)
    return data
