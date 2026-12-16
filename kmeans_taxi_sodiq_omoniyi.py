"""\
Module 4 Assignment: K-Means Clustering of NYC Yellow Taxi Trips
=================================================================
Dataset : NYC Taxi & Limousine Commission (TLC) Trip Record Data, hosted on the
          Registry of Open Data on AWS
          (https://registry.opendata.aws/nyc-tlc-trip-records-pds/).
IDE     : PyCharm

The application downloads/loads the January 2024 TLC Parquet dataset, performs
transparent data cleaning and exploratory analysis, compares candidate cluster
counts, fits K-Means (with explicit K-Means++ initialisation), evaluates the
result, and creates PCA/UMAP visualisations.

Quick start:
    python -m pip install -r requirements.txt
    python kmeans_taxi_sodiq_omoniyi.py

Examples:
    python kmeans_taxi_sodiq_omoniyi.py --clusters auto --max-rows 50000
    python kmeans_taxi_sodiq_omoniyi.py --clusters 5 --max-rows 100000
"""
from __future__ import annotations

# ============================================================================
# 1. IMPORT LIBRARIES AND DEPENDENCIES
# ============================================================================

import argparse
import logging
import time
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

# ============================================================================
# 2. CONFIGURATION AND APPLICATION SETTINGS
# ============================================================================

DATA_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_2024-01.parquet"
)
REQUIRED_COLUMNS = [
    "tpep_pickup_datetime", "tpep_dropoff_datetime",
    "passenger_count", "trip_distance", "fare_amount",
]
FEATURE_COLUMNS = [
    "trip_distance", "trip_duration_minutes", "passenger_count", "fare_amount",
]
# These are explicit screening rules for this project, not universal taxi-data rules.
VALIDATION_LIMITS = {
    "trip_distance": (0.1, 100.0),
    "trip_duration_minutes": (1.0, 180.0),
    "passenger_count": (1.0, 6.0),
    "fare_amount": (1.0, 500.0),
}
LOGGER = logging.getLogger("taxi_kmeans")


# ============================================================================
# 3. DATASET DOWNLOAD AND LOADING
# ============================================================================

def download_dataset(destination: Path, url: str = DATA_URL) -> Path:
    """Download the public TLC Parquet file, using a temporary file to avoid partial data."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        LOGGER.info("Using existing dataset: %s", destination)
        return destination
    try:
        import requests
        response = requests.get(url, timeout=(20, 180), stream=True)
        response.raise_for_status()
        temporary = destination.with_suffix(destination.suffix + ".part")
        with temporary.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
        temporary.replace(destination)
    except Exception as exc:
        raise RuntimeError(
            "Dataset download failed. Check your internet connection or download "
            f"the Parquet file manually. Details: {exc}"
        ) from exc
    LOGGER.info("Downloaded dataset to %s", destination)
    return destination


def load_dataset(path: Path, max_rows: int = 100_000,
                 random_state: int = 42) -> pd.DataFrame:
    """Read only required columns and take a reproducible sample to limit memory use."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    frame = pd.read_parquet(path, columns=REQUIRED_COLUMNS)
    if frame.empty:
        raise ValueError("The dataset contains no rows.")
    if max_rows < 1:
        raise ValueError("max_rows must be positive.")
    if len(frame) > max_rows:
        frame = frame.sample(n=max_rows, random_state=random_state)
    return frame.reset_index(drop=True)


# ============================================================================
# 4. DATA PREPROCESSING AND CLEANING
# ============================================================================

def preprocess_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps, engineer duration, and remove records outside documented plausibility limits."""
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = raw[REQUIRED_COLUMNS].copy()
    data["tpep_pickup_datetime"] = pd.to_datetime(
        data["tpep_pickup_datetime"], errors="coerce"
    )
    data["tpep_dropoff_datetime"] = pd.to_datetime(
        data["tpep_dropoff_datetime"], errors="coerce"
    )
    for column in ["passenger_count", "trip_distance", "fare_amount"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Trip duration is derived from drop-off minus pickup time, expressed in minutes.
    data["trip_duration_minutes"] = (
        data["tpep_dropoff_datetime"] - data["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0
    data = data.dropna(subset=FEATURE_COLUMNS)

    # Keep plausible records for this analysis. The thresholds should be disclosed
    # because changing them can change the feature distribution and cluster solution.
    valid = pd.Series(True, index=data.index)
    for column, (lower, upper) in VALIDATION_LIMITS.items():
        valid &= data[column].between(lower, upper)
    cleaned = data.loc[valid, FEATURE_COLUMNS].copy()
    if cleaned.empty:
        raise ValueError("No valid trips remain after preprocessing.")
    return cleaned.reset_index(drop=True)


# ============================================================================
# 5. FEATURE VALIDATION AND PREPARATION
# ============================================================================

def validate_feature_matrix(features: pd.DataFrame) -> np.ndarray:
    """Return a finite numeric matrix with the four expected clustering features."""
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("Features must be a non-empty pandas DataFrame.")
    missing = [column for column in FEATURE_COLUMNS if column not in features.columns]
    if missing:
        raise ValueError(f"Features are missing required columns: {missing}")
    values = features[FEATURE_COLUMNS].astype(float).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Features contain non-finite values.")
    return values


# ============================================================================
# 6. K-MEANS++ MODEL IMPLEMENTATION
# ============================================================================

def fit_kmeans(features: pd.DataFrame, n_clusters: int = 4,
               random_state: int = 42):
    """Scale the four features and fit K-Means using explicit K-Means++ initialisation.

    StandardScaler gives each variable a comparable scale before Euclidean-distance
    clustering. K-Means++ spreads the initial centroids more effectively than
    unstructured random starts. n_init=10 runs ten initialisations and retains the
    best solution; random_state makes the process reproducible.
    """
    values = validate_feature_matrix(features)
    # Each cluster needs at least one observation, and validation metrics require
    # fewer clusters than observations. Reject K == number of rows up front.
    if not 2 <= n_clusters < len(features):
        raise ValueError("n_clusters must be at least 2 and smaller than the row count.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=random_state,
    )
    labels = model.fit_predict(scaled)
    clustered = features.copy()
    clustered["cluster"] = labels
    return clustered, model, scaler, scaled


# ============================================================================
# 7. CLUSTER EVALUATION AND OPTIMAL K SELECTION
# ============================================================================

def evaluate_clustering(X_scaled: np.ndarray, labels: Iterable[int],
                        random_state: int = 42,
                        silhouette_sample_size: int = 5000) -> dict:
    """Calculate Silhouette, Davies-Bouldin and Calinski-Harabasz scores.

    All metrics use the original standardised four-feature space. For larger data,
    Silhouette is estimated from a reproducible sample; the other two metrics use
    all supplied rows. Higher Silhouette/Calinski-Harabasz and lower Davies-Bouldin
    are generally preferred, but no single metric proves that a clustering is best.
    """
    X_scaled = np.asarray(X_scaled, dtype=float)
    labels = np.asarray(list(labels))
    if X_scaled.ndim != 2 or len(X_scaled) != len(labels):
        raise ValueError("Feature rows and labels must have matching lengths.")
    if not np.isfinite(X_scaled).all():
        raise ValueError("Scaled features contain non-finite values.")
    if silhouette_sample_size < 2:
        raise ValueError("silhouette_sample_size must be at least 2.")
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        raise ValueError("Metrics require 2 to n-1 distinct clusters.")
    sample_size = min(silhouette_sample_size, len(labels))
    silhouette = silhouette_score(
        X_scaled, labels,
        sample_size=sample_size if sample_size < len(labels) else None,
        random_state=random_state,
    )
    return {
        "silhouette_score": float(silhouette),
        "davies_bouldin_index": float(davies_bouldin_score(X_scaled, labels)),
        "calinski_harabasz_index": float(calinski_harabasz_score(X_scaled, labels)),
    }


def _elbow_scores(k_values: Iterable[int], inertias: Iterable[float]) -> np.ndarray:
    """Estimate elbow strength as each point's distance above the endpoint chord."""
    k_array = np.asarray(list(k_values), dtype=float)
    inertia_array = np.asarray(list(inertias), dtype=float)
    if len(k_array) != len(inertia_array):
        raise ValueError("K values and inertia values must have matching lengths.")
    if len(k_array) < 3 or np.ptp(inertia_array) == 0:
        return np.zeros(len(k_array), dtype=float)
    if not np.isfinite(k_array).all() or not np.isfinite(inertia_array).all():
        raise ValueError("K values and inertia values must be finite.")
    if np.any(np.diff(k_array) <= 0):
        raise ValueError("K values must be strictly increasing.")
    # Normalise axes so K and inertia are comparable in the geometric calculation.
    x = (k_array - k_array.min()) / np.ptp(k_array)
    y = (inertia_array - inertia_array.min()) / np.ptp(inertia_array)
    # The straight line joining (0,1) to (1,0) is the no-clear-elbow baseline.
    distance = np.maximum(0.0, (1.0 - x - y) / np.sqrt(2.0))
    maximum = distance.max()
    return distance / maximum if maximum > 0 else distance


# Compare candidate values of K using internal validation metrics and inertia.
def compare_cluster_counts(X_scaled: np.ndarray, k_values=range(2, 9),
                           random_state: int = 42) -> pd.DataFrame:
    """Fit candidate K values and calculate metrics, inertia, elbow and a transparent ranking.

    The composite score averages percentile ranks for Silhouette, inverse
    Davies-Bouldin, Calinski-Harabasz and elbow strength. It is a screening aid,
    not a universally accepted statistical criterion. Review profiles and plots
    before accepting the recommended K.
    """
    X_scaled = np.asarray(X_scaled, dtype=float)
    if X_scaled.ndim != 2 or not np.isfinite(X_scaled).all():
        raise ValueError("X_scaled must be a finite two-dimensional feature matrix.")
    if len(X_scaled) < 4:
        raise ValueError("At least four observations are required to compare two K values.")

    # Ignore invalid candidate values, remove duplicates, and evaluate in ascending order.
    candidate_ks = sorted({int(k) for k in k_values if 2 <= int(k) < len(X_scaled)})
    if len(candidate_ks) < 2:
        raise ValueError("At least two valid candidate K values are required.")

    rows = []
    for k in candidate_ks:
        model = KMeans(
            n_clusters=k, init="k-means++", n_init=10, random_state=random_state
        )
        labels = model.fit_predict(X_scaled)
        scores = evaluate_clustering(X_scaled, labels, random_state=random_state)
        rows.append({"k": k, **scores, "inertia": float(model.inertia_)})

    comparison = pd.DataFrame(rows)
    comparison["elbow_score"] = _elbow_scores(comparison["k"], comparison["inertia"])
    # Percentile ranks put metrics on a comparable 0-1 scale while respecting direction.
    comparison["silhouette_rank"] = comparison["silhouette_score"].rank(pct=True)
    comparison["davies_bouldin_rank"] = (-comparison["davies_bouldin_index"]).rank(pct=True)
    comparison["calinski_harabasz_rank"] = comparison["calinski_harabasz_index"].rank(pct=True)
    comparison["elbow_rank"] = comparison["elbow_score"].rank(pct=True)
    rank_columns = [
        "silhouette_rank", "davies_bouldin_rank",
        "calinski_harabasz_rank", "elbow_rank",
    ]
    comparison["composite_score"] = comparison[rank_columns].mean(axis=1)
    recommended_k = int(
        comparison.sort_values(["composite_score", "silhouette_score"], ascending=False)
        .iloc[0]["k"]
    )
    comparison["recommended_k"] = recommended_k
    comparison["is_recommended"] = comparison["k"].eq(recommended_k)
    return comparison


# Retrieve the candidate K with the strongest composite evidence.
def select_recommended_k(comparison: pd.DataFrame) -> int:
    """Return the K selected by the transparent composite ranking in comparison results."""
    if comparison.empty or "composite_score" not in comparison or "k" not in comparison:
        raise ValueError("Comparison results must contain K and composite_score columns.")
    return int(comparison.sort_values(
        ["composite_score", "silhouette_score"], ascending=False
    ).iloc[0]["k"])


# Export a human-readable explanation so the K decision is auditable.
def _write_k_selection_justification(comparison: pd.DataFrame, output_dir: Path,
                                     final_k: int, recommended_k: int,
                                     selection_mode: str) -> None:
    """Write a plain-language audit trail explaining the K recommendation and final choice.

    The composite ranking is deliberately described as a heuristic. This report
    makes its inputs visible so a reviewer can inspect metric agreement, the
    inertia curve, and the final model choice rather than accepting an opaque result.
    """
    selected = comparison.loc[comparison["k"].eq(recommended_k)].iloc[0]
    best_silhouette_k = int(comparison.loc[comparison["silhouette_score"].idxmax(), "k"])
    best_davies_bouldin_k = int(comparison.loc[comparison["davies_bouldin_index"].idxmin(), "k"])
    best_calinski_harabasz_k = int(comparison.loc[comparison["calinski_harabasz_index"].idxmax(), "k"])
    best_elbow_k = int(comparison.loc[comparison["elbow_score"].idxmax(), "k"])
    lines = [
        "K-MEANS CLUSTER-COUNT SELECTION JUSTIFICATION",
        "=" * 48,
        f"Candidate values assessed: {', '.join(map(str, comparison['k'].tolist()))}",
        f"Multi-criteria recommended K: {recommended_k}",
        f"Final K used: {final_k}",
        f"Selection mode: {selection_mode}",
        "",
        "Evidence for the recommended K:",
        f"- Silhouette Score: {selected['silhouette_score']:.5f} (higher is generally better).",
        f"- Davies-Bouldin Index: {selected['davies_bouldin_index']:.5f} (lower is generally better).",
        f"- Calinski-Harabasz Index: {selected['calinski_harabasz_index']:.5f} (higher is generally better).",
        f"- Inertia: {selected['inertia']:.5f}; inspect the Elbow plot for diminishing returns.",
        f"- Composite percentile-rank score: {selected['composite_score']:.5f}.",
        f"- K with highest Silhouette Score: {best_silhouette_k}.",
        f"- K with lowest Davies-Bouldin Index: {best_davies_bouldin_k}.",
        f"- K with highest Calinski-Harabasz Index: {best_calinski_harabasz_k}.",
        f"- K with strongest geometric elbow score: {best_elbow_k}.",
        "",
        "How the recommendation is produced:",
        "The application ranks each candidate K on Silhouette, inverse Davies-Bouldin,",
        "Calinski-Harabasz, and the geometric elbow-strength score. It averages those",
        "four percentile ranks and uses Silhouette as a tie-breaker. The ranking is a",
        "transparent project heuristic, not a standard universal statistical rule.",
        "",
        "How to justify increasing or decreasing K:",
        "Increase K only if the additional group has a distinct, interpretable trip",
        "profile and the validation evidence supports the extra complexity. Prefer a",
        "smaller K if groups are redundant, unstable, very small, or not meaningfully",
        "different. Inertia always decreases or stays the same as K increases, so",
        "inertia alone is not evidence that more clusters are better.",
        "",
        "Important interpretation note:",
        "Review k_comparison_metrics.csv, elbow_method.png, metric_comparison.png,",
        "and cluster_profiles.csv together. If the final K differs from the recommended",
        "K, explain the manual override using the observed profiles and assignment",
        "context. Do not invent cluster meanings before reviewing the actual profiles.",
    ]
    (output_dir / "k_selection_justification.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


# ============================================================================
# 8. DIMENSIONALITY REDUCTION: PCA AND UMAP
# ============================================================================

def create_pca_embedding(X_scaled: np.ndarray) -> tuple[np.ndarray, float]:
    """Project standardised features to 2D with PCA and return explained variance."""
    if X_scaled.ndim != 2 or len(X_scaled) < 2 or X_scaled.shape[1] < 2:
        raise ValueError("PCA requires at least two rows and two feature columns.")
    reducer = PCA(n_components=2, random_state=42)
    embedding = reducer.fit_transform(X_scaled)
    return embedding, float(reducer.explained_variance_ratio_.sum())


def create_umap_embedding(X_scaled: np.ndarray, random_state: int = 42,
                          n_neighbors: int = 15, min_dist: float = 0.1) -> np.ndarray:
    """Create a 2D UMAP embedding for visual exploration, not metric calculation."""
    if X_scaled.ndim != 2 or len(X_scaled) < 3:
        raise ValueError("UMAP requires a 2D matrix containing at least 3 rows.")
    try:
        import umap
    except ImportError as exc:
        raise ImportError(
            "UMAP dependency missing. Install it with: python -m pip install umap-learn"
        ) from exc
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(n_neighbors, len(X_scaled) - 1),
        min_dist=min_dist,
        metric="euclidean",
        random_state=random_state,
    )
    return reducer.fit_transform(X_scaled)


# ============================================================================
# 9. CLUSTER PROFILING AND DATA-QUALITY ANALYSIS
# ============================================================================

def _cluster_profiles(clustered: pd.DataFrame) -> pd.DataFrame:
    """Summarise cluster size and typical trip characteristics for interpretation."""
    return clustered.groupby("cluster").agg(
        trip_count=("trip_distance", "size"),
        avg_distance_miles=("trip_distance", "mean"),
        median_distance_miles=("trip_distance", "median"),
        avg_duration_minutes=("trip_duration_minutes", "mean"),
        median_duration_minutes=("trip_duration_minutes", "median"),
        avg_passengers=("passenger_count", "mean"),
        avg_fare_usd=("fare_amount", "mean"),
        median_fare_usd=("fare_amount", "median"),
    ).round(2)


def _iqr_outlier_counts(cleaned: pd.DataFrame) -> dict[str, int]:
    """Count Tukey IQR outlier flags per feature without automatically deleting them."""
    counts = {}
    for column in FEATURE_COLUMNS:
        q1, q3 = cleaned[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        counts[column] = int((~cleaned[column].between(lower, upper)).sum())
    return counts


# Save EDA tables and feature-distribution plots for report evidence.
def _save_eda_outputs(cleaned: pd.DataFrame, output_dir: Path) -> None:
    """Export descriptive statistics, feature correlations and distribution plots."""
    cleaned[FEATURE_COLUMNS].describe().round(3).to_csv(
        output_dir / "feature_descriptive_statistics.csv"
    )
    cleaned[FEATURE_COLUMNS].corr().round(4).to_csv(
        output_dir / "feature_correlation_matrix.csv"
    )
    axes = cleaned[FEATURE_COLUMNS].hist(figsize=(11, 8), bins=30)
    # pandas returns a 2D array of axes; label the generated figure consistently.
    for axis_row in axes:
        for axis in np.atleast_1d(axis_row):
            axis.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_distributions.png", dpi=180)
    plt.close("all")


# ============================================================================
# 10. VISUALISATION AND RESULTS EXPORT
# ============================================================================

def save_outputs(clustered: pd.DataFrame, X_scaled: np.ndarray,
                 metric_scores: dict, comparison: pd.DataFrame,
                 output_dir: Path, raw_rows: int,
                 umap_max_rows: int = 10_000, random_state: int = 42,
                 runtime_seconds: float | None = None,
                 selection_mode: str = "automatic") -> None:
    """Write analysis tables, data-quality evidence and PCA/UMAP/Elbow plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clustered.to_csv(output_dir / "clustered_taxi_trips.csv", index=False)
    profiles = _cluster_profiles(clustered)
    profiles.to_csv(output_dir / "cluster_profiles.csv")
    pd.DataFrame([metric_scores]).to_csv(
        output_dir / "clustering_evaluation_metrics.csv", index=False
    )
    comparison.to_csv(output_dir / "k_comparison_metrics.csv", index=False)
    final_k = int(clustered["cluster"].nunique())
    recommended_k = select_recommended_k(comparison)
    _save_eda_outputs(clustered, output_dir)

    # Record how many rows were removed and which remaining values are IQR outlier flags.
    iqr_counts = _iqr_outlier_counts(clustered)
    with (output_dir / "data_quality_report.txt").open("w", encoding="utf-8") as file:
        file.write("DATA QUALITY AND PREPROCESSING REPORT\n")
        file.write(f"Rows loaded into analysis: {raw_rows:,}\n")
        file.write(f"Rows retained after cleaning: {len(clustered):,}\n")
        file.write(f"Rows excluded: {raw_rows - len(clustered):,}\n")
        file.write("\nPlausibility screening limits (inclusive):\n")
        for column, (lower, upper) in VALIDATION_LIMITS.items():
            file.write(f"{column}: {lower} to {upper}\n")
        file.write("\nIQR outlier flags among retained records (not automatically removed):\n")
        for column, count in iqr_counts.items():
            file.write(f"{column}: {count:,}\n")
        file.write("\nIQR flags identify statistical extremity, not necessarily data errors.\n")

    # Plot distance against duration to inspect the assigned groups in original units.
    plt.figure(figsize=(9, 6))
    points = plt.scatter(
        clustered["trip_distance"], clustered["trip_duration_minutes"],
        c=clustered["cluster"], cmap="viridis", alpha=0.45, s=10,
    )
    plt.xlabel("Trip distance (miles)")
    plt.ylabel("Trip duration (minutes)")
    plt.title("NYC Yellow Taxi Trips: K-Means assignments")
    plt.colorbar(points, label="Cluster")
    plt.tight_layout()
    plt.savefig(output_dir / "cluster_visualisation.png", dpi=180)
    plt.close()

    # Elbow plot: inertia must decrease as K grows; the bend indicates diminishing returns.
    plt.figure(figsize=(8, 5))
    plt.plot(comparison["k"], comparison["inertia"], marker="o")
    recommended_k = select_recommended_k(comparison)
    plt.axvline(recommended_k, linestyle="--", label=f"Composite recommendation: K={recommended_k}")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia (within-cluster sum of squares)")
    plt.title("Elbow Method: Inertia by number of clusters")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "elbow_method.png", dpi=180)
    plt.close()

    # Compare the three validation metrics across candidate K values.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, column, title in zip(
        axes,
        ["silhouette_score", "davies_bouldin_index", "calinski_harabasz_index"],
        ["Silhouette (higher is better)", "Davies-Bouldin (lower is better)",
         "Calinski-Harabasz (higher is better)"],
    ):
        axis.plot(comparison["k"], comparison[column], marker="o")
        axis.set_xlabel("K")
        axis.set_title(title)
        axis.grid(alpha=0.25)
    fig.suptitle("Clustering validation metrics by K")
    fig.tight_layout()
    fig.savefig(output_dir / "metric_comparison.png", dpi=180)
    plt.close(fig)

    # Use identical row indices for PCA and UMAP so their projections are comparable.
    rng = np.random.default_rng(random_state)
    indices = (
        np.sort(rng.choice(len(clustered), umap_max_rows, replace=False))
        if len(clustered) > umap_max_rows else np.arange(len(clustered))
    )
    labels_subset = clustered.iloc[indices]["cluster"].to_numpy()
    pca_embedding, pca_variance = create_pca_embedding(X_scaled[indices])
    pca_frame = pd.DataFrame({
        "pca_1": pca_embedding[:, 0], "pca_2": pca_embedding[:, 1],
        "cluster": labels_subset,
    })
    pca_frame.to_csv(output_dir / "pca_coordinates.csv", index=False)
    plt.figure(figsize=(9, 7))
    points = plt.scatter(pca_embedding[:, 0], pca_embedding[:, 1],
                         c=labels_subset, cmap="viridis", s=9, alpha=0.65)
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.title(f"PCA 2D projection (first two components explain {pca_variance:.1%})")
    plt.colorbar(points, label="K-Means cluster")
    plt.tight_layout()
    plt.savefig(output_dir / "pca_cluster_visualisation.png", dpi=220)
    plt.close()

    umap_embedding = create_umap_embedding(X_scaled[indices], random_state=random_state)
    umap_frame = pd.DataFrame({
        "umap_1": umap_embedding[:, 0], "umap_2": umap_embedding[:, 1],
        "cluster": labels_subset,
    })
    umap_frame.to_csv(output_dir / "umap_coordinates.csv", index=False)
    plt.figure(figsize=(9, 7))
    points = plt.scatter(umap_embedding[:, 0], umap_embedding[:, 1],
                         c=labels_subset, cmap="viridis", s=9, alpha=0.65)
    plt.xlabel("UMAP dimension 1")
    plt.ylabel("UMAP dimension 2")
    plt.title("UMAP 2D exploratory projection")
    plt.colorbar(points, label="K-Means cluster")
    plt.tight_layout()
    plt.savefig(output_dir / "umap_cluster_visualisation.png", dpi=220)
    plt.close()

    # Save a separate plain-language explanation for the model-selection decision.
    _write_k_selection_justification(
        comparison, output_dir, final_k, recommended_k, selection_mode
    )

    with (output_dir / "run_summary.txt").open("w", encoding="utf-8") as file:
        file.write("NYC TLC K-MEANS APPLICATION RUN SUMMARY\n")
        file.write(f"Rows loaded: {raw_rows:,}\nRows clustered: {len(clustered):,}\n")
        file.write(f"Final K used: {clustered['cluster'].nunique()}\n")
        file.write(f"Composite recommended K: {recommended_k}\n")
        file.write(f"Selection mode: {selection_mode}\n")
        file.write(f"PCA variance explained by first two components: {pca_variance:.4f}\n")
        if runtime_seconds is not None:
            file.write(f"Pipeline runtime (seconds): {runtime_seconds:.2f}\n")
        file.write("\nFinal-model metrics (original standardised feature space):\n")
        for name, value in metric_scores.items():
            file.write(f"{name}: {value:.5f}\n")
        file.write("\nCandidate K comparison (rank-based composite is a heuristic):\n")
        file.write(comparison.round(5).to_string(index=False))
        file.write("\n\nCluster profiles (cluster IDs are arbitrary):\n")
        file.write(profiles.to_string())
        file.write(
            "\n\nInterpret cluster IDs using their feature profiles. PCA and UMAP are "
            "2D visual aids, not validation metrics. The three metrics are computed "
            "in the original standardised four-feature space.\n"
        )


# ============================================================================
# 11. END-TO-END CLUSTERING PIPELINE
# ============================================================================

def run_pipeline(data_path: Path, output_dir: Path, n_clusters: int | str = "auto",
                 max_rows: int = 100_000) -> dict:
    """Run the end-to-end analysis, using an evidence-led K recommendation by default."""
    start_time = time.perf_counter()
    if not data_path.exists():
        download_dataset(data_path)
    raw = load_dataset(data_path, max_rows=max_rows)
    clean = preprocess_data(raw)
    # Fit one scaler for both candidate-K comparison and the final selected model.
    raw_values = validate_feature_matrix(clean)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(raw_values)
    # At least four cleaned records are needed to compare K=2 with another valid K.
    if len(clean) < 4:
        raise ValueError(
            "At least four valid taxi trips are required after cleaning to compare candidate cluster counts."
        )
    # Evaluate K=2 through K=8, stopping before K equals the number of observations.
    max_candidate_k = min(8, len(clean) - 1)
    comparison = compare_cluster_counts(X_scaled, range(2, max_candidate_k + 1))
    recommended_k = select_recommended_k(comparison)
    final_k = recommended_k if str(n_clusters).lower() == "auto" else int(n_clusters)
    if not 2 <= final_k < len(clean):
        raise ValueError("Requested cluster count must be at least 2 and smaller than the number of cleaned rows.")

    # Fit final model using the same scaled feature matrix used for K comparison.
    model = KMeans(
        n_clusters=final_k, init="k-means++", n_init=10, random_state=42
    )
    labels = model.fit_predict(X_scaled)
    clustered = clean.copy()
    clustered["cluster"] = labels
    metrics = evaluate_clustering(X_scaled, labels)
    runtime_seconds = time.perf_counter() - start_time
    selection_mode = "automatic" if str(n_clusters).lower() == "auto" else "manual override"
    save_outputs(
        clustered, X_scaled, metrics, comparison, output_dir,
        raw_rows=len(raw), runtime_seconds=runtime_seconds,
        selection_mode=selection_mode,
    )
    return {
        "rows_loaded": len(raw),
        "valid_rows_clustered": len(clustered),
        "rows_excluded": len(raw) - len(clustered),
        "recommended_k": recommended_k,
        "clusters_used": int(clustered["cluster"].nunique()),
        "selection_mode": selection_mode,
        "silhouette_score": metrics["silhouette_score"],
        "davies_bouldin_index": metrics["davies_bouldin_index"],
        "calinski_harabasz_index": metrics["calinski_harabasz_index"],
        "cluster_sizes": clustered["cluster"].value_counts().sort_index().to_dict(),
        "runtime_seconds": runtime_seconds,
    }


# ============================================================================
# 12. COMMAND-LINE INTERFACE AND APPLICATION EXECUTION
# ============================================================================

def main() -> None:
    """Parse command-line options, execute the pipeline and print a concise result summary."""
    parser = argparse.ArgumentParser(description="Cluster NYC yellow taxi trips.")
    parser.add_argument(
        "--clusters", default="auto",
        help="Number of clusters, or 'auto' to use the multi-criteria recommendation (default: auto).",
    )
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--data", type=Path, default=Path("data/yellow_tripdata_2024-01.parquet"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.max_rows < 3:
        parser.error("--max-rows must be at least 3")
    try:
        results = run_pipeline(args.data, args.output, args.clusters, args.max_rows)
    except Exception as error:
        LOGGER.exception("Application failed: %s", error)
        raise SystemExit(1) from error
    print("\nK-Means application completed successfully.")
    for key, value in results.items():
        print(f"{key}: {value}")
    print(f"\nOutputs saved in: {args.output.resolve()}")


if __name__ == "__main__":
    main()
