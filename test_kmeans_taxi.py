"""Unit tests for data preparation, K-Means++, model selection and projections."""

import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

# Add the main project directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from kmeans_taxi_sodiq_omoniyi import (
    compare_cluster_counts,
    create_pca_embedding,
    create_umap_embedding,
    evaluate_clustering,
    fit_kmeans,
    preprocess_data,
    select_recommended_k,
)


def sample_raw_data():
    """Create a small deterministic taxi-like dataset for isolated unit tests."""
    return pd.DataFrame({
        "tpep_pickup_datetime": pd.to_datetime([
            "2024-01-01 08:00:00", "2024-01-01 09:00:00",
            "2024-01-01 10:00:00", "2024-01-01 11:00:00",
            "2024-01-01 12:00:00", "2024-01-01 13:00:00",
            "2024-01-01 14:00:00", "2024-01-01 15:00:00",
        ]),
        "tpep_dropoff_datetime": pd.to_datetime([
            "2024-01-01 08:12:00", "2024-01-01 09:45:00",
            "2024-01-01 10:08:00", "2024-01-01 11:50:00",
            "2024-01-01 12:15:00", "2024-01-01 13:30:00",
            "2024-01-01 14:10:00", "2024-01-01 15:55:00",
        ]),
        "passenger_count": [1, 2, 1, 3, 1, 2, 1, 3],
        "trip_distance": [2.0, 12.0, 1.5, 15.0, 3.0, 10.0, 2.5, 14.0],
        "fare_amount": [10.0, 35.0, 8.0, 45.0, 14.0, 30.0, 12.0, 42.0],
    })


class TestPreprocessing(unittest.TestCase):
    def test_engineers_duration(self):
        cleaned = preprocess_data(sample_raw_data())
        self.assertEqual(len(cleaned), 8)
        self.assertAlmostEqual(cleaned.loc[0, "trip_duration_minutes"], 12.0)

    def test_removes_implausible_trip(self):
        raw = sample_raw_data()
        raw.loc[0, "trip_distance"] = -5
        self.assertEqual(len(preprocess_data(raw)), 7)

    def test_missing_column_raises_error(self):
        with self.assertRaises(ValueError):
            preprocess_data(sample_raw_data().drop(columns=["fare_amount"]))

    def test_empty_after_cleaning_raises_error(self):
        raw = sample_raw_data()
        raw["trip_distance"] = -1
        with self.assertRaises(ValueError):
            preprocess_data(raw)


class TestClusteringAndMetrics(unittest.TestCase):
    def setUp(self):
        self.features = preprocess_data(sample_raw_data())

    def test_kmeans_returns_requested_clusters_and_uses_kmeans_plus_plus(self):
        clustered, model, scaler, scaled = fit_kmeans(self.features, n_clusters=2)
        self.assertEqual(clustered["cluster"].nunique(), 2)
        self.assertEqual(model.n_clusters, 2)
        self.assertEqual(model.init, "k-means++")
        self.assertEqual(model.n_init, 10)
        self.assertEqual(scaled.shape, (8, 4))

    def test_invalid_cluster_count_raises_error(self):
        with self.assertRaises(ValueError):
            fit_kmeans(self.features, n_clusters=1)

    def test_cluster_count_equal_to_row_count_is_rejected(self):
        with self.assertRaises(ValueError):
            fit_kmeans(self.features, n_clusters=len(self.features))

    def test_all_three_metrics_return_finite_values(self):
        clustered, _, _, scaled = fit_kmeans(self.features, n_clusters=2)
        metrics = evaluate_clustering(scaled, clustered["cluster"])
        self.assertEqual(set(metrics), {
            "silhouette_score", "davies_bouldin_index", "calinski_harabasz_index"
        })
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        self.assertTrue(-1 <= metrics["silhouette_score"] <= 1)
        self.assertGreaterEqual(metrics["davies_bouldin_index"], 0)
        self.assertGreater(metrics["calinski_harabasz_index"], 0)

    def test_k_comparison_includes_elbow_and_composite_recommendation(self):
        _, _, _, scaled = fit_kmeans(self.features, n_clusters=2)
        comparison = compare_cluster_counts(scaled, k_values=[2, 3, 4])
        self.assertEqual(list(comparison["k"]), [2, 3, 4])
        for column in [
            "silhouette_score", "davies_bouldin_index", "calinski_harabasz_index",
            "inertia", "elbow_score", "composite_score", "is_recommended",
        ]:
            self.assertIn(column, comparison.columns)
        selected = select_recommended_k(comparison)
        self.assertIn(selected, [2, 3, 4])
        self.assertEqual(int(comparison.loc[comparison["is_recommended"], "k"].iloc[0]), selected)

    def test_metric_mismatched_lengths_raise_error(self):
        _, _, _, scaled = fit_kmeans(self.features, n_clusters=2)
        with self.assertRaises(ValueError):
            evaluate_clustering(scaled, [0, 1])

    def test_comparison_requires_two_valid_candidate_k_values(self):
        _, _, _, scaled = fit_kmeans(self.features, n_clusters=2)
        with self.assertRaises(ValueError):
            compare_cluster_counts(scaled, k_values=[2])

    def test_pca_returns_two_dimensions_and_variance_ratio(self):
        _, _, _, scaled = fit_kmeans(self.features, n_clusters=2)
        embedding, explained = create_pca_embedding(scaled)
        self.assertEqual(embedding.shape, (8, 2))
        self.assertGreater(explained, 0)
        self.assertLessEqual(explained, 1.0 + 1e-9)

    def test_umap_rejects_too_few_rows(self):
        with self.assertRaises(ValueError):
            create_umap_embedding(np.ones((2, 4)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
