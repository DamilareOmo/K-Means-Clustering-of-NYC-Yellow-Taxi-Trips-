# Module 4 Assignment: K-Means Clustering of NYC Yellow Taxi Trips
# Author: Sodiq Omoniyi
# Date: December 2026

A Python application that applies K-Means clustering to the January 2024 NYC TLC Yellow Taxi Trip Records. The project includes data preparation, exploratory analysis, K-Means++ initialisation, evidence-led comparison of candidate cluster counts, three internal validation metrics, cluster profiling, and PCA/UMAP visualisations.

## 1. Project objective

The objective is to identify groups of taxi trips with similar characteristics using four numerical features:

- Trip distance (miles)
- Trip duration (minutes), engineered from pickup and drop-off timestamps
- Passenger count
- Fare amount (USD)

The analysis is intended to demonstrate an end-to-end unsupervised machine-learning workflow. Cluster IDs are arbitrary labels and must be interpreted using the profile statistics, not as rankings.

## 2. Dataset and source

**Dataset:** NYC TLC Yellow Taxi Trip Records, January 2024 (Parquet).

- AWS Registry of Open Data: <https://registry.opendata.aws/nyc-tlc-trip-records-pds/>
- TLC trip record documentation: <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>
- January 2024 Parquet file: <https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet>

The script downloads the public Parquet file on the first run and stores it under `data/`. The raw data is not included in the Git repository because it is large and can be downloaded by the application.

## 3. Repository structure

```text
Module_4_Assignment_K-Means Python Application_Sodiq_Omoniyi/
├── kmeans_taxi_sodiq_omoniyi.py
├── requirements.txt
├── README.md
├── AI_Disclosure_Form_Notes.txt
├── tests/
│   └── test_kmeans_taxi.py
├── test_status.txt
├── data/                         # downloaded locally; excluded from Git
└── outputs/                      # generated locally; excluded from Git

## 4. Requirements

- Python 3.11 or later recommended
- Internet connection for the initial dataset download
- PyCharm, VS Code, or another Python IDE (PyCharm instructions are below)

Install dependencies in the same Python environment used to run the script:

```bash
python -m pip install -r requirements.txt
```
## 5. Run in PyCharm (macOS OR Windows)

1. Extract the project folder and open it in PyCharm.
2. Select the intended project interpreter under **PyCharm → Settings → Project → Python Interpreter**.
3. Open the PyCharm Terminal and confirm the interpreter:

   ```bash
   python -c "import sys; print(sys.executable)"
   ```

4. Install project dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Run the application with automatic K recommendation:

   ```bash
   python kmeans_taxi_sodiq_omoniyi.py
   ```

The first run downloads the January 2024 Parquet file. The default sample limit is 100,000 rows to keep memory use manageable on a personal computer.

## 6. Command-line options

Automatic K selection is the default. You can also manually override the final K after reviewing the candidate comparison:

```bash
python kmeans_taxi_sodiq_omoniyi.py --clusters auto --max-rows 50000
python kmeans_taxi_sodiq_omoniyi.py --clusters 5 --max-rows 100000
```

Optional file locations:

```bash
python kmeans_taxi_sodiq_omoniyi.py --data data/yellow_tripdata_2024-01.parquet --output outputs
```

`--clusters auto` fits the final model using the recommended K. A numeric value such as `--clusters 5` forces that K; the application still reports the multi-criteria recommendation so the manual choice can be compared against it.

## 7. Methodology and decision justifications

### 7.1 Data preparation

The application reads only the required source columns, parses pickup/drop-off timestamps, derives trip duration in minutes, converts numerical fields, and removes rows with missing or implausible feature values.

The current project uses these inclusive screening limits:

| Feature | Retained range | Rationale |
|---|---:|---|
| Trip distance | 0.1–100 miles | Excludes zero/negative and exceptionally long trips for this monthly sample |
| Trip duration | 1–180 minutes | Excludes non-positive and unusually long recorded durations |
| Passenger count | 1–6 | Restricts the analysis to plausible passenger counts in the selected feature set |
| Fare amount | USD 1–500 | Excludes non-positive and unusually high base fares |

These are project specific data quality assumptions, not definitions of what constitutes a valid taxi trip in general. They may well exclude some legitimate odd trips. The `data_quality_report.txt` contain the row counts and the screening rules. The application also report IQR based outlier flags on the observations that have passed the screening. These outlier flags are not automatically removed as being erroneous simply because they are statistically extreme.

### 7.2 Exploratory data analysis

The application exports descriptive statistics, a feature correlation matrix and feature distribution plots. These are all useful for looking at the scales, skewness, spread and relationships prior to interpreting the clusters.

### 7.3 Scaling and K-Means++

`StandardScaler` standardise the four features as K-Means is based on distance and the input variables use different units and ranges. Without scaling the data, the variables with the larger numerical values will dominate the distance calculation.

The model explicitly has `init="k-means++"`. K-means++ is a method of initial centroid selection which is spread aware and so helps to avoid the problem of poor initialisation. It also has `n_init=10` which will run 10 different initialisations and take the best one; `random_state=42` supports reproducibility.

### 7.4 Selecting the number of clusters

Candidate values K=2 through K=8 are fitted and compared using:

- **Inertia / Elbow Method:** lower inertia is expected as K increases. The elbow plot helps identify where the reduction begins to show diminishing returns.
- **Silhouette Score:** higher values generally indicate better within-cluster cohesion and between-cluster separation; the theoretical range is -1 to +1.
- **Davies-Bouldin Index:** lower values generally indicate more compact and separated clusters; zero is the lower bound.
- **Calinski-Harabasz Index:** higher values generally indicate stronger separation relative to within-cluster dispersion.

For a transparent screening recommendation, the application converts the metric directions and elbow strength into percentile ranks and averages those ranks. The highest composite score is recommended, with Silhouette used as a tie-breaker. This ranking is a project-level heuristic, not a standard universal optimisation formula. The report should still explain whether the recommendation is supported by the elbow curve and whether the resulting cluster profiles are distinct and useful.

**Justifying a change in K:** increase K only when the additional groups reveal meaningfully different trip patterns and improve the evaluation evidence; decrease K when clusters are redundant, very small, unstable, or difficult to distinguish in business terms. More clusters always reduce or maintain inertia, so inertia alone is not sufficient to justify increasing K.

### 7.5 Final model and cluster interpretation

The final K-Means model uses the recommended K unless a manual override is supplied. Cluster profiles report counts, means and medians for the four features. Describe clusters using those observed profiles; do not assign labels such as “short”, “long”, or “premium” until the actual output supports the description.

### 7.6 PCA and UMAP visualisation

PCA and UMAP both project the standardised four-dimensional feature space into two dimensions for visual exploration. PCA is a linear projection and reports the variance explained by its first two components. UMAP is a nonlinear manifold-learning method that can reveal local neighbourhood structure.

Both projections use the same reproducible subset of up to 10,000 records. Their two-dimensional layouts can distort distances and should not be used as the basis for calculating Silhouette, Davies-Bouldin, or Calinski-Harabasz scores. Those metrics are calculated in the original standardised four-feature space.

## 8. Generated outputs

| Output | Description |
|---|---|
| `clustered_taxi_trips.csv` | Row-level records with assigned cluster IDs |
| `cluster_profiles.csv` | Cluster sizes and feature means/medians |
| `clustering_evaluation_metrics.csv` | Three validation metrics for the final model |
| `k_comparison_metrics.csv` | Candidate K scores, inertia, elbow score, composite rank and recommendation |
| `elbow_method.png` | Inertia by K with recommended K marked |
| `metric_comparison.png` | Three validation metrics compared across K |
| `cluster_visualisation.png` | Trip distance versus duration, coloured by cluster |
| `feature_descriptive_statistics.csv` | Descriptive statistics for selected features |
| `feature_correlation_matrix.csv` | Pairwise feature correlations |
| `feature_distributions.png` | Feature histograms |
| `data_quality_report.txt` | Rows retained/excluded, thresholds and IQR flags |
| `pca_cluster_visualisation.png` | PCA 2D projection, coloured by cluster |
| `pca_coordinates.csv` | PCA coordinates and cluster labels |
| `umap_cluster_visualisation.png` | UMAP 2D projection, coloured by cluster |
| `umap_coordinates.csv` | UMAP coordinates and cluster labels |
| `run_summary.txt` | Final K, recommendation, metrics, profiles and runtime |
| `k_selection_justification.txt` | Plain-language explanation of the recommended K, metric directions, selection heuristic and how to justify a manual override |

## 9. Testing

Run:

```bash
python -m unittest discover -s tests -v
```

The tests cover feature engineering, invalid-record removal, missing columns, empty cleaned data, K-Means++ configuration, invalid K (including K equal to the number of observations), metric ranges, candidate-K recommendation, invalid candidate ranges, mismatched metric inputs, PCA output shape, and UMAP input validation. The UMAP test checks input validation without running the full embedding, so it does not replace an end-to-end UMAP execution.

## 10. Limitations and responsible use

- The analysis uses one month of records and a reproducible sample; results may not generalise to other months, seasons, or the full taxi population.
- The selected features and cleaning thresholds influence the clusters. Alternative features or thresholds may produce different results.
- K-Means favours roughly compact, distance-based groups and may be affected by skewness, correlated variables, and outliers.
- Internal validation indices are heuristics and can disagree. The composite recommendation should be interpreted with the plots and cluster profiles.
- PCA and UMAP are visual aids, not proof of cluster validity.
- TLC trip records may contain reporting errors or inaccuracies. Do not use these exploratory clusters to make decisions about identifiable individual passengers or drivers.

## 11. References

Amazon Web Services. (n.d.). NYC taxi and limousine commission (TLC) trip record data. Registry of Open Data on AWS. https://registry.opendata.aws/nyc-tlc-trip-records-pds/ 

Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. In Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete Algorithms (pp. 1027–1035). Society for Industrial and Applied Mathematics. 

Calinski, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. Communications in Statistics, 3(1), 1–27. https://doi.org/10.1080/03610927408827101 

Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-1(2), 224–227. https://doi.org/10.1109/TPAMI.1979.4766909 

McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform manifold approximation and projection for dimension reduction. arXiv. https://doi.org/10.48550/arXiv.1802.03426 

NYC Taxi and Limousine Commission. (n.d.). TLC trip record data. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page 

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830. 

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7 

Tukey, J. W. (1977). Exploratory data analysis. Addison-Wesley. 
