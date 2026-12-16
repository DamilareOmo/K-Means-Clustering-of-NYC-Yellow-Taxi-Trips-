# Module 4 Assignment: K-Means Clustering of NYC Yellow Taxi Trips
# Author: Sodiq Omoniyi
# Date: December 2026

A reproducible Python application that applies K-Means clustering to the January 2024 NYC TLC Yellow Taxi Trip Records. The project includes data preparation, exploratory analysis, K-Means++ initialisation, evidence-led comparison of candidate cluster counts, three internal validation metrics, cluster profiling, and PCA/UMAP visualisations.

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
module4-kmeans-taxi/
├── kmeans_taxi_sodiq_omoniyi.py
├── requirements.txt
├── README.md
├── .gitignore
├── tests/
│   └── test_kmeans_taxi.py
├── data/                         # downloaded locally; excluded from Git
└── outputs/                      # generated locally; excluded from Git
