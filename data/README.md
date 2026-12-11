# Data

The CSV files are not committed. Use one of these:

**Public Uber fares dataset (Kaggle).** Download it from
[kaggle.com/datasets/yasserh/uber-fares-dataset](https://www.kaggle.com/datasets/yasserh/uber-fares-dataset)
and save it as `data/uber.csv`. The app reads the first 40,000 rows.

**Synthetic data.** No download needed:

```bash
python scripts/generate_synthetic_data.py --out data/uber.csv
```

It writes 20,000 trips in Manhattan with the same columns, plus injected anomalies
(overpriced trips, charges on cars that never moved, invalid coordinates, negative fares).

Expected columns: `pickup_datetime`, `fare_amount`, `pickup_longitude`, `pickup_latitude`,
`dropoff_longitude`, `dropoff_latitude`, `passenger_count`. Extra columns are ignored.
