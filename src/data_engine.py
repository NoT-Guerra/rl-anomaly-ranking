"""Data engine: cleaning, feature engineering and outlier detection on Uber trips."""

import datetime
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Timezone of the dataset: pickups are converted from UTC to local time so that
# rush hours are not shifted.
TIMEZONE_DATASET = "America/New_York"

# Features shown to the RL agent for each anomaly.
RL_FEATURES = ["score", "freshness", "magnitude", "event_count"]


class UberDataEngine:
    def __init__(self, csv_path: str, n_outliers: int = 300, max_rows: int = 40000):
        """Configure the dataset path and the per-user interaction profiles."""
        print("Initialising data engine...")
        self.csv_path = csv_path
        self.n_outliers = n_outliers
        self.max_rows = max_rows
        self.df = pd.DataFrame()
        self.outliers_df = pd.DataFrame()
        self.scaler = StandardScaler()
        self.user_profiles = {}
        self.user_evaluated = {}

    def load_and_preprocess(self):
        """Load the CSV, clean it and compute the geometric and temporal features."""
        print("Loading dataset...")
        df = pd.read_csv(self.csv_path, nrows=self.max_rows)

        # Remove duplicates and rows without dates or coordinates.
        # dropoff_datetime is optional: the public Kaggle version does not have it.
        df = df.drop_duplicates()
        date_cols = [c for c in ("pickup_datetime", "dropoff_datetime") if c in df.columns]
        df = df.dropna(subset=date_cols)
        df = df.dropna(subset=["pickup_longitude"])

        # Coordinates at (0, 0)
        flag_coord_zero = (
            (df["pickup_latitude"] == 0) & (df["pickup_longitude"] == 0)
        ) | (
            (df["dropoff_latitude"] == 0) & (df["dropoff_longitude"] == 0)
        )

        # Physically impossible coordinates
        flag_coord_invalid = (
            (df["pickup_latitude"] < -90) | (df["pickup_latitude"] > 90)
            | (df["dropoff_latitude"] < -90) | (df["dropoff_latitude"] > 90)
            | (df["pickup_longitude"] < -180) | (df["pickup_longitude"] > 180)
            | (df["dropoff_longitude"] < -180) | (df["dropoff_longitude"] > 180)
        ) & ~flag_coord_zero

        flag_zero_fare = df["fare_amount"] <= 0

        # Drop the rows that cannot be repaired
        df = df[~(flag_coord_zero | flag_zero_fare | flag_coord_invalid)].copy()

        # Impute missing values on the cleaned data
        df["fare_amount"] = df["fare_amount"].fillna(df["fare_amount"].median())
        df["passenger_count"] = df["passenger_count"].fillna(df["passenger_count"].mode()[0])

        print("Computing distances, hours and weekdays...")
        df["pickup_datetime"] = (
            pd.to_datetime(df["pickup_datetime"], errors="coerce", utc=True)
            .dt.tz_convert(TIMEZONE_DATASET)
            .dt.tz_localize(None)
            .dt.floor("s")
        )
        df = df.dropna(subset=["pickup_datetime"])

        df["hour"] = df["pickup_datetime"].dt.hour
        df["day_of_week"] = df["pickup_datetime"].dt.day_of_week

        # Cyclical encoding of hour and weekday
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # Haversine distance (km)
        lat1, lon1, lat2, lon2 = map(np.radians, [
            df["pickup_latitude"], df["pickup_longitude"],
            df["dropoff_latitude"], df["dropoff_longitude"],
        ])
        a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        raw_distance = 6371.0 * (2 * np.arcsin(np.sqrt(a)))

        # Below 100 m the trip is treated as GPS noise or a car that did not move
        df["distance"] = np.where(raw_distance < 0.1, 0.0, raw_distance)

        self.df = df
        return self

    def extract_outliers(self):
        """Run Isolation Forest and pre-compute the RL features (score, freshness, magnitude, event count)."""
        print("Running Isolation Forest...")

        # Split the dataset: trips with zero distance vs. the rest
        mask_dist_zero = self.df["distance"] == 0
        df_zero = self.df[mask_dist_zero].copy()
        df_valid = self.df[~mask_dist_zero].copy()

        # Static rule for cars that did not move: <= $15 is a normal cancellation fee
        df_zero["outlier_label"] = np.where(df_zero["fare_amount"] <= 15, 1, -1)
        df_zero["anomaly_score"] = 0.0
        df_zero["price_per_km"] = 0.0

        # Static rule for very short trips: < 500 m and <= $20 is normal
        mask_short_normal = (df_valid["distance"] < 0.5) & (df_valid["fare_amount"] <= 20)
        df_short_normal = df_valid[mask_short_normal].copy()
        df_short_normal["outlier_label"] = 1
        df_short_normal["anomaly_score"] = 0.0
        df_short_normal["price_per_km"] = df_short_normal["fare_amount"] / (df_short_normal["distance"] + 0.001)

        # Everything else goes to the Isolation Forest
        df_to_analyse = df_valid[~mask_short_normal].copy()
        df_to_analyse["price_per_km"] = df_to_analyse["fare_amount"] / (df_to_analyse["distance"] + 0.001)

        feature_cols = [
            "price_per_km",
            "passenger_count",
            "hour_sin", "hour_cos",
            "day_sin", "day_cos",
        ]
        X = df_to_analyse[feature_cols]

        iso_forest = IsolationForest(contamination=0.005, random_state=42)
        iso_forest.fit(X)
        df_to_analyse["outlier_label"] = iso_forest.predict(X)
        df_to_analyse["anomaly_score"] = iso_forest.decision_function(X)

        # Merge the three groups back together
        self.df = pd.concat([df_zero, df_short_normal, df_to_analyse]).sort_index()

        outliers = self.df[self.df["outlier_label"] == -1].copy()

        print("Computing the features for the neural network...")
        # Expected price per km for each hour of the day
        hourly_stats = self.df.groupby("hour")["price_per_km"].agg(["mean"]).reset_index()
        hourly_stats = hourly_stats.rename(columns={"mean": "expected_price_km"})
        outliers = outliers.merge(hourly_stats, on="hour", how="left")

        # MAGNITUDE: gap between observed and expected price per km
        outliers["magnitude"] = abs(outliers["price_per_km"] - outliers["expected_price_km"])

        # SCORE: inverted Isolation Forest score (higher = more anomalous)
        outliers["score"] = -outliers["anomaly_score"]

        # FRESHNESS: exponential decay with a 30-day time constant
        max_date = outliers["pickup_datetime"].max()
        outliers["days_old"] = (max_date - outliers["pickup_datetime"]).dt.total_seconds() / (60 * 60 * 24)
        outliers["freshness"] = np.exp(-outliers["days_old"] / 30.0)

        print("Pruning duplicates...")
        # Collapse identical trips and count how many times they happened
        subset_cols = ["hour", "day_of_week", "pickup_longitude", "pickup_latitude"]
        counts = outliers.groupby(subset_cols).size().reset_index(name="event_count")
        outliers = outliers.drop_duplicates(subset=subset_cols)
        outliers = outliers.merge(counts, on=subset_cols, how="left")

        print("Classifying anomalies (pattern, temporal, point)...")

        def classify_anomaly(row):
            if row["event_count"] > 1:
                return "PATTERN"
            if row["hour"] < 6 or row["hour"] > 22:
                return "TEMPORAL"
            return "POINT"

        outliers["anomaly_type"] = outliers.apply(classify_anomaly, axis=1)

        # Keep the most anomalous ones, up to the UI limit
        outliers = outliers.sort_values(by="score", ascending=False)
        if len(outliers) > self.n_outliers:
            outliers = outliers.head(self.n_outliers)

        outliers = outliers.reset_index(drop=True)
        self.outliers_df = outliers
        print(f"Extracted {len(self.outliers_df)} unique outliers for ranking.")

        # Standardise the RL features
        self.rl_features = self.scaler.fit_transform(self.outliers_df[RL_FEATURES])
        self.last_analysis_time = datetime.datetime.now().strftime("%H:%M")

        return self

    def get_rl_state_features(self, item_id: int) -> np.ndarray:
        """Return the normalised feature vector of one anomaly."""
        return self.rl_features[item_id]

    def get_interaction_history_features(self, user_id: int) -> np.ndarray:
        """Return the user's preference profile built from past feedback."""
        if user_id not in self.user_profiles:
            return np.zeros(len(RL_FEATURES))  # neutral profile for a new user
        return self.user_profiles[user_id]

    def get_evaluated_items(self, user_id: int) -> list:
        """Return the ids of the anomalies the user has already reviewed."""
        if user_id not in self.user_evaluated:
            self.user_evaluated[user_id] = set()
        return list(self.user_evaluated[user_id])

    def update_interaction_history(self, user_id: int, item_id: int):
        """Add the reviewed anomaly to the user's profile (exponential moving average)."""
        if user_id not in self.user_evaluated:
            self.user_evaluated[user_id] = set()
        self.user_evaluated[user_id].add(item_id)

        item_features = self.get_rl_state_features(item_id)
        if user_id not in self.user_profiles:
            self.user_profiles[user_id] = item_features
        else:
            self.user_profiles[user_id] = 0.9 * self.user_profiles[user_id] + 0.1 * item_features

    def get_anomaly_details(self, item_id: int) -> dict:
        """Return the fields shown on an anomaly card in the dashboard."""
        d = self.outliers_df.iloc[item_id].to_dict()
        d["pickup_datetime"] = d["pickup_datetime"].strftime("%Y-%m-%d %H:%M:%S")
        return d
