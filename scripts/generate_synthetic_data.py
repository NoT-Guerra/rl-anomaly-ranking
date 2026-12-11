"""Generate a synthetic Uber-like trips dataset with injected anomalies.

The output has the same columns as the public Uber fares dataset, so the app
can run without downloading anything:

    python scripts/generate_synthetic_data.py --rows 20000 --out data/synthetic_uber.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Rough bounding box of Manhattan and nearby boroughs
LAT_RANGE = (40.70, 40.82)
LON_RANGE = (-74.02, -73.93)


def generate(rows: int, seed: int = 42, anomaly_share: float = 0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Pickup times over two years, more trips at rush hours
    start = pd.Timestamp("2014-01-01", tz="UTC")
    seconds = rng.integers(0, 2 * 365 * 24 * 3600, rows)
    pickup = start + pd.to_timedelta(seconds, unit="s")

    pick_lat = rng.uniform(*LAT_RANGE, rows)
    pick_lon = rng.uniform(*LON_RANGE, rows)
    # Trip length in km, log-normal (most trips are short)
    trip_km = np.clip(rng.lognormal(mean=1.0, sigma=0.6, size=rows), 0.2, 40)
    bearing = rng.uniform(0, 2 * np.pi, rows)
    drop_lat = pick_lat + (trip_km / 111.0) * np.cos(bearing)
    drop_lon = pick_lon + (trip_km / (111.0 * np.cos(np.radians(40.75)))) * np.sin(bearing)

    # Fare: base + per km + noise, with a night surcharge
    hour = pickup.tz_convert("America/New_York").hour
    night = ((hour < 6) | (hour > 22)).astype(float)
    fare = 2.5 + 1.56 * trip_km * 1.3 + night * 0.5 + rng.normal(0, 1.0, rows)
    fare = np.round(np.clip(fare, 2.5, None), 2)

    passengers = rng.choice([1, 1, 1, 1, 2, 2, 3, 4, 5, 6], rows).astype(float)

    df = pd.DataFrame({
        "key": np.arange(rows),
        "pickup_datetime": pickup.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "fare_amount": fare,
        "dropoff_datetime": pickup.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "pickup_longitude": pick_lon,
        "pickup_latitude": pick_lat,
        "dropoff_longitude": drop_lon,
        "dropoff_latitude": drop_lat,
        "passenger_count": passengers,
    })

    # Injected anomalies
    n_anom = int(rows * anomaly_share)
    idx = rng.choice(rows, n_anom * 3, replace=False)
    overpriced, standing, errors = np.split(idx, 3)
    # 1) Fare far too high for the distance
    df.loc[overpriced, "fare_amount"] = np.round(df.loc[overpriced, "fare_amount"] * rng.uniform(4, 10, len(overpriced)), 2)
    # 2) Car that did not move but charged a lot
    df.loc[standing, ["dropoff_latitude", "dropoff_longitude"]] = df.loc[standing, ["pickup_latitude", "pickup_longitude"]].values
    df.loc[standing, "fare_amount"] = np.round(rng.uniform(20, 120, len(standing)), 2)
    # 3) Data-entry errors the cleaning step must remove
    third = len(errors) // 3
    df.loc[errors[:third], ["pickup_latitude", "pickup_longitude"]] = 0.0
    df.loc[errors[third:2 * third], "fare_amount"] = -5.0
    df.loc[errors[2 * third:], "passenger_count"] = np.nan

    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic_uber.csv"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = generate(args.rows, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
