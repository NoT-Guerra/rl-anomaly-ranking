# RL Anomaly Ranking

Outlier detection on Uber trips with a **PPO agent that re-ranks the anomalies from user feedback**, served through a Flask dashboard.

The detector finds the trips whose price is out of proportion to the distance. The user marks each anomaly as relevant or not, and every 20 clicks a PPO actor-critic is retrained so that the anomalies this user cares about move to the top.

Built during my curricular internship at ONIT S.p.A. (Sep-Oct 2026, 150 hours) on *self-adaptive data quality*. This is a demonstration prototype on a public dataset with a single simulated user.

![Dashboard with the ranked anomalies](docs/dashboard.png)

**Stack:** Python, pandas, scikit-learn (Isolation Forest), PyTorch (PPO), Flask, HTML/CSS/JS, Docker, pytest, GitHub Actions.

## How it works

```mermaid
flowchart LR
    A[Trips CSV] --> B[Cleaning and features<br/>Haversine, timezone, cyclical time]
    B --> C{Distance}
    C -- "0 km" --> D[Rule: fare > $15 is anomalous]
    C -- "< 500 m, <= $20" --> E[Normal]
    C -- other --> F[Isolation Forest<br/>on price per km]
    D --> G[Outliers]
    F --> G
    G --> H[RL features<br/>score, freshness, magnitude, event count]
    H --> I[PPO actor ranks anomalies]
    I --> J[Dashboard]
    J -- "relevant +1 / not relevant -1" --> K[Replay buffer, 200 samples]
    K -- "every 20 clicks" --> I
```

### 1. Anomaly detection

A high fare alone is not an anomaly: $200 for 100 km is expensive but regular. A trip is anomalous when its **price per km** is out of line with the time of day and the weekday.

- **Cleaning:** drops duplicates, missing dates, (0, 0) and impossible coordinates, fares <= 0. Missing fares are filled with the median, missing passenger counts with the mode.
- **Features:** Haversine distance (below 100 m counts as 0, GPS noise), pickup time converted to `America/New_York`, cyclical encoding of hour and weekday (so 23:00 and 02:00 are close).
- **Masking:** trips are split into three groups. Cars that did not move follow a fixed rule (up to $15 is a normal cancellation fee). Very short cheap trips are normal. Only the rest goes to an Isolation Forest (contamination 0.5%) on price per km, passengers and the cyclical time features.
- **Pruning:** identical trips (same hour, weekday and pickup point) are collapsed and counted.
- **Type:** each anomaly is labelled `PATTERN` (repeated), `TEMPORAL` (night, 23:00-05:59) or `POINT`.

The [notebook](notebooks/uber_outlier_detection.ipynb) shows how the definition evolved: Z-score and IQR on the raw fare flag long, legitimate trips as outliers; the price per km fixes that.

### 2. Ranking features

| Feature | Meaning |
| --- | --- |
| `score` | Isolation Forest anomaly score, inverted (higher = more anomalous) |
| `freshness` | `exp(-days_old / 30)`, recent anomalies weigh more |
| `magnitude` | gap between observed price per km and the hourly average |
| `event_count` | how many identical trips the anomaly groups |

The four features are standardised before reaching the networks.

### 3. PPO agent

- **Actor** (MLP 4-128-64-1): scores each anomaly on its own; a softmax over all anomalies gives the ranking. Anomalies already reviewed are masked out.
- **Critic** (MLP 4-128-64-1): estimates the expected reward from the user profile, an exponential moving average of the features of the anomalies reviewed so far.
- **Training:** clipped surrogate objective (epsilon 0.2), entropy bonus 0.05 to keep exploring, 10 epochs per update, discount 0.99.
- **Cold start:** a heuristic warm-up on 60 simulated interactions rewards recent anomalies with a high score, so the first ranking is not random.
- **Continual learning:** feedback goes to a 200-sample replay buffer; the agent is retrained every 20 clicks. After each update the server logs the share of first-layer weight assigned to each feature, which makes it visible what the network is learning.

### 4. Dashboard

- Ranked anomaly cards with a 1-99 confidence score, observed vs expected price per km and the trip details.
- Filters by text, anomaly type and score range; 40 anomalies per page; ascending/descending order.
- "Yes, confirm anomaly" / "No, not relevant" buttons send the feedback.
- A second page lists the anomalies marked as important, with the score they had when confirmed.

![Anomalies marked as important](docs/important.png)

The screenshots use the synthetic dataset.

## Getting started

Requires Python 3.10+.

```bash
git clone https://github.com/NoT-Guerra/rl-anomaly-ranking.git
cd rl-anomaly-ranking
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Get the data (see [data/README.md](data/README.md)). Either download the public [Uber Fares Dataset](https://www.kaggle.com/datasets/yasserh/uber-fares-dataset) from Kaggle and save it as `data/uber.csv`, or generate a synthetic one:

```bash
python scripts/generate_synthetic_data.py --out data/uber.csv
```

Start the app and open http://127.0.0.1:5000:

```bash
python app.py
```

Startup takes a few seconds (cleaning, Isolation Forest, warm-up). Training logs appear in the terminal.

### With Docker

```bash
docker build -t rl-anomaly-ranking .
docker run -p 5000:5000 rl-anomaly-ranking
```

If `data/uber.csv` is missing at build time, the image generates the synthetic dataset.

### Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `DATA_PATH` | `data/uber.csv` | CSV to analyse |
| `N_OUTLIERS` | `500` | maximum number of anomalies to rank |
| `HOST` / `PORT` | `127.0.0.1` / `5000` | Flask server address |

### Tests and notebook

```bash
pip install pytest ruff
pytest -q
ruff check .

pip install -r requirements-notebook.txt
jupyter notebook notebooks/uber_outlier_detection.ipynb
```

## Project structure

```
app.py                       Flask app: routes, warm-up, feedback loop
src/data_engine.py           cleaning, features, Isolation Forest, user profile
src/ppo_agent.py             actor, critic and PPO update
templates/, static/          dashboard (HTML, CSS, vanilla JS)
notebooks/                   exploratory analysis: Z-score, IQR, Isolation Forest, tests on generated data
scripts/generate_synthetic_data.py
tests/                       pytest suite run by GitHub Actions
data/                        datasets (not versioned)
```

## Towards a production system

At the end of the internship I presented a design for a real deployment. The main points, not implemented in this prototype:

- **Reward signal:** positive for active interactions (opening details, marking as important, adding notes), negative for anomalies ignored or marked not relevant.
- **Risks and countermeasures:** reward hacking (regularisation, constraints on variety), safe exploration (minimum confidence for the top positions, dedicated exploration slots), noisy feedback (weighting by response time and consistency), catastrophic forgetting (buffer of historical and rare samples), cold start (domain heuristics and guided labelling of the first K anomalies), blindness to new threats (reserved slots for never-seen anomalies).
- **Release process:** retraining every two weeks or after a feedback threshold, offline backtesting with NDCG (release blocked if worse than the current model), shadow testing in production, rollback window of 48 hours.
- **Feedback from free text:** an NLP layer that turns user notes into structured preference signals.

## Limitations

- One simulated user, and the feedback was given by me: the prototype shows the approach is feasible, not that it improves results for real users.
- State (feedback, profile, important anomalies) lives in memory and is lost when the server restarts.
- The "Add a note" button is a placeholder.

## License

[MIT](LICENSE)
