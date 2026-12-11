import numpy as np
import pytest

from scripts.generate_synthetic_data import generate
from src.data_engine import RL_FEATURES, UberDataEngine
from src.ppo_agent import UberPPO


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "uber.csv"
    generate(rows=5000, seed=0).to_csv(path, index=False)
    return UberDataEngine(str(path), n_outliers=100).load_and_preprocess().extract_outliers()


def test_cleaning_removes_invalid_rows(engine):
    df = engine.df
    assert (df["fare_amount"] > 0).all()
    assert not ((df["pickup_latitude"] == 0) & (df["pickup_longitude"] == 0)).any()
    assert df["passenger_count"].notna().all()


def test_outliers_and_features(engine):
    assert 0 < len(engine.outliers_df) <= 100
    assert engine.rl_features.shape == (len(engine.outliers_df), len(RL_FEATURES))
    assert set(engine.outliers_df["anomaly_type"]) <= {"PATTERN", "TEMPORAL", "POINT"}


def test_ranking_skips_reviewed_items(engine):
    agent = UberPPO(feature_dim=len(RL_FEATURES), state_dim=len(RL_FEATURES))
    reviewed = [0, 1, 2]
    top_k = len(engine.rl_features) - len(reviewed)
    indices, probs = agent.get_ranking(engine.rl_features, reviewed, top_k=top_k)
    assert not set(indices) & set(reviewed)
    assert probs == sorted(probs, reverse=True)


def test_ppo_update_changes_weights(engine):
    agent = UberPPO(feature_dim=len(RL_FEATURES), state_dim=len(RL_FEATURES))
    before = agent.actor.network[0].weight.detach().clone()
    n = 20
    memory = {
        "states": [np.zeros(len(RL_FEATURES)) for _ in range(n)],
        "actions": list(range(n)),
        "log_probs": [-np.log(len(engine.rl_features))] * n,
        "rewards": [1 if i % 2 else -1 for i in range(n)],
    }
    actor_loss, critic_loss = agent.update(memory, engine.rl_features)
    assert np.isfinite(actor_loss) and np.isfinite(critic_loss)
    assert not agent.actor.network[0].weight.detach().equal(before)
