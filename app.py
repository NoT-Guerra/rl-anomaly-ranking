"""Flask dashboard: anomalies ranked by a PPO agent that learns from user feedback."""

import os
import random

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from torch.distributions import Categorical

from src.data_engine import RL_FEATURES, UberDataEngine
from src.ppo_agent import UberPPO

DATA_PATH = os.environ.get("DATA_PATH", "data/uber.csv")
N_OUTLIERS = int(os.environ.get("N_OUTLIERS", "500"))
UPDATE_FREQUENCY = 20  # retrain every 20 feedback clicks
MAX_MEMORY = 200       # replay buffer size: the last 200 decisions are kept
USER_ID = 0            # single demo user

app = Flask(__name__)

engine = UberDataEngine(DATA_PATH, n_outliers=N_OUTLIERS)
engine.load_and_preprocess().extract_outliers()

state_dim = len(RL_FEATURES)    # critic input: user profile
feature_dim = len(RL_FEATURES)  # actor input: anomaly features
agent = UberPPO(feature_dim=feature_dim, state_dim=state_dim)


def heuristic_warm_up(ppo_agent, data_engine, n_samples=60):
    """Pre-train the agent on a simple heuristic so the first ranking is not random.

    Reward +1 when the anomaly is recent (freshness > 0.5) and its original
    score is relevant (> 0.05), -1 otherwise.
    """
    print("\nStarting warm-up")
    mem = {"states": [], "actions": [], "log_probs": [], "rewards": []}

    n_samples = min(n_samples, len(data_engine.outliers_df))
    sample_indices = random.sample(range(len(data_engine.outliers_df)), n_samples)

    for idx in sample_indices:
        state = data_engine.get_rl_state_features(idx)
        original_score = data_engine.outliers_df.iloc[idx]["score"]
        freshness = data_engine.outliers_df.iloc[idx]["freshness"]
        reward = 1 if (freshness > 0.5 and original_score > 0.05) else -1

        features_tensor = torch.FloatTensor(data_engine.rl_features)
        logits = ppo_agent.actor(features_tensor)
        dist = Categorical(logits=logits)
        action = dist.sample()

        mem["states"].append(state)
        mem["actions"].append(action.item())
        mem["log_probs"].append(dist.log_prob(action).item())
        mem["rewards"].append(reward)

    ppo_agent.update(mem, data_engine.rl_features)
    print("Warm-up done: initial weights point to a first ranking\n")


heuristic_warm_up(agent, engine)

memory = {"states": [], "actions": [], "log_probs": [], "rewards": []}
feedback_counter = 0
important_anomalies_list = []  # anomalies with positive feedback (+1)


@app.route("/")
def index():
    """Main dashboard."""
    return render_template("index.html")


@app.route("/get_anomalies", methods=["GET"])
def get_anomalies():
    """Return the anomalies still to review, ranked by the actor network."""
    state = engine.get_interaction_history_features(USER_ID)
    evaluated_items = engine.get_evaluated_items(USER_ID)

    action_dim = len(engine.rl_features)
    top_k = action_dim - len(evaluated_items)
    if top_k <= 0:
        return jsonify({"data": []})

    top_indices, top_probs = agent.get_ranking(engine.rl_features, evaluated_items, top_k=top_k)
    flat_indices = np.array(top_indices).flatten().tolist()
    flat_probs = np.array(top_probs).flatten().tolist()
    max_prob = flat_probs[0] if len(flat_probs) > 0 else 1.0

    with torch.no_grad():
        features_tensor = torch.FloatTensor(engine.rl_features)
        logits = agent.actor(features_tensor, evaluated_items)
        dist = Categorical(logits=logits)

    results = []
    for rank, (item_id, prob) in enumerate(zip(flat_indices, flat_probs)):
        anomaly_data = engine.get_anomaly_details(item_id)
        anomaly_data["item_id"] = item_id
        anomaly_data["rl_action"] = item_id
        anomaly_data["rl_log_prob"] = dist.log_prob(torch.tensor(item_id)).item()
        anomaly_data["state_features"] = state.tolist()
        anomaly_data["rank"] = rank + 1

        # Ranking score normalised to 1-99
        ranking_score = int((prob / max_prob) * 99) if max_prob > 0 else 0
        anomaly_data["rl_ranking_score"] = max(1, ranking_score)
        results.append(anomaly_data)

    return jsonify({
        "data": results,
        "stats": {
            "remaining": top_k,
            "feedback_count": len(evaluated_items),
            "last_analysis_time": getattr(engine, "last_analysis_time", "N/A"),
        },
    })


@app.route("/submit_feedback", methods=["POST"])
def submit_feedback():
    """Store one piece of feedback and retrain the agent every UPDATE_FREQUENCY clicks."""
    global feedback_counter

    data = request.json
    item_id = int(data["item_id"])
    feedback_value = int(data["feedback"])

    memory["states"].append(data["state_features"])
    memory["actions"].append(data["rl_action"])
    memory["log_probs"].append(data["rl_log_prob"])
    memory["rewards"].append(feedback_value)

    if len(memory["rewards"]) > MAX_MEMORY:
        for values in memory.values():
            values.pop(0)

    if feedback_value == 1:
        anomaly_data = engine.get_anomaly_details(item_id)
        anomaly_data["rl_ranking_score"] = data.get("rl_ranking_score", "N/A")
        if not any(a["pickup_datetime"] == anomaly_data["pickup_datetime"] for a in important_anomalies_list):
            important_anomalies_list.append(anomaly_data)

    engine.update_interaction_history(USER_ID, item_id)

    msg = "Feedback saved."
    feedback_counter += 1

    if feedback_counter >= UPDATE_FREQUENCY:
        print(f"{UPDATE_FREQUENCY} new feedback received. PPO update on {len(memory['rewards'])} samples...")
        a_loss, c_loss = agent.update(memory, engine.rl_features)
        print(f"Update done. Actor loss: {a_loss:.4f}, critic loss: {c_loss:.4f}")

        # Share of the first-layer weights for each input feature
        with torch.no_grad():
            weights = agent.actor.network[0].weight.abs().mean(dim=0).numpy()
            total = weights.sum()
            if total > 0:
                importance = (weights / total) * 100
                print("\nNetwork weights by feature")
                for name, value in zip(RL_FEATURES, importance):
                    print(f"  {name.upper():<12} {value:.1f}%")
                print(flush=True)

        feedback_counter = 0
        msg += " Network retrained."

    return jsonify({"status": "success", "message": msg})


@app.route("/important")
def important_page():
    """Page with the anomalies marked as important."""
    return render_template("important.html")


@app.route("/get_important_anomalies", methods=["GET"])
def get_important_anomalies():
    """Return the anomalies marked as important (+1) during this session."""
    return jsonify({"data": important_anomalies_list})


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"Starting Flask server on http://{host}:{port}")
    app.run(debug=False, host=host, port=port)
