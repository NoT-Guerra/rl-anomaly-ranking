"""PPO actor-critic agent that ranks anomalies from human feedback."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.distributions import Categorical

# Fixed seeds so that network initialisation and PPO exploration are reproducible
# every time the server starts.
torch.manual_seed(42)
np.random.seed(42)


class Actor(nn.Module):
    """Scores each anomaly from its 4 features (score, freshness, magnitude, event count)."""

    def __init__(self, feature_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),  # one logit per anomaly
        )

    def forward(self, item_features, evaluated_items=None):
        """Return one logit per anomaly, masking the ones already reviewed."""
        logits = self.network(item_features).squeeze(-1)

        if evaluated_items is not None and len(evaluated_items) > 0:
            mask = torch.zeros_like(logits)
            mask[evaluated_items] = -1e9
            logits = logits + mask

        return logits


class Critic(nn.Module):
    """Estimates the expected reward from the user's preference profile."""

    def __init__(self, state_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),  # expected return
        )

    def forward(self, state):
        return self.network(state)


class UberPPO:
    """Actor and critic trained with Proximal Policy Optimization."""

    def __init__(self, feature_dim, state_dim, lr=0.0003, gamma=0.99, epsilon=0.2, entropy_coef=0.05):
        self.actor = Actor(feature_dim)
        self.critic = Critic(state_dim)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        self.gamma = gamma                # discount factor
        self.epsilon = epsilon            # PPO clipping range (20%)
        self.entropy_coef = entropy_coef  # entropy bonus that keeps the agent exploring

    def get_ranking(self, item_features, evaluated_items, top_k=5):
        """Return the top-k anomalies and their probabilities under the current policy."""
        features_tensor = torch.FloatTensor(item_features)
        with torch.no_grad():
            logits = self.actor(features_tensor, evaluated_items)
            action_probs = F.softmax(logits, dim=-1).squeeze()

        top_probs, top_indices = torch.topk(action_probs, min(top_k, len(action_probs)))
        return top_indices.tolist(), top_probs.tolist()

    def update(self, memory, item_features, k_epochs=10):
        """Run one PPO update on the feedback collected so far."""
        features_tensor = torch.FloatTensor(item_features)
        states = torch.FloatTensor(np.array(memory["states"]))
        actions = torch.LongTensor(memory["actions"])
        old_log_probs = torch.FloatTensor(memory["log_probs"])
        rewards = torch.FloatTensor(memory["rewards"])

        # Discounted returns
        returns = []
        discounted_reward = 0
        for reward in reversed(rewards):
            discounted_reward = reward + (self.gamma * discounted_reward)
            returns.insert(0, discounted_reward)
        returns = torch.FloatTensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        for _ in range(k_epochs):
            values = self.critic(states).squeeze()

            logits = self.actor(features_tensor)
            dist = Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy()

            # Clipped surrogate objective
            ratio = torch.exp(new_log_probs - old_log_probs)
            advantage = returns - values.detach()
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantage

            # Take the pessimistic estimate and subtract the entropy bonus
            actor_loss = -torch.min(surr1, surr2).mean() - (self.entropy_coef * entropy)
            critic_loss = nn.MSELoss()(values, returns)

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

        return actor_loss.item(), critic_loss.item()
