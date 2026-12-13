from __future__ import annotations

import numpy as np

from ppo import PPONetwork, compute_gradients


class MAPPOActors:
    def __init__(self, observation_dim, action_dim, hidden_dim, seed):
        self.actor_a = PPONetwork(
            observation_dim,
            action_dim,
            hidden_dim,
            seed,
        )
        self.actor_b = PPONetwork(
            observation_dim,
            action_dim,
            hidden_dim,
            seed + 1,
        )

    def sample(self, obs_a, obs_b):
        action_a, log_prob_a, _ = self.actor_a.sample(obs_a)
        action_b, log_prob_b, _ = self.actor_b.sample(obs_b)
        return action_a, action_b, log_prob_a, log_prob_b, 0.0


class MAPPOCritic:
    def __init__(self, observation_dim, hidden_dim, seed):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, 0.1, (observation_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.wv = rng.normal(0.0, 0.1, (hidden_dim, 1))
        self.bv = np.zeros(1)

    def value(self, obs_a, obs_b):
        combined = np.concatenate([obs_a, obs_b])
        z = combined @ self.w1 + self.b1
        h = np.tanh(z)
        value = float((h @ self.wv + self.bv)[0])
        return np.asarray(value, dtype=np.float32)


class MAPPOUpdate:
    def __init__(self, actors, critic, lr, clip):
        self.actors = actors
        self.critic = critic
        self.lr = lr
        self.clip = clip
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0
        self.m = {}
        self.v = {}

    def _policy_loss(self, network, obs, action, old_log_prob, advantage):
        mu, log_std, _ = network.forward(obs)
        std = np.exp(log_std)
        raw = np.arctanh(np.clip(action / 4.0, -0.999, 0.999))
        log_prob = (
            -0.5 * np.sum(((raw - mu) / std) ** 2, axis=1)
            - np.sum(log_std)
            - 0.5 * mu.shape[1] * np.log(2 * np.pi)
            - np.sum(np.log(1.0 - np.tanh(raw) ** 2 + 1e-6), axis=1)
        )
        ratio = np.exp(log_prob - old_log_prob)
        clipped = np.clip(ratio, 1.0 - self.clip, 1.0 + self.clip)
        return -np.mean(np.minimum(ratio * advantage, clipped * advantage))

    def _adam_step(self, name, parameter, gradient):
        if name not in self.m:
            self.m[name] = np.zeros_like(parameter)
            self.v[name] = np.zeros_like(parameter)
        self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * gradient
        self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * gradient**2
        m_hat = self.m[name] / (1.0 - self.beta1**self.t)
        v_hat = self.v[name] / (1.0 - self.beta2**self.t)
        parameter -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)

    def update(self, batch):
        self.t += 1
        obs_a = batch["obs_a"]
        obs_b = batch["obs_b"]
        action_a = batch["action_a"]
        action_b = batch["action_b"]
        old_log_prob_a = batch["old_log_prob_a"]
        old_log_prob_b = batch["old_log_prob_b"]
        advantage = batch["advantage"]
        returns = batch["returns"]

        grad_a = compute_gradients(
            self.actors.actor_a,
            obs_a,
            action_a,
            old_log_prob_a,
            advantage,
            returns,
            clip=self.clip,
            entropy_coef=0.01,
        )
        grad_b = compute_gradients(
            self.actors.actor_b,
            obs_b,
            action_b,
            old_log_prob_b,
            advantage,
            returns,
            clip=self.clip,
            entropy_coef=0.01,
        )
        for actor_name, actor in (("a", self.actors.actor_a), ("b", self.actors.actor_b)):
            for weight_name in ("w1", "b1", "w2", "b2", "log_std"):
                parameter = getattr(actor, weight_name)
                gradient = (grad_a if actor_name == "a" else grad_b)[weight_name]
                self._adam_step(f"actor_{actor_name}_{weight_name}", parameter, gradient)

        combined = np.concatenate([obs_a, obs_b], axis=1)
        z = combined @ self.critic.w1 + self.critic.b1
        h = np.tanh(z)
        value = (h @ self.critic.wv + self.critic.bv)[:, 0]
        count = obs_a.shape[0]
        dv = (value - returns) / count
        grad_wv = h.T @ dv[:, None]
        grad_bv = np.array([np.sum(dv)])
        dh = dv[:, None] @ self.critic.wv.T
        dz = dh * (1.0 - h * h)
        grad_w1 = combined.T @ dz
        grad_b1 = np.sum(dz, axis=0)

        self._adam_step("critic_w1", self.critic.w1, grad_w1)
        self._adam_step("critic_b1", self.critic.b1, grad_b1)
        self._adam_step("critic_wv", self.critic.wv, grad_wv)
        self._adam_step("critic_bv", self.critic.bv, grad_bv)

        policy_loss = float(
            self._policy_loss(self.actors.actor_a, obs_a, action_a, old_log_prob_a, advantage)
            + self._policy_loss(self.actors.actor_b, obs_b, action_b, old_log_prob_b, advantage)
        ) / 2.0
        value_loss = float(np.mean((returns - value) ** 2))
        return {"policy_loss": policy_loss, "value_loss": value_loss}


def save_mappo(actors, critic, path):
    np.savez(
        path,
        actor_a_w1=actors.actor_a.w1,
        actor_a_b1=actors.actor_a.b1,
        actor_a_w2=actors.actor_a.w2,
        actor_a_b2=actors.actor_a.b2,
        actor_a_wv=actors.actor_a.wv,
        actor_a_bv=actors.actor_a.bv,
        actor_a_log_std=actors.actor_a.log_std,
        actor_b_w1=actors.actor_b.w1,
        actor_b_b1=actors.actor_b.b1,
        actor_b_w2=actors.actor_b.w2,
        actor_b_b2=actors.actor_b.b2,
        actor_b_wv=actors.actor_b.wv,
        actor_b_bv=actors.actor_b.bv,
        actor_b_log_std=actors.actor_b.log_std,
        critic_w1=critic.w1,
        critic_b1=critic.b1,
        critic_wv=critic.wv,
        critic_bv=critic.bv,
    )


def load_mappo(actors, critic, path):
    data = np.load(path)
    for prefix, actor in (("actor_a", actors.actor_a), ("actor_b", actors.actor_b)):
        actor.w1 = data[f"{prefix}_w1"]
        actor.b1 = data[f"{prefix}_b1"]
        actor.w2 = data[f"{prefix}_w2"]
        actor.b2 = data[f"{prefix}_b2"]
        actor.wv = data[f"{prefix}_wv"]
        actor.bv = data[f"{prefix}_bv"]
        actor.log_std = data[f"{prefix}_log_std"]
    critic.w1 = data["critic_w1"]
    critic.b1 = data["critic_b1"]
    critic.wv = data["critic_wv"]
    critic.bv = data["critic_bv"]
