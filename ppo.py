from __future__ import annotations

import numpy as np


class PPONetwork:
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dim: int,
        seed: int,
    ):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, 0.1, (observation_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.w2 = rng.normal(0.0, 0.1, (hidden_dim, action_dim))
        self.b2 = np.zeros(action_dim)
        self.wv = rng.normal(0.0, 0.1, (hidden_dim, 1))
        self.bv = np.zeros(1)
        self.log_std = np.full(action_dim, -0.5)

    def forward(self, obs: np.ndarray):
        z = obs @ self.w1 + self.b1
        h = np.tanh(z)
        mu = h @ self.w2 + self.b2
        value = h @ self.wv + self.bv
        if value.ndim == 2:
            value = value[:, 0]
        elif value.size == 1:
            value = float(value[0])
        return mu, self.log_std, value

    def sample(self, obs: np.ndarray):
        mu, log_std, value = self.forward(obs)
        std = np.exp(log_std)
        raw = mu + std * np.random.default_rng().normal(size=mu.shape)
        action = 4.0 * np.tanh(raw)
        log_prob = float(
            -0.5 * np.sum(((raw - mu) / std) ** 2)
            - np.sum(log_std)
            - 0.5 * mu.size * np.log(2 * np.pi)
            - np.sum(np.log(1.0 - np.tanh(raw) ** 2 + 1e-6))
        )
        return action, log_prob, value


def compute_gae(rewards, values, dones, gamma, lam):
    advantages = np.zeros_like(rewards, dtype=np.float32)
    gae = 0.0
    next_value = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        delta = (
            rewards[t]
            + gamma * next_value * (1.0 - float(dones[t]))
            - values[t]
        )
        gae = delta + gamma * lam * (1.0 - float(dones[t])) * gae
        advantages[t] = gae
        next_value = values[t]
    returns = advantages + values
    return advantages, returns


def loss_value(
    network,
    obs,
    action,
    old_log_prob,
    advantage,
    returns,
    clip=0.2,
    entropy_coef=0.01,
):
    mu, log_std, values = network.forward(obs)
    std = np.exp(log_std)
    raw = np.arctanh(np.clip(action / 4.0, -0.999, 0.999))
    log_prob = (
        -0.5 * np.sum(((raw - mu) / std) ** 2, axis=1)
        - np.sum(log_std)
        - 0.5 * mu.shape[1] * np.log(2 * np.pi)
        - np.sum(np.log(1.0 - np.tanh(raw) ** 2 + 1e-6), axis=1)
    )
    ratio = np.exp(log_prob - old_log_prob)
    clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
    policy_loss = -np.mean(np.minimum(ratio * advantage, clipped * advantage))
    value_loss = float(np.mean((returns - values) ** 2))
    entropy = float(np.sum(log_std) + 0.5 * mu.shape[1] * np.log(2 * np.pi * np.e))
    return policy_loss + 0.5 * value_loss - entropy_coef * entropy


def compute_gradients(
    network,
    obs,
    action,
    old_log_prob,
    advantage,
    returns,
    clip=0.2,
    entropy_coef=0.01,
):
    count = obs.shape[0]
    z = obs @ network.w1 + network.b1
    h = np.tanh(z)
    mu = h @ network.w2 + network.b2
    values = h @ network.wv + network.bv
    values = values[:, 0]

    std = np.exp(network.log_std)
    raw = np.arctanh(np.clip(action / 4.0, -0.999, 0.999))
    diff = raw - mu
    var = std**2
    log_prob = (
        -0.5 * np.sum(diff**2 / var, axis=1)
        - np.sum(network.log_std)
        - 0.5 * mu.shape[1] * np.log(2 * np.pi)
        - np.sum(np.log(1.0 - np.tanh(raw) ** 2 + 1e-6), axis=1)
    )
    ratio = np.exp(log_prob - old_log_prob)
    surr1 = ratio * advantage
    surr2 = np.clip(ratio, 1.0 - clip, 1.0 + clip) * advantage
    choose_first = surr1 <= surr2
    clipped_ratio = np.clip(ratio, 1.0 - clip, 1.0 + clip)
    d_ratio = np.where(
        choose_first,
        -advantage / count,
        np.where(
            np.abs(ratio - clipped_ratio) < 1e-12,
            -advantage / count,
            0.0,
        ),
    )
    g_logp = d_ratio * ratio
    g_mu = g_logp[:, None] * (diff / var)

    grad_w2 = h.T @ g_mu
    grad_b2 = np.sum(g_mu, axis=0)
    dh_policy = g_mu @ network.w2.T

    dv = (values - returns) / count
    grad_wv = h.T @ dv[:, None]
    grad_bv = np.array([np.sum(dv)])
    dh_value = dv[:, None] @ network.wv.T

    dh = dh_policy + dh_value
    dz = dh * (1.0 - h * h)
    grad_w1 = obs.T @ dz
    grad_b1 = np.sum(dz, axis=0)

    grad_log_std = np.sum(
        g_logp[:, None] * (diff**2 / var - 1.0),
        axis=0,
    ) - entropy_coef * np.ones_like(network.log_std)

    return {
        "w1": grad_w1,
        "b1": grad_b1,
        "w2": grad_w2,
        "b2": grad_b2,
        "wv": grad_wv,
        "bv": grad_bv,
        "log_std": grad_log_std,
    }


def save_ppo_weights(network, path):
    np.savez(
        path,
        w1=network.w1,
        b1=network.b1,
        w2=network.w2,
        b2=network.b2,
        wv=network.wv,
        bv=network.bv,
        log_std=network.log_std,
    )


def load_ppo_weights(network, path):
    data = np.load(path)
    network.w1 = data["w1"]
    network.b1 = data["b1"]
    network.w2 = data["w2"]
    network.b2 = data["b2"]
    network.wv = data["wv"]
    network.bv = data["bv"]
    network.log_std = data["log_std"]


class PPOTrainer:
    def __init__(self, network, lr, clip):
        self.network = network
        self.lr = lr
        self.clip = clip
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}

    def _log_prob(self, obs, action):
        mu, log_std, _ = self.network.forward(obs)
        std = np.exp(log_std)
        raw = np.arctanh(np.clip(action / 4.0, -0.999, 0.999))
        log_prob = (
            -0.5 * np.sum(((raw - mu) / std) ** 2, axis=1)
            - np.sum(log_std)
            - 0.5 * mu.shape[1] * np.log(2 * np.pi)
            - np.sum(np.log(1.0 - np.tanh(raw) ** 2 + 1e-6), axis=1)
        )
        return log_prob

    def _loss(self, obs, action, advantage, returns, old_log_prob):
        log_prob = self._log_prob(obs, action)
        ratio = np.exp(log_prob - old_log_prob)
        clipped = np.clip(ratio, 1.0 - self.clip, 1.0 + self.clip)
        policy_loss = -np.mean(
            np.minimum(ratio * advantage, clipped * advantage)
        )
        _, _, values = self.network.forward(obs)
        value_loss = float(np.mean((returns - values) ** 2))
        return policy_loss + 0.5 * value_loss

    def update(self, batch):
        obs = batch["obs"]
        action = batch["action"]
        old_log_prob = batch["old_log_prob"]
        advantage = batch["advantage"]
        returns = batch["returns"]

        log_prob = self._log_prob(obs, action)
        ratio = np.exp(log_prob - old_log_prob)
        clipped = np.clip(ratio, 1.0 - self.clip, 1.0 + self.clip)
        policy_loss = -np.mean(
            np.minimum(ratio * advantage, clipped * advantage)
        )

        _, _, values = self.network.forward(obs)
        value_loss = float(np.mean((returns - values) ** 2))

        self._apply_analytic_update(obs, action, advantage, returns, old_log_prob)
        return {"policy_loss": float(policy_loss), "value_loss": value_loss}

    def _apply_analytic_update(self, obs, action, advantage, returns, old_log_prob):
        self.t += 1
        grads = compute_gradients(
            self.network,
            obs,
            action,
            old_log_prob,
            advantage,
            returns,
            clip=self.clip,
            entropy_coef=0.01,
        )
        for name in ("w1", "b1", "w2", "b2", "wv", "bv", "log_std"):
            parameter = getattr(self.network, name)
            gradient = grads[name]
            if name not in self.m:
                self.m[name] = np.zeros_like(parameter)
                self.v[name] = np.zeros_like(parameter)
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * gradient
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * gradient**2
            m_hat = self.m[name] / (1.0 - self.beta1**self.t)
            v_hat = self.v[name] / (1.0 - self.beta2**self.t)
            parameter -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
