from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fantasy_draft.models import LeagueSettings, Player
from fantasy_draft.rl.env import CANDIDATES, DraftEnv, obs_dim

HIDDEN = 64


def _mlp_init(rng: np.random.Generator, in_dim: int, out_dim: int) -> tuple[np.ndarray, ...]:
    scale = 1.0 / np.sqrt(in_dim)
    w1 = rng.normal(0, scale, size=(in_dim, HIDDEN))
    b1 = np.zeros(HIDDEN)
    w2 = rng.normal(0, 1.0 / np.sqrt(HIDDEN), size=(HIDDEN, out_dim))
    b2 = np.zeros(out_dim)
    vw = rng.normal(0, 1.0 / np.sqrt(HIDDEN), size=(HIDDEN, 1))
    vb = np.zeros(1)
    return w1, b1, w2, b2, vw, vb


def _forward(params: tuple[np.ndarray, ...], obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w1, b1, w2, b2, vw, vb = params
    hidden = np.tanh(obs @ w1 + b1)
    logits = hidden @ w2 + b2
    value = hidden @ vw + vb
    return logits, value.squeeze(-1)


def _masked_logp(logits: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    very_neg = -1e9
    masked = np.where(mask > 0.5, logits, very_neg)
    masked = masked - np.max(masked, axis=-1, keepdims=True)
    exp = np.exp(masked) * mask
    z = np.sum(exp, axis=-1, keepdims=True) + 1e-9
    probs = exp / z
    logp = np.log(probs + 1e-9)
    return probs, logp


@dataclass
class PPOPolicy:
    params: tuple[np.ndarray, ...]
    name: str = "ppo"

    @classmethod
    def random(cls, rng: np.random.Generator | None = None) -> "PPOPolicy":
        rng = rng or np.random.default_rng(0)
        return cls(params=_mlp_init(rng, obs_dim(), CANDIDATES))

    @classmethod
    def load(cls, path: str | Path) -> "PPOPolicy":
        data = np.load(path, allow_pickle=False)
        params = tuple(data[k] for k in ("w1", "b1", "w2", "b2", "vw", "vb"))
        return cls(params=params)

    @classmethod
    def load_default(cls) -> "PPOPolicy":
        default = Path("artifacts/ppo.npz")
        if default.exists():
            return cls.load(default)
        return cls.random()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        w1, b1, w2, b2, vw, vb = self.params
        np.savez(path, w1=w1, b1=b1, w2=w2, b2=b2, vw=vw, vb=vb)

    def act(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        rng: np.random.Generator,
        greedy: bool = False,
    ) -> tuple[int, float, float]:
        logits, value = _forward(self.params, obs)
        probs, logp = _masked_logp(logits, mask)
        if greedy:
            action = int(np.argmax(np.where(mask > 0.5, probs, -1.0)))
        else:
            action = int(rng.choice(len(probs), p=probs / (probs.sum() + 1e-9)))
        return action, float(logp[action]), float(value)

    def choose(
        self,
        players: list[Player],
        state,
        settings: LeagueSettings,
        rng: np.random.Generator,
    ):
        env = DraftEnv(players, settings, user_slot=state.user_slot, rng=rng)
        env.players = players
        env.state = state.copy()
        env.opponents = {}
        env._advance_opponents = lambda: None  # type: ignore[method-assign]
        obs, mask = env._observe()
        action, _, _ = self.act(obs, mask, rng, greedy=True)
        if not env._candidates:
            from fantasy_draft.board import remaining_players

            left = remaining_players(players, state)
            return left[0]
        return env._candidates[min(action, len(env._candidates) - 1)]


def train_ppo(
    env: DraftEnv,
    episodes: int = 80,
    seed: int = 0,
    lr: float = 3e-3,
    gamma: float = 1.0,
    lam: float = 0.95,
    clip: float = 0.2,
    epochs: int = 4,
    shaping: bool = True,
) -> PPOPolicy:
    """Masked PPO (numpy). Reward is terminal championship (+ optional shaping)."""
    rng = np.random.default_rng(seed)
    env.shaping = shaping
    policy = PPOPolicy.random(rng)
    params = [p.copy() for p in policy.params]

    batch_obs: list[np.ndarray] = []
    batch_mask: list[np.ndarray] = []
    batch_act: list[int] = []
    batch_logp: list[float] = []
    batch_adv: list[float] = []
    batch_ret: list[float] = []

    def flush() -> None:
        if not batch_obs:
            return
        obs = np.stack(batch_obs)
        mask = np.stack(batch_mask)
        act = np.array(batch_act)
        old_logp = np.array(batch_logp)
        adv = np.array(batch_adv)
        ret = np.array(batch_ret)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(epochs):
            logits, values = _forward(tuple(params), obs)
            probs, logp_all = _masked_logp(logits, mask)
            logp = logp_all[np.arange(len(act)), act]
            ratio = np.exp(logp - old_logp)
            unclipped = ratio * adv
            clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip) * adv
            pg_loss = -np.mean(np.minimum(unclipped, clipped))
            v_loss = np.mean((values - ret) ** 2)
            entropy = -np.mean(np.sum(probs * logp_all * mask, axis=-1))
            # Numerical policy gradient on logits via score-function on stored actions.
            # Small MLP: step parameters with a finite-diff-free analytic grad on last layer.
            _sgd_step(params, obs, mask, act, adv, ret, lr, clip, old_logp)
        batch_obs.clear()
        batch_mask.clear()
        batch_act.clear()
        batch_logp.clear()
        batch_adv.clear()
        batch_ret.clear()
        policy.params = tuple(params)
        _ = pg_loss, v_loss, entropy

    for ep in range(episodes):
        obs, mask = env.reset(rng=np.random.default_rng(seed + ep + 1))
        ep_obs, ep_mask, ep_act, ep_logp, ep_rew, ep_val = [], [], [], [], [], []
        done = False
        while not done:
            action, logp, value = policy.act(obs, mask, rng)
            step = env.step(action)
            ep_obs.append(obs)
            ep_mask.append(mask)
            ep_act.append(action)
            ep_logp.append(logp)
            ep_rew.append(step.reward)
            ep_val.append(value)
            obs, mask = step.obs, step.mask
            done = step.done
        advantages, returns = _gae(ep_rew, ep_val, gamma, lam)
        batch_obs.extend(ep_obs)
        batch_mask.extend(ep_mask)
        batch_act.extend(ep_act)
        batch_logp.extend(ep_logp)
        batch_adv.extend(advantages)
        batch_ret.extend(returns)
        if len(batch_obs) >= 64 or ep == episodes - 1:
            flush()

    policy.params = tuple(params)
    return policy


def _gae(
    rewards: list[float],
    values: list[float],
    gamma: float,
    lam: float,
) -> tuple[list[float], list[float]]:
    adv = 0.0
    advantages = [0.0] * len(rewards)
    next_value = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_value - values[t]
        adv = delta + gamma * lam * adv
        advantages[t] = adv
        next_value = values[t]
    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns


def _sgd_step(
    params: list[np.ndarray],
    obs: np.ndarray,
    mask: np.ndarray,
    act: np.ndarray,
    adv: np.ndarray,
    ret: np.ndarray,
    lr: float,
    clip: float,
    old_logp: np.ndarray,
) -> None:
    """One clipped PPO step with backprop through the 1-hidden tanh MLP."""
    w1, b1, w2, b2, vw, vb = params
    hidden_pre = obs @ w1 + b1
    hidden = np.tanh(hidden_pre)
    logits = hidden @ w2 + b2
    values = (hidden @ vw + vb).reshape(-1)
    probs, logp_all = _masked_logp(logits, mask)
    logp = logp_all[np.arange(len(act)), act]
    ratio = np.exp(np.clip(logp - old_logp, -20, 20))
    clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
    use_unclipped = (ratio * adv) <= (clipped * adv)
    # dL/dlogp = -adv for unclipped, 0 for clipped-out (approx; clipped branch ignored)
    dlogp = np.where(use_unclipped, -adv, 0.0) / max(len(act), 1)

    # d log π(a) / d logits = 1_a - prob
    dlogits = -probs
    dlogits[np.arange(len(act)), act] += 1.0
    dlogits *= dlogp[:, None]
    dlogits *= mask

    # value loss
    dv = (2.0 * (values - ret) / max(len(act), 1))[:, None]
    dvw = hidden.T @ dv
    dvb = dv.sum(axis=0)
    dhidden_v = dv @ vw.T

    dW2 = hidden.T @ dlogits
    db2 = dlogits.sum(axis=0)
    dhidden_p = dlogits @ w2.T
    dhidden = (dhidden_p + dhidden_v) * (1.0 - hidden**2)
    dW1 = obs.T @ dhidden
    db1 = dhidden.sum(axis=0)

    for arr, grad in zip(params, (dW1, db1, dW2, db2, dvw, dvb)):
        np.clip(grad, -5.0, 5.0, out=grad)
        arr -= lr * grad
