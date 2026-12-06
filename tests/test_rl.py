import numpy as np

from fantasy_draft.models import DraftState
from fantasy_draft.rl.env import CANDIDATES, DraftEnv, obs_dim
from fantasy_draft.rl.mcts import MCTSPolicy
from fantasy_draft.rl.ppo import PPOPolicy, train_ppo
from fantasy_draft.season import generate_season


def _tiny_env(seed: int = 1) -> DraftEnv:
    players, settings = generate_season("basketball", n_teams=4, seed=seed)
    settings.n_regular_weeks = 4
    settings.n_playoff_weeks = 2
    settings.playoff_teams = 4
    settings.fast_fit = True
    settings.n_sims = 16
    return DraftEnv(players, settings, user_slot=1, mix="adp", shaping=True)


def test_env_episode_and_mask():
    env = _tiny_env()
    obs, mask = env.reset(rng=np.random.default_rng(1))
    assert obs.shape == (obs_dim(),)
    assert mask.shape == (CANDIDATES,)
    assert mask.sum() >= 1
    done = False
    steps = 0
    while not done:
        action = int(np.flatnonzero(mask)[0])
        result = env.step(action)
        obs, mask, done = result.obs, result.mask, result.done
        steps += 1
        assert steps <= env.settings.roster_size() + 1
    assert result.info["wins"] >= 0
    assert result.reward >= 0.0


def test_mcts_picks_from_board():
    env = _tiny_env(seed=2)
    env.reset(rng=np.random.default_rng(2))
    policy = MCTSPolicy(n_sims=6, candidates=4)
    choice = policy.choose(env.players, env.state, env.settings, np.random.default_rng(2))
    remaining_ids = {p.id for p in env.players if p.id not in env.state.drafted_ids}
    assert choice.id in remaining_ids


def test_ppo_train_short():
    env = _tiny_env(seed=3)
    policy = train_ppo(env, episodes=2, seed=3, epochs=1, shaping=True)
    assert policy.params[0].shape[0] == obs_dim()
    obs, mask = env.reset(rng=np.random.default_rng(9))
    action, logp, value = policy.act(obs, mask, np.random.default_rng(9), greedy=True)
    assert 0 <= action < CANDIDATES
    assert np.isfinite(logp) and np.isfinite(value)


def test_ppo_choose_on_state():
    env = _tiny_env(seed=4)
    env.reset(rng=np.random.default_rng(4))
    policy = PPOPolicy.random(np.random.default_rng(4))
    state = DraftState(pick_number=env.state.pick_number, user_slot=1, drafted_ids=set(env.state.drafted_ids))
    choice = policy.choose(env.players, env.state, env.settings, np.random.default_rng(4))
    assert choice.id not in state.drafted_ids or env.state.pick_number > 1
    assert choice.id in {p.id for p in env.players}
