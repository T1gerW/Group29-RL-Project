"""Beating the House: Counterfactual Policy Evaluation for Tabular RL in Blackjack.

Extends the Sutton-Barto blackjack MDP with a double-down action and trains
First-Visit MC, Every-Visit MC, SARSA, and Q-learning under three exploration
regimes (fixed epsilon, decaying epsilon, exploring starts), then runs
weighted-importance-sampling off-policy evaluation.

Imports helper utilities (card draws, score calculation, plotting) from
the parent-directory blackjack.py used by the Module 5 notebook.
"""

import os
import pickle
import random
import sys
import time
from collections import defaultdict

import numpy as np

# Make blackjack.py from the parent Archive directory importable
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from blackjack import (
    DECK,
    _card_value,
    calculate_score,
    draw_card,
    get_observation,
    _play_dealer_turn,
)

# ---------------------------------------------------------------------------
# Action encoding
# ---------------------------------------------------------------------------
ACTION_STAND = 0
ACTION_HIT = 1
ACTION_DOUBLE = 2
ALL_ACTIONS = (ACTION_STAND, ACTION_HIT, ACTION_DOUBLE)
HIT_STAND = (ACTION_STAND, ACTION_HIT)


# ---------------------------------------------------------------------------
# Environment with double-down
# ---------------------------------------------------------------------------
def reset_game():
    """Returns (state_dict, observation, info)."""
    state = {
        "player_hand": (draw_card(), draw_card()),
        "dealer_hand": (draw_card(), draw_card()),
        "is_first_decision": True,
        "bet_multiplier": 1,
    }
    obs = get_observation(state["player_hand"], state["dealer_hand"])
    return state, obs, {}


def legal_actions(state):
    if state.get("is_first_decision", False):
        return ALL_ACTIONS
    return HIT_STAND


def _resolve_dealer(player_hand, dealer_hand, mult):
    new_dealer_hand = _play_dealer_turn(dealer_hand)
    ds, _ = calculate_score(new_dealer_hand)
    ps, _ = calculate_score(player_hand)
    if ds > 21 or ps > ds:
        r = 1.0
    elif ps < ds:
        r = -1.0
    else:
        r = 0.0
    return new_dealer_hand, r * mult


def step(state, action):
    """Take action; return (new_state, observation, reward, terminated, truncated)."""
    player_hand = state["player_hand"]
    dealer_hand = state["dealer_hand"]
    mult = state["bet_multiplier"]

    if action == ACTION_DOUBLE:
        if not state.get("is_first_decision", False):
            raise ValueError("DOUBLE action illegal: not the first decision")
        new_player_hand = player_hand + (draw_card(),)
        ps, _ = calculate_score(new_player_hand)
        new_state = {
            **state,
            "player_hand": new_player_hand,
            "is_first_decision": False,
            "bet_multiplier": 2,
        }
        if ps > 21:
            obs = get_observation(new_player_hand, dealer_hand)
            return new_state, obs, -2.0, True, False
        new_dealer_hand, r = _resolve_dealer(new_player_hand, dealer_hand, 2)
        new_state["dealer_hand"] = new_dealer_hand
        obs = get_observation(new_player_hand, new_dealer_hand)
        return new_state, obs, r, True, False

    if action == ACTION_HIT:
        new_player_hand = player_hand + (draw_card(),)
        ps, _ = calculate_score(new_player_hand)
        new_state = {**state, "player_hand": new_player_hand, "is_first_decision": False}
        obs = get_observation(new_player_hand, dealer_hand)
        if ps > 21:
            return new_state, obs, -1.0 * mult, True, False
        return new_state, obs, 0.0, False, False

    # Stand
    new_dealer_hand, r = _resolve_dealer(player_hand, dealer_hand, mult)
    new_state = {**state, "dealer_hand": new_dealer_hand, "is_first_decision": False}
    obs = get_observation(player_hand, new_dealer_hand)
    return new_state, obs, r, True, False


# ---------------------------------------------------------------------------
# State construction (used by exploring starts and OPE start state)
# ---------------------------------------------------------------------------
def _showing_card(d):
    if d == 1:
        return "A"
    if d == 10:
        return "10"
    return str(d)


def _make_player_hand(target_sum, target_usable_ace):
    """Build a 2-3 card hand matching (sum, usable_ace) under infinite-deck rules."""
    if target_usable_ace:
        rest = target_sum - 11  # 1..10
        if rest <= 1:
            return ("A", "A")
        if rest == 10:
            return ("A", "10")
        return ("A", str(rest))
    if 12 <= target_sum <= 20:
        second = target_sum - 10
        return ("10", "10" if second == 10 else str(second))
    if target_sum == 21:
        return ("10", "5", "6")
    # Fallback for sums outside the usual blackjack range
    return ("10", "2")


def make_state_at_obs(target_obs):
    p, d, ace = target_obs
    player_hand = _make_player_hand(p, ace)
    dealer_hand = (_showing_card(d), random.choice(DECK))
    state = {
        "player_hand": player_hand,
        "dealer_hand": dealer_hand,
        "is_first_decision": True,
        "bet_multiplier": 1,
    }
    obs = get_observation(player_hand, dealer_hand)
    return state, obs


def random_initial_state():
    p = random.randint(12, 21)
    d = random.randint(1, 10)
    ace = random.choice([True, False])
    return make_state_at_obs((p, d, ace))


# ---------------------------------------------------------------------------
# Baseline policies — each takes (obs, legal) and returns an action
# ---------------------------------------------------------------------------
def random_policy(obs, legal):
    return random.choice(legal)


def stick_on_17_policy(obs, legal):
    p, _, _ = obs
    return ACTION_STAND if p >= 17 else ACTION_HIT


def basic_strategy_policy(obs, legal):
    p, d, ace = obs
    can_double = ACTION_DOUBLE in legal

    if ace:
        if p >= 19:
            return ACTION_STAND
        if p == 18:
            if d in (3, 4, 5, 6) and can_double:
                return ACTION_DOUBLE
            if d in (2, 7, 8):
                return ACTION_STAND
            return ACTION_HIT
        if p == 17:
            if d in (3, 4, 5, 6) and can_double:
                return ACTION_DOUBLE
            return ACTION_HIT
        if p in (15, 16):
            if d in (4, 5, 6) and can_double:
                return ACTION_DOUBLE
            return ACTION_HIT
        if p in (13, 14):
            if d in (5, 6) and can_double:
                return ACTION_DOUBLE
            return ACTION_HIT
        return ACTION_HIT

    if p >= 17:
        return ACTION_STAND
    if p in (13, 14, 15, 16):
        return ACTION_STAND if d in (2, 3, 4, 5, 6) else ACTION_HIT
    if p == 12:
        return ACTION_STAND if d in (4, 5, 6) else ACTION_HIT
    if p == 11:
        return ACTION_DOUBLE if can_double and d != 1 else ACTION_HIT
    if p == 10:
        return ACTION_DOUBLE if can_double and 2 <= d <= 9 else ACTION_HIT
    if p == 9:
        return ACTION_DOUBLE if can_double and d in (3, 4, 5, 6) else ACTION_HIT
    return ACTION_HIT


# ---------------------------------------------------------------------------
# Action selection helper
# ---------------------------------------------------------------------------
def _epsilon_for(exploration, episode_idx, num_episodes):
    kind = exploration["kind"]
    if kind == "epsilon":
        return exploration.get("epsilon", 0.1)
    if kind == "decay":
        e0 = exploration.get("epsilon_start", 1.0)
        e1 = exploration.get("epsilon_end", 0.05)
        frac = episode_idx / max(1, num_episodes - 1)
        return e0 + (e1 - e0) * frac
    if kind == "exploring_starts":
        return 0.0
    raise ValueError(f"unknown exploration kind: {kind}")


def greedy_action(Q, obs, legal):
    qvals = Q[obs]
    best_q = max(qvals[a] for a in legal)
    best = [a for a in legal if qvals[a] == best_q]
    return random.choice(best)


def select_action(Q, obs, legal, exploration, episode_idx, num_episodes):
    eps = _epsilon_for(exploration, episode_idx, num_episodes)
    if eps > 0 and random.random() < eps:
        return random.choice(legal)
    return greedy_action(Q, obs, legal)


# ---------------------------------------------------------------------------
# Value / policy extraction
# ---------------------------------------------------------------------------
def q_to_v(Q):
    return {obs: float(np.max(qvals)) for obs, qvals in Q.items()}


def q_to_policy(Q):
    return {obs: int(np.argmax(qvals)) for obs, qvals in Q.items()}


def make_greedy_policy_fn(Q):
    """Returns a policy_fn(obs, legal) that picks argmax Q over legal actions."""
    def fn(obs, legal):
        if obs in Q:
            qvals = Q[obs]
            best_q = max(qvals[a] for a in legal)
            for a in legal:
                if qvals[a] == best_q:
                    return a
        return ACTION_STAND if obs[0] >= 17 else ACTION_HIT
    return fn


def policy_dict_to_fn(policy_dict):
    """Wrap a learned policy dict into a policy_fn that respects legality."""
    def fn(obs, legal):
        a = policy_dict.get(obs)
        if a is not None and a in legal:
            return a
        return ACTION_STAND if obs[0] >= 17 else ACTION_HIT
    return fn


# ---------------------------------------------------------------------------
# Episode generation (used by all algorithms)
# ---------------------------------------------------------------------------
def _start_episode(Q, exploration, ep, num_episodes):
    """Returns (state, obs, action) for the first step."""
    if exploration["kind"] == "exploring_starts":
        state, obs = random_initial_state()
        legal = legal_actions(state)
        return state, obs, random.choice(legal)
    state, obs, _ = reset_game()
    legal = legal_actions(state)
    return state, obs, select_action(Q, obs, legal, exploration, ep, num_episodes)


def _next_action(Q, state, obs, exploration, ep, num_episodes):
    legal = legal_actions(state)
    if exploration["kind"] == "exploring_starts":
        return greedy_action(Q, obs, legal)
    return select_action(Q, obs, legal, exploration, ep, num_episodes)


# ---------------------------------------------------------------------------
# Trainers
# ---------------------------------------------------------------------------
def _train_mc(num_episodes, exploration, seed, V_star, mse_eval_interval, first_visit):
    random.seed(seed)
    np.random.seed(seed)
    Q = defaultdict(lambda: np.zeros(3))
    counts = defaultdict(lambda: np.zeros(3))
    mse_history = []

    for ep in range(num_episodes):
        state, obs, action = _start_episode(Q, exploration, ep, num_episodes)
        episode = []
        while True:
            new_state, new_obs, reward, term, trunc = step(state, action)
            episode.append((obs, action, reward))
            if term or trunc:
                break
            state, obs = new_state, new_obs
            action = _next_action(Q, state, obs, exploration, ep, num_episodes)

        G = 0.0
        seen = set()
        for t in range(len(episode) - 1, -1, -1):
            s, a, r = episode[t]
            G = r + G  # gamma = 1
            if first_visit and (s, a) in seen:
                continue
            seen.add((s, a))
            counts[s][a] += 1
            Q[s][a] += (G - Q[s][a]) / counts[s][a]

        if V_star is not None and (ep + 1) % mse_eval_interval == 0:
            mse_history.append((ep + 1, compute_mse(q_to_v(Q), V_star)))

    return Q, q_to_v(Q), q_to_policy(Q), mse_history


def train_first_visit_mc(num_episodes, exploration, seed=42, V_star=None,
                         mse_eval_interval=5000):
    return _train_mc(num_episodes, exploration, seed, V_star, mse_eval_interval, True)


def train_every_visit_mc(num_episodes, exploration, seed=42, V_star=None,
                         mse_eval_interval=5000):
    return _train_mc(num_episodes, exploration, seed, V_star, mse_eval_interval, False)


def train_sarsa(num_episodes, exploration, seed=42, alpha=0.1, V_star=None,
                mse_eval_interval=5000):
    random.seed(seed)
    np.random.seed(seed)
    Q = defaultdict(lambda: np.zeros(3))
    mse_history = []

    for ep in range(num_episodes):
        state, obs, action = _start_episode(Q, exploration, ep, num_episodes)
        while True:
            new_state, new_obs, reward, term, trunc = step(state, action)
            if term or trunc:
                Q[obs][action] += alpha * (reward - Q[obs][action])
                break
            new_action = _next_action(Q, new_state, new_obs, exploration, ep, num_episodes)
            target = reward + Q[new_obs][new_action]
            Q[obs][action] += alpha * (target - Q[obs][action])
            state, obs, action = new_state, new_obs, new_action

        if V_star is not None and (ep + 1) % mse_eval_interval == 0:
            mse_history.append((ep + 1, compute_mse(q_to_v(Q), V_star)))

    return Q, q_to_v(Q), q_to_policy(Q), mse_history


def train_q_learning(num_episodes, exploration, seed=42, alpha=0.1, V_star=None,
                     mse_eval_interval=5000):
    random.seed(seed)
    np.random.seed(seed)
    Q = defaultdict(lambda: np.zeros(3))
    mse_history = []

    for ep in range(num_episodes):
        state, obs, action = _start_episode(Q, exploration, ep, num_episodes)
        while True:
            new_state, new_obs, reward, term, trunc = step(state, action)
            if term or trunc:
                Q[obs][action] += alpha * (reward - Q[obs][action])
                break
            new_legal = legal_actions(new_state)
            max_q_next = max(Q[new_obs][a] for a in new_legal)
            target = reward + max_q_next
            Q[obs][action] += alpha * (target - Q[obs][action])
            state, obs = new_state, new_obs
            action = _next_action(Q, state, obs, exploration, ep, num_episodes)

        if V_star is not None and (ep + 1) % mse_eval_interval == 0:
            mse_history.append((ep + 1, compute_mse(q_to_v(Q), V_star)))

    return Q, q_to_v(Q), q_to_policy(Q), mse_history


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_win_rate(policy_fn, num_games=100_000, seed=42):
    random.seed(seed)
    wins = losses = draws = 0
    total_reward = 0.0
    for _ in range(num_games):
        state, obs, _ = reset_game()
        reward = 0.0
        while True:
            legal = legal_actions(state)
            action = policy_fn(obs, legal)
            state, obs, reward, term, trunc = step(state, action)
            if term or trunc:
                break
        total_reward += reward
        if reward > 0:
            wins += 1
        elif reward < 0:
            losses += 1
        else:
            draws += 1
    return {
        "win_rate": wins / num_games,
        "loss_rate": losses / num_games,
        "draw_rate": draws / num_games,
        "mean_reward": total_reward / num_games,
    }


def compute_mse(V, V_star):
    if not V_star:
        return float("nan")
    diffs = [(V[s] - v_star) ** 2 for s, v_star in V_star.items() if s in V]
    return float(np.mean(diffs)) if diffs else float("nan")


def build_v_star(num_episodes=5_000_000, cache_path=None, seed=0, policy_fn=None):
    """Long-run on-policy MC estimate of V under basic_strategy (V* approximation).

    Cached to disk; remove the cache file to force a rebuild.
    """
    if cache_path is None:
        cache_path = os.path.join(_THIS_DIR, "v_star.pkl")
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    if policy_fn is None:
        policy_fn = basic_strategy_policy

    random.seed(seed)
    np.random.seed(seed)
    V_sum = defaultdict(float)
    V_cnt = defaultdict(int)

    for _ in range(num_episodes):
        state, obs, _ = reset_game()
        episode = []
        while True:
            legal = legal_actions(state)
            action = policy_fn(obs, legal)
            state, new_obs, reward, term, trunc = step(state, action)
            episode.append((obs, reward))
            obs = new_obs
            if term or trunc:
                break
        G = 0.0
        seen = set()
        for s, r in reversed(episode):
            G = r + G
            if s in seen:
                continue
            seen.add(s)
            V_sum[s] += G
            V_cnt[s] += 1

    V_star = {s: V_sum[s] / V_cnt[s] for s in V_sum}
    with open(cache_path, "wb") as f:
        pickle.dump(V_star, f)
    return V_star


# ---------------------------------------------------------------------------
# Off-policy evaluation: ordinary vs. weighted importance sampling
# ---------------------------------------------------------------------------
def estimate_v_target_at_state(target_policy_fn, target_obs, num_episodes=500_000,
                               seed=0):
    """On-policy MC estimate of V^target at a fixed start state."""
    random.seed(seed)
    np.random.seed(seed)
    total = 0.0
    for _ in range(num_episodes):
        state, obs = make_state_at_obs(target_obs)
        G = 0.0
        while True:
            legal = legal_actions(state)
            action = target_policy_fn(obs, legal)
            state, obs, reward, term, trunc = step(state, action)
            G += reward
            if term or trunc:
                break
        total += G
    return total / num_episodes


def ope_importance_sampling(target_policy_fn, behavior_policy_fn, target_v_truth,
                            start_obs, num_episodes=10_000, num_runs=100, seed=42):
    """Estimate V^target(start_obs) using behavior-policy episodes; track MSE.

    Both target and behavior policies are deterministic, so the per-step
    importance ratio is 1 if behavior matches target and 0 otherwise.
    Behavior actions are sampled uniformly between legal actions when the
    behavior policy outputs an illegal action (shouldn't happen here, but
    defensive). For determinism, b(a|s) = 1 when behavior chose a.
    """
    mse_ois = np.zeros(num_episodes)
    mse_wis = np.zeros(num_episodes)

    for run in range(num_runs):
        random.seed(seed + run + 1)
        np.random.seed(seed + run + 1)
        sum_rho_g = 0.0
        sum_rho = 0.0
        for ep_idx in range(num_episodes):
            state, obs = make_state_at_obs(start_obs)
            G = 0.0
            rho = 1.0
            while True:
                legal = legal_actions(state)
                a_behavior = behavior_policy_fn(obs, legal)
                a_target = target_policy_fn(obs, legal)
                if a_behavior != a_target:
                    rho = 0.0
                state, obs, reward, term, trunc = step(state, a_behavior)
                G += reward
                if term or trunc:
                    break
            sum_rho_g += rho * G
            sum_rho += rho
            ois_est = sum_rho_g / (ep_idx + 1)
            wis_est = sum_rho_g / sum_rho if sum_rho > 0 else 0.0
            mse_ois[ep_idx] += (ois_est - target_v_truth) ** 2
            mse_wis[ep_idx] += (wis_est - target_v_truth) ** 2

    mse_ois /= num_runs
    mse_wis /= num_runs
    return mse_ois, mse_wis


# ---------------------------------------------------------------------------
# 3-action policy heatmap (matplotlib)
# ---------------------------------------------------------------------------
def plot_policy_3action(policy, ax, title, usable_ace):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    x = np.arange(1, 11)
    y = np.arange(11, 22)
    X, Y = np.meshgrid(x, y)
    Z = np.full_like(X, ACTION_HIT, dtype=int)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            state = (Y[i, j], X[i, j], usable_ace)
            Z[i, j] = policy.get(state, ACTION_HIT)

    cmap = ListedColormap(["#3498db", "#e74c3c", "#2ecc71"])
    cax = ax.imshow(Z, origin="lower", extent=[0.5, 10.5, 10.5, 21.5],
                    cmap=cmap, aspect="auto", vmin=-0.5, vmax=2.5)
    ax.set_title(title)
    ax.set_xlabel("Dealer showing")
    ax.set_ylabel("Player sum")
    ax.set_xticks(np.arange(1, 11))
    ax.set_xticklabels(["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"])
    ax.set_yticks(np.arange(11, 22))
    cbar = plt.colorbar(cax, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["Stand", "Hit", "Double"])


# ---------------------------------------------------------------------------
# Driver: run all 12 (algo x regime) experiments and persist
# ---------------------------------------------------------------------------
ALGORITHMS = {
    "first_visit_mc": train_first_visit_mc,
    "every_visit_mc": train_every_visit_mc,
    "sarsa": train_sarsa,
    "q_learning": train_q_learning,
}

REGIMES = {
    "epsilon_0.1": {"kind": "epsilon", "epsilon": 0.1},
    "decay": {"kind": "decay", "epsilon_start": 1.0, "epsilon_end": 0.05},
    "exploring_starts": {"kind": "exploring_starts"},
}


def run_all_experiments(num_episodes=500_000, seed=42, results_dir=None,
                        V_star=None, verbose=True):
    if results_dir is None:
        results_dir = os.path.join(_THIS_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    results = {}
    for algo_name, train_fn in ALGORITHMS.items():
        for regime_name, exploration in REGIMES.items():
            key = f"{algo_name}__{regime_name}"
            if verbose:
                t0 = time.time()
                print(f"[{key}] training...", flush=True)
            Q, V, policy, mse_hist = train_fn(
                num_episodes, exploration, seed=seed, V_star=V_star,
            )
            results[key] = {
                "Q": dict(Q),
                "V": V,
                "policy": policy,
                "mse_history": mse_hist,
            }
            with open(os.path.join(results_dir, f"{key}.pkl"), "wb") as f:
                pickle.dump(results[key], f)
            if verbose:
                dt = time.time() - t0
                print(f"[{key}] done in {dt:.1f}s; |Q|={len(Q)}", flush=True)
    return results


def load_results(results_dir=None):
    if results_dir is None:
        results_dir = os.path.join(_THIS_DIR, "results")
    out = {}
    for fname in sorted(os.listdir(results_dir)):
        if fname.endswith(".pkl"):
            with open(os.path.join(results_dir, fname), "rb") as f:
                out[fname[:-4]] = pickle.load(f)
    return out


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------
def _smoke_test():
    print("== Env smoke tests ==")
    random.seed(0)
    n_games = 1000
    saw_double = saw_double_win = 0
    for _ in range(n_games):
        state, obs, _ = reset_game()
        first = True
        while True:
            legal = legal_actions(state)
            if first:
                assert ACTION_DOUBLE in legal
            else:
                assert ACTION_DOUBLE not in legal
            action = random.choice(legal)
            if first and action == ACTION_DOUBLE:
                saw_double += 1
            first = False
            state, obs, reward, term, trunc = step(state, action)
            if term or trunc:
                if action == ACTION_DOUBLE and reward > 0:
                    saw_double_win += 1
                if action == ACTION_DOUBLE:
                    assert abs(reward) in (0.0, 2.0), f"double reward should be ±2 or 0, got {reward}"
                break
    print(f"  saw {saw_double} doubled hands, {saw_double_win} double wins (each +2)")

    print("== Baseline win-rate sanity (10k hands) ==")
    for name, fn in [("random", random_policy),
                     ("stick_on_17", stick_on_17_policy),
                     ("basic_strategy", basic_strategy_policy)]:
        m = evaluate_win_rate(fn, num_games=10_000, seed=42)
        print(f"  {name:14s}: win={m['win_rate']:.3f} mean_reward={m['mean_reward']:+.4f}")

    print("== Tiny training run (5k episodes, fixed eps) ==")
    Q, V, pi, _ = train_q_learning(5_000, REGIMES["epsilon_0.1"], seed=42)
    fn = make_greedy_policy_fn(Q)
    m = evaluate_win_rate(fn, num_games=5_000, seed=42)
    print(f"  Q-learning(5k): win={m['win_rate']:.3f} mean_reward={m['mean_reward']:+.4f}, |Q|={len(Q)}")
    print("smoke tests passed")


if __name__ == "__main__":
    _smoke_test()
