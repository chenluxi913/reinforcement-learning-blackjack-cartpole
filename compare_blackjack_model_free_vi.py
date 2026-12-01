from pathlib import Path
import csv

import gymnasium as gym
import numpy as np

from cartpole_value_iteration import value_iteration


MODEL_PATH = Path("blackjack_model.npz")
MODEL_FREE_DIR = Path("blackjack_checkpoint_results")
OUTPUT_DIR = Path("blackjack_vi_comparison_results")

TRAINING_SEEDS = [51, 52, 53, 54, 55]
EVALUATION_SEEDS = [300, 301, 302, 303, 304]
EPISODES_PER_EVALUATION_SEED = 10_000

DISCOUNT_FACTOR = 0.99
TOLERANCE = 1e-6


def load_vi_policy():
    """Construct the VI policy on the saved Blackjack model."""
    with np.load(MODEL_PATH) as model:
        transitions = model["transition_probabilities"]
        rewards = model["rewards"]
        states = model["states"]
        terminal_state = int(model["terminal_state"])

    result = value_iteration(
        transition_probabilities=transitions,
        rewards=rewards,
        discount_factor=DISCOUNT_FACTOR,
        tolerance=TOLERANCE,
    )

    if not result["converged"]:
        raise RuntimeError("VI did not reach its stopping criterion.")

    policy = np.asarray(result["policy"], dtype=int)

    # The model uses indices [0, terminal_state) for nonterminal states.
    nonterminal_states = np.asarray(states[:terminal_state])
    nonterminal_actions = policy[:terminal_state]

    if len(nonterminal_states) != terminal_state:
        raise ValueError(
            "The number of saved states does not match terminal_state."
        )

    state_to_action = {}

    for state, action in zip(nonterminal_states, nonterminal_actions):
        state_key = tuple(int(value) for value in state)

        if len(state_key) != 3:
            raise ValueError(f"Unexpected state format: {state_key}")

        if action not in (0, 1):
            raise ValueError(f"Unexpected VI action: {action}")

        if state_key in state_to_action:
            raise ValueError(f"Duplicate model state: {state_key}")

        state_to_action[state_key] = int(action)

    return nonterminal_states, nonterminal_actions, state_to_action


def compare_q_table(q_table, states, vi_actions):
    """Compare greedy Q-table actions with VI on model states."""
    learned_actions = []

    for state in states:
        state_key = tuple(int(value) for value in state)

        # np.argmax selects the first action when Q-values are tied,
        # matching the existing greedy evaluation function.
        action = int(np.argmax(q_table[state_key]))
        learned_actions.append(action)

    learned_actions = np.asarray(learned_actions)
    differences = int(np.count_nonzero(learned_actions != vi_actions))
    agreement = float(np.mean(learned_actions == vi_actions))

    return differences, agreement


def evaluate_vi_policy(state_to_action, evaluation_seed):
    """Evaluate the VI policy in the original Blackjack environment."""
    env = gym.make("Blackjack-v1")
    returns = []

    try:
        for episode in range(EPISODES_PER_EVALUATION_SEED):
            if episode == 0:
                state, _ = env.reset(seed=evaluation_seed)
            else:
                state, _ = env.reset()

            terminated = False
            truncated = False
            total_reward = 0.0

            while not (terminated or truncated):
                state_key = tuple(int(value) for value in state)

                if state_key not in state_to_action:
                    raise KeyError(
                        f"Environment state {state_key} is not present "
                        "in the saved Blackjack model."
                    )

                action = state_to_action[state_key]

                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward

            returns.append(total_reward)
    finally:
        env.close()

    return float(np.mean(returns))


def save_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    states, vi_actions, state_to_action = load_vi_policy()
    n_states = len(states)

    print("Blackjack model-free and VI policy comparison")
    print(f"Nonterminal model states: {n_states}")
    print(f"VI discount factor: {DISCOUNT_FACTOR}")
    print(f"VI tolerance: {TOLERANCE}")
    print(f"Training seeds: {TRAINING_SEEDS}")

    comparison_rows = []

    for algorithm, prefix in [
        ("Q-Learning", "q_learning"),
        ("SARSA", "sarsa"),
    ]:
        agreements = []

        print(f"\nAlgorithm: {algorithm}")

        for seed in TRAINING_SEEDS:
            model_path = MODEL_FREE_DIR / f"{prefix}_seed_{seed}.npz"

            with np.load(model_path) as saved:
                q_table = saved["q_table"]

            differences, agreement = compare_q_table(
                q_table,
                states,
                vi_actions,
            )

            agreements.append(agreement)

            comparison_rows.append({
                "algorithm": algorithm,
                "training_seed": seed,
                "different_actions": differences,
                "nonterminal_states": n_states,
                "agreement_fraction": agreement,
            })

            print(
                f"Seed {seed} | "
                f"Different actions: {differences}/{n_states} | "
                f"Agreement: {agreement:.2%}"
            )

        print(
            f"Mean agreement: {np.mean(agreements):.2%} | "
            f"Sample SD: {np.std(agreements, ddof=1):.2%}"
        )

    vi_evaluation_rows = []
    vi_returns = []

    print("\nVI evaluation")
    print(f"Evaluation seeds: {EVALUATION_SEEDS}")
    print(f"Episodes per seed: {EPISODES_PER_EVALUATION_SEED:,}")

    for seed in EVALUATION_SEEDS:
        mean_return = evaluate_vi_policy(state_to_action, seed)
        vi_returns.append(mean_return)

        vi_evaluation_rows.append({
            "algorithm": "VI",
            "evaluation_seed": seed,
            "episodes": EPISODES_PER_EVALUATION_SEED,
            "mean_return": mean_return,
        })

        print(
            f"Evaluation seed {seed} | "
            f"Mean return: {mean_return:.4f}"
        )

    print(f"VI mean return: {np.mean(vi_returns):.4f}")
    print(
        "Sample SD across VI evaluation seeds: "
        f"{np.std(vi_returns, ddof=1):.4f}"
    )

    comparison_path = OUTPUT_DIR / "policy_comparison.csv"
    evaluation_path = OUTPUT_DIR / "vi_evaluation.csv"

    save_csv(comparison_path, comparison_rows)
    save_csv(evaluation_path, vi_evaluation_rows)

    print(f"\nSaved: {comparison_path}")
    print(f"Saved: {evaluation_path}")


if __name__ == "__main__":
    main()