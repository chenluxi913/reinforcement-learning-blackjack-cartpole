import numpy as np
import gymnasium as gym

from cartpole_policy_iteration import policy_iteration
from cartpole_value_iteration import value_iteration


def evaluate_blackjack_policy(
    policy,
    states,
    evaluation_seeds,
    episodes_per_seed=10_000,
):
    env = gym.make("Blackjack-v1")

    state_to_index = {
        tuple(int(value) for value in state): index
        for index, state in enumerate(states)
    }

    mean_returns = []
    win_rates = []
    draw_rates = []
    loss_rates = []

    for seed in evaluation_seeds:
        episode_returns = []

        for episode in range(episodes_per_seed):
            if episode == 0:
                observation, _ = env.reset(seed=seed)
            else:
                observation, _ = env.reset()

            terminated = False
            truncated = False
            episode_return = 0.0

            while not (terminated or truncated):
                state = (
                    int(observation[0]),
                    int(observation[1]),
                    int(observation[2]),
                )

                state_index = state_to_index[state]
                action = int(policy[state_index])

                observation, reward, terminated, truncated, _ = env.step(action)
                episode_return += reward

            episode_returns.append(episode_return)

        returns = np.array(episode_returns, dtype=np.float64)

        mean_returns.append(returns.mean())
        win_rates.append(np.mean(returns > 0))
        draw_rates.append(np.mean(returns == 0))
        loss_rates.append(np.mean(returns < 0))

        print(
            f"Evaluation seed: {seed} | "
            f"Mean return: {returns.mean():.4f} | "
            f"Win rate: {np.mean(returns > 0):.2%}"
        )

    env.close()

    return {
        "mean_returns": np.array(mean_returns),
        "win_rates": np.array(win_rates),
        "draw_rates": np.array(draw_rates),
        "loss_rates": np.array(loss_rates),
    }


def main():
    model_path = "blackjack_model.npz"

    with np.load(model_path) as model:
        transitions = model["transition_probabilities"]
        rewards = model["rewards"]
        states = model["states"]
        terminal_state = int(model["terminal_state"])
        construction_time = float(model["construction_time"])

    discount_factor = 0.99
    tolerance = 1e-6
    evaluation_seeds = [200, 201, 202, 203, 204]
    episodes_per_seed = 10_000

    print("Blackjack VI and PI")
    print(f"Nonterminal states: {len(states)}")
    print(f"Model construction time: {construction_time:.4f} s")
    print(f"Discount factor: {discount_factor}")
    print(f"Tolerance: {tolerance}")
    print(f"Evaluation seeds: {evaluation_seeds}")
    print(f"Evaluation episodes per seed: {episodes_per_seed:,}")

    vi_result = value_iteration(
        transition_probabilities=transitions,
        rewards=rewards,
        discount_factor=discount_factor,
        tolerance=tolerance,
    )

    pi_result = policy_iteration(
        transition_probabilities=transitions,
        rewards=rewards,
        discount_factor=discount_factor,
        tolerance=tolerance,
    )

    for name, result in [("VI", vi_result), ("PI", pi_result)]:
        print(f"\nAlgorithm: {name}")
        print(f"Converged: {result['converged']}")
        print(f"Planning time: {result['planning_time']:.6f} s")

        if name == "VI":
            print(f"Iterations: {result['iterations']}")
            print(f"Final delta: {result['deltas'][-1]:.8f}")
        else:
            print(f"Policy iterations: {result['policy_iterations']}")
            print(
                "Total policy-evaluation sweeps: "
                f"{result['evaluation_sweeps'].sum()}"
            )
            print(f"Policy changes: {result['policy_changes']}")

        print("\nPolicy evaluation")

        evaluation = evaluate_blackjack_policy(
            policy=result["policy"],
            states=states,
            evaluation_seeds=evaluation_seeds,
            episodes_per_seed=episodes_per_seed,
        )

        print(f"Mean return: {evaluation['mean_returns'].mean():.4f}")
        print(
            "Std across evaluation seeds: "
            f"{evaluation['mean_returns'].std(ddof=1):.4f}"
        )
        print(f"Mean win rate: {evaluation['win_rates'].mean():.2%}")
        print(f"Mean draw rate: {evaluation['draw_rates'].mean():.2%}")
        print(f"Mean loss rate: {evaluation['loss_rates'].mean():.2%}")

        np.savez_compressed(
            f"blackjack_{name.lower()}_policy.npz",
            policy=result["policy"],
            values=result["values"],
            states=states,
            discount_factor=discount_factor,
            tolerance=tolerance,
            evaluation_seeds=np.array(evaluation_seeds),
            evaluation_returns=evaluation["mean_returns"],
        )

    differences = np.count_nonzero(
        vi_result["policy"][:terminal_state]
        != pi_result["policy"][:terminal_state]
    )

    print(
        f"\nDifferent actions in nonterminal states: "
        f"{differences}/{terminal_state}"
    )

    np.savetxt(
        "blackjack_vi_deltas.csv",
        vi_result["deltas"],
        delimiter=",",
        header="delta",
        comments="",
    )

    pi_convergence = np.column_stack(
        (
            np.arange(1, pi_result["policy_iterations"] + 1),
            pi_result["policy_changes"],
            pi_result["evaluation_sweeps"],
            pi_result["evaluation_deltas"],
        )
    )

    np.savetxt(
        "blackjack_pi_convergence.csv",
        pi_convergence,
        delimiter=",",
        header="iteration,policy_changes,evaluation_sweeps,evaluation_delta",
        comments="",
        fmt=["%d", "%d", "%d", "%.10f"],
    )

    print("\nSaved Blackjack policies and convergence data.")


if __name__ == "__main__":
    main()