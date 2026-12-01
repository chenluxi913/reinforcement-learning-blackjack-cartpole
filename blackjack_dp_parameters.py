import csv

import numpy as np

from blackjack_dp_experiment import evaluate_blackjack_policy
from cartpole_policy_iteration import policy_iteration
from cartpole_value_iteration import value_iteration


def main():
    with np.load("blackjack_model.npz") as model:
        transitions = model["transition_probabilities"]
        rewards = model["rewards"]
        states = model["states"]
        terminal_state = int(model["terminal_state"])

    evaluation_seeds = [500, 501, 502, 503, 504]
    episodes_per_seed = 10_000

    # The reference setting appears in both studies, so run it once.
    configurations = [
        ("gamma", 0.90, 1e-6),
        ("gamma", 0.95, 1e-6),
        ("reference", 0.99, 1e-6),
        ("tolerance", 0.99, 1e-2),
        ("tolerance", 0.99, 1e-4),
    ]

    algorithms = {
        "VI": value_iteration,
        "PI": policy_iteration,
    }

    # Build one reference policy per algorithm.
    reference_policies = {}

    for name, algorithm in algorithms.items():
        reference_result = algorithm(
            transition_probabilities=transitions,
            rewards=rewards,
            discount_factor=0.99,
            tolerance=1e-6,
        )
        reference_policies[name] = reference_result["policy"]

    summary_rows = []
    evaluation_rows = []

    print("Blackjack VI and PI parameter comparison")
    print(f"Evaluation seeds: {evaluation_seeds}")
    print(f"Episodes per evaluation seed: {episodes_per_seed:,}")
    print("Reference setting: gamma=0.99, tolerance=1e-6")

    for study, gamma, tolerance in configurations:
        print(
            f"\nStudy: {study} | "
            f"Gamma: {gamma} | "
            f"Tolerance: {tolerance}"
        )

        for name, algorithm in algorithms.items():
            result = algorithm(
                transition_probabilities=transitions,
                rewards=rewards,
                discount_factor=gamma,
                tolerance=tolerance,
            )

            if name == "VI":
                iterations = result["iterations"]
                evaluation_sweeps = ""
            else:
                iterations = result["policy_iterations"]
                evaluation_sweeps = int(result["evaluation_sweeps"].sum())

            policy_differences = np.count_nonzero(
                result["policy"][:terminal_state]
                != reference_policies[name][:terminal_state]
            )

            print(f"\nAlgorithm: {name}")

            evaluation = evaluate_blackjack_policy(
                policy=result["policy"],
                states=states,
                evaluation_seeds=evaluation_seeds,
                episodes_per_seed=episodes_per_seed,
            )

            mean_return = float(evaluation["mean_returns"].mean())
            std_return = float(evaluation["mean_returns"].std(ddof=1))

            summary_rows.append(
                {
                    "study": study,
                    "algorithm": name,
                    "gamma": gamma,
                    "tolerance": tolerance,
                    "converged": result["converged"],
                    "iterations": iterations,
                    "policy_evaluation_sweeps": evaluation_sweeps,
                    "planning_time_seconds": result["planning_time"],
                    "policy_differences_from_reference": policy_differences,
                    "mean_return": mean_return,
                    "std_across_evaluation_seeds": std_return,
                }
            )

            for seed, seed_return in zip(
                evaluation_seeds,
                evaluation["mean_returns"],
            ):
                evaluation_rows.append(
                    {
                        "study": study,
                        "algorithm": name,
                        "gamma": gamma,
                        "tolerance": tolerance,
                        "evaluation_seed": seed,
                        "mean_return": float(seed_return),
                    }
                )

            print(f"Converged: {result['converged']}")
            print(f"Iterations: {iterations}")
            if name == "PI":
                print(f"Policy-evaluation sweeps: {evaluation_sweeps}")
            print(f"Planning time: {result['planning_time']:.6f} s")
            print(
                f"Policy differences from reference: "
                f"{policy_differences}/{terminal_state}"
            )
            print(f"Mean return: {mean_return:.4f}")
            print(f"Std across evaluation seeds: {std_return:.4f}")

    with open("blackjack_dp_parameter_summary.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    with open("blackjack_dp_parameter_evaluations.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=evaluation_rows[0].keys())
        writer.writeheader()
        writer.writerows(evaluation_rows)

    print("\nSaved: blackjack_dp_parameter_summary.csv")
    print("Saved: blackjack_dp_parameter_evaluations.csv")


if __name__ == "__main__":
    main()