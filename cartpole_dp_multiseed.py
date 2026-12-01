import csv
from pathlib import Path

import numpy as np

from cartpole_policy_iteration import policy_iteration
from cartpole_transition_model import build_transition_model
from cartpole_value_iteration import evaluate_policy, value_iteration


def save_vi_convergence(path, deltas):
    iterations = np.arange(1, len(deltas) + 1)
    data = np.column_stack((iterations, deltas))

    np.savetxt(
        path,
        data,
        delimiter=",",
        header="iteration,delta",
        comments="",
        fmt=["%d", "%.12g"],
    )


def save_pi_convergence(path, result):
    iterations = np.arange(1, result["policy_iterations"] + 1)
    data = np.column_stack(
        (
            iterations,
            result["policy_changes"],
            result["evaluation_sweeps"],
            result["evaluation_deltas"],
        )
    )

    np.savetxt(
        path,
        data,
        delimiter=",",
        header="iteration,policy_changes,evaluation_sweeps,evaluation_delta",
        comments="",
        fmt=["%d", "%d", "%d", "%.12g"],
    )


def main():
    grids = {
        "coarse": (3, 3, 6, 12),
        "fine_velocity": (3, 5, 6, 12),
    }

    trajectory_seeds = [42, 43, 44, 45, 46]
    sampling_seeds = [142, 143, 144, 145, 146]
    evaluation_seeds = [2000, 2001, 2002, 2003, 2004]

    n_episodes = 5_000
    samples_per_action = 20
    episodes_per_seed = 500
    discount_factor = 0.99
    tolerance = 1e-6

    output_dir = Path("cartpole_dp_multiseed_results")
    output_dir.mkdir(exist_ok=True)

    summary_rows = []

    print("CartPole DP multiseed experiment")
    print(f"Trajectory seeds: {trajectory_seeds}")
    print(f"Stratified sampling seeds: {sampling_seeds}")
    print(f"Evaluation seeds: {evaluation_seeds}")
    print(f"Evaluation episodes per seed: {episodes_per_seed}")
    print(f"Discount factor: {discount_factor}")
    print(f"Tolerance: {tolerance}")

    for grid_name, bins in grids.items():
        print(f"\nGrid: {grid_name} {bins}")

        for trajectory_seed, sampling_seed in zip(
            trajectory_seeds,
            sampling_seeds,
        ):
            print(
                f"\nBuilding model | "
                f"Trajectory seed: {trajectory_seed} | "
                f"Sampling seed: {sampling_seed}"
            )

            model = build_transition_model(
                bins=bins,
                n_episodes=n_episodes,
                trajectory_seed=trajectory_seed,
                samples_per_action=samples_per_action,
                sampling_seed=sampling_seed,
            )

            transitions = model["transition_probabilities"]
            rewards = model["rewards"]
            terminal_state = model["terminal_state"]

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

            differences = np.count_nonzero(
                vi_result["policy"][:terminal_state]
                != pi_result["policy"][:terminal_state]
            )

            save_vi_convergence(
                output_dir / f"{grid_name}_vi_seed_{trajectory_seed}.csv",
                vi_result["deltas"],
            )

            save_pi_convergence(
                output_dir / f"{grid_name}_pi_seed_{trajectory_seed}.csv",
                pi_result,
            )

            for algorithm, result in [
                ("VI", vi_result),
                ("PI", pi_result),
            ]:
                print(f"\nEvaluating {algorithm}")

                evaluation = evaluate_policy(
                    policy=result["policy"],
                    bins=bins,
                    evaluation_seeds=evaluation_seeds,
                    episodes_per_seed=episodes_per_seed,
                )

                mean_return = float(evaluation["mean_returns"].mean())

                iterations = (
                    result["iterations"]
                    if algorithm == "VI"
                    else result["policy_iterations"]
                )

                sweeps = (
                    ""
                    if algorithm == "VI"
                    else int(result["evaluation_sweeps"].sum())
                )

                row = {
                    "grid": grid_name,
                    "trajectory_seed": trajectory_seed,
                    "sampling_seed": sampling_seed,
                    "algorithm": algorithm,
                    "converged": result["converged"],
                    "iterations": iterations,
                    "evaluation_sweeps": sweeps,
                    "model_time_seconds": model["construction_time"],
                    "planning_time_seconds": result["planning_time"],
                    "mean_evaluation_return": mean_return,
                    "policy_differences": differences,
                    "random_steps": model["random_steps"],
                    "additional_steps": model["additional_steps"],
                }
                summary_rows.append(row)

                print(
                    f"{algorithm} | "
                    f"Converged: {result['converged']} | "
                    f"Iterations: {iterations} | "
                    f"Mean return: {mean_return:.2f} | "
                    f"Planning time: {result['planning_time']:.4f} s"
                )

            print(f"VI/PI policy differences: {differences}/{terminal_state}")

    summary_path = output_dir / "summary.csv"

    with summary_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSaved summary to: {summary_path}")
    print(f"Saved individual convergence files to: {output_dir}")


if __name__ == "__main__":
    main()