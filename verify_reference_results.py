"""Check saved paper results without running training (Python standard library only)."""
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "reference_results"


def rows(path):
    with (ROOT / path).open(newline="") as f:
        return list(csv.DictReader(f))


def final_models(path, algo=None):
    grouped = defaultdict(list)
    for row in rows(path):
        if algo is None or row["algorithm"] == algo:
            grouped[row["training_seed"]].append(float(row["mean_return"]))
    return [st.mean(grouped[key]) for key in sorted(grouped)]


def threshold(path, column, xcolumn, threshold):
    grouped = defaultdict(list)
    for row in rows(path):
        grouped[row["training_seed"]].append(row)
    hits = []
    for seed, group in sorted(grouped.items()):
        group.sort(key=lambda x: int(x[xcolumn]))
        match = next((x for x in group if float(x[column]) >= threshold), None)
        if match:
            hits.append((seed, int(match[xcolumn]), int(match.get("interactions") or 0)))
        else:
            print(f"  seed {seed}: threshold not reached")
    return hits


def show(label, x):
    print(f"{label}: n={len(x)} mean={st.mean(x):.4f} sample_sd={st.stdev(x):.4f}")


def main():
    fine_angle = rows("cartpole_part1_fine_angle_models.csv")
    show("CartPole fine-angle reconstructed rerun", [float(x["mean_evaluation_return"]) for x in fine_angle])
    for a in ("Q-Learning", "SARSA"):
        show("Blackjack final " + a, final_models("blackjack_checkpoint_results/final_evaluation.csv", a))
    for name, filename in (("Q-Learning", "cartpole_q_tuned_results"), ("SARSA", "cartpole_sarsa_tuned_results")):
        show("CartPole final " + name, final_models(filename + "/final_evaluation.csv"))
        hits = threshold(filename + "/checkpoints.csv", "mean_return", "episode", 400)
        print("  first checkpoint >= 400:", hits)
        show("  interactions among reached", [x[2] for x in hits])
    for a in ("DQN", "Double DQN"):
        show("DQN 500k final " + a, final_models("cartpole_dqn_500k/final_evaluations.csv", a))
    grouped = defaultdict(list)
    for row in rows("cartpole_dp_multiseed_results/summary.csv"):
        if row["algorithm"] == "VI":
            grouped[row["grid"]].append(float(row["model_time_seconds"]))
    for name, values in grouped.items():
        show("CartPole model construction " + name, values)
    sensitivity = defaultdict(list)
    for row in rows("cartpole_sarsa_sensitivity_results/model_results.csv"):
        key = (row["study"], row["learning_rate"], row["epsilon_decay_episodes"])
        sensitivity[key].append(float(row["mean_evaluation_return"]))
    for key, values in sorted(sensitivity.items()):
        if len(values) != 5:
            raise ValueError(f"Expected five SARSA models for {key}, found {len(values)}")
        show("SARSA sensitivity " + str(key), values)
    print("NOTE: Fine-angle CSV is a reconstructed rerun, not the original historical file.")
    print("NOTE: Complete SARSA sensitivity CSVs were supplied after the original archive; their run provenance is unconfirmed.")


if __name__ == "__main__":
    main()
