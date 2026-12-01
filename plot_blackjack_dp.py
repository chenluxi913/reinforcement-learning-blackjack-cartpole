import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


def plot_vi_convergence():
    deltas = np.atleast_1d(
        np.loadtxt(
            "blackjack_vi_deltas.csv",
            delimiter=",",
            skiprows=1,
        )
    )

    iterations = np.arange(1, len(deltas) + 1)

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.semilogy(
        iterations,
        deltas,
        marker="o",
        markersize=4,
    )
    ax.axhline(
        y=1e-6,
        color="red",
        linestyle="--",
        label="Tolerance",
    )

    ax.set_title("Blackjack Value Iteration")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Maximum value change")
    ax.set_xticks(iterations)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig("blackjack_vi_convergence.png", dpi=300)
    plt.close(fig)


def plot_pi_convergence():
    data = np.atleast_1d(
        np.genfromtxt(
            "blackjack_pi_convergence.csv",
            delimiter=",",
            names=True,
        )
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(
        data["iteration"],
        data["policy_changes"],
        marker="o",
    )

    ax.set_title("Blackjack Policy Iteration")
    ax.set_xlabel("Policy iteration")
    ax.set_ylabel("Number of policy changes")
    ax.set_xticks(data["iteration"])
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("blackjack_pi_convergence.png", dpi=300)
    plt.close(fig)


def plot_policy(usable_ace):
    with np.load("blackjack_vi_policy.npz") as result:
        states = result["states"]
        policy = result["policy"]

    state_to_index = {
        tuple(int(value) for value in state): index
        for index, state in enumerate(states)
    }

    player_sums = np.arange(12, 22)
    dealer_cards = np.arange(1, 11)

    policy_grid = np.zeros(
        (len(player_sums), len(dealer_cards)),
        dtype=np.int64,
    )

    for row, player_sum in enumerate(player_sums):
        for column, dealer_card in enumerate(dealer_cards):
            state = (
                int(player_sum),
                int(dealer_card),
                int(usable_ace),
            )
            policy_grid[row, column] = policy[state_to_index[state]]

    colors = ListedColormap(["#4C78A8", "#F58518"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], colors.N)

    fig, ax = plt.subplots(figsize=(6, 4.5))

    ax.imshow(
        policy_grid,
        origin="lower",
        aspect="auto",
        cmap=colors,
        norm=norm,
    )

    title = "Usable ace" if usable_ace else "No usable ace"
    ax.set_title(f"Blackjack VI and PI policy: {title}")
    ax.set_xlabel("Dealer visible card")
    ax.set_ylabel("Player sum")

    ax.set_xticks(np.arange(len(dealer_cards)))
    ax.set_xticklabels(["A"] + [str(card) for card in range(2, 11)])
    ax.set_yticks(np.arange(len(player_sums)))
    ax.set_yticklabels(player_sums)

    legend_items = [
        Patch(facecolor="#4C78A8", label="Stick"),
        Patch(facecolor="#F58518", label="Hit"),
    ]
    ax.legend(handles=legend_items, loc="upper center", ncol=2)

    fig.tight_layout()

    filename = (
        "blackjack_policy_usable_ace.png"
        if usable_ace
        else "blackjack_policy_no_usable_ace.png"
    )

    fig.savefig(filename, dpi=300)
    plt.close(fig)


def main():
    plot_vi_convergence()
    plot_pi_convergence()
    plot_policy(usable_ace=False)
    plot_policy(usable_ace=True)

    print("Saved: blackjack_vi_convergence.png")
    print("Saved: blackjack_pi_convergence.png")
    print("Saved: blackjack_policy_no_usable_ace.png")
    print("Saved: blackjack_policy_usable_ace.png")


if __name__ == "__main__":
    main()