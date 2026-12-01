import time

import numpy as np

from blackjack_dealer_model import (
    CARD_PROBABILITIES,
    DEALER_OUTCOMES,
    add_card,
    dealer_distribution_from_upcard,
)


def stick_reward(player_sum, dealer_upcard):
    """Calculate expected reward when the player sticks."""
    dealer_probabilities = dealer_distribution_from_upcard(dealer_upcard)
    expected_reward = 0.0

    for outcome, probability in zip(DEALER_OUTCOMES, dealer_probabilities):
        if outcome == "bust" or player_sum > outcome:
            reward = 1.0
        elif player_sum < outcome:
            reward = -1.0
        else:
            reward = 0.0

        expected_reward += probability * reward

    return expected_reward


def build_blackjack_model():
    start_time = time.perf_counter()

    # Represent hard totals 4–21 and usable-ace totals 12–21.
    states = []

    for player_sum in range(4, 22):
        for dealer_upcard in range(1, 11):
            states.append((player_sum, dealer_upcard, 0))

            if player_sum >= 12:
                states.append((player_sum, dealer_upcard, 1))

    state_to_index = {state: index for index, state in enumerate(states)}

    n_nonterminal_states = len(states)
    terminal_state = n_nonterminal_states
    n_states = n_nonterminal_states + 1
    n_actions = 2

    transition_probabilities = np.zeros(
        (n_states, n_actions, n_states),
        dtype=np.float64,
    )
    rewards = np.zeros((n_states, n_actions), dtype=np.float64)

    for state, state_index in state_to_index.items():
        player_sum, dealer_upcard, usable_ace = state

        # Action 0: stick. The episode ends after the dealer plays.
        transition_probabilities[state_index, 0, terminal_state] = 1.0
        rewards[state_index, 0] = stick_reward(player_sum, dealer_upcard)

        # Action 1: hit. Enumerate every possible card value.
        for card, probability in CARD_PROBABILITIES.items():
            next_sum, next_usable_ace = add_card(
                player_sum,
                bool(usable_ace),
                card,
            )

            if next_sum > 21:
                transition_probabilities[state_index, 1, terminal_state] += probability
                rewards[state_index, 1] -= probability
            else:
                next_state = (
                    next_sum,
                    dealer_upcard,
                    int(next_usable_ace),
                )
                next_index = state_to_index[next_state]
                transition_probabilities[state_index, 1, next_index] += probability

    # Terminal state is absorbing and has zero future reward.
    transition_probabilities[terminal_state, :, terminal_state] = 1.0

    row_sums = transition_probabilities.sum(axis=2)

    if not np.allclose(row_sums, 1.0):
        raise ValueError("Transition probabilities do not sum to 1.")

    construction_time = time.perf_counter() - start_time

    return {
        "transition_probabilities": transition_probabilities,
        "rewards": rewards,
        "states": np.array(states, dtype=np.int64),
        "terminal_state": terminal_state,
        "construction_time": construction_time,
    }


def main():
    model = build_blackjack_model()

    output_path = "blackjack_model.npz"

    np.savez_compressed(
        output_path,
        **model,
    )

    print("Blackjack transition model")
    print(f"Nonterminal states: {len(model['states'])}")
    print(f"Terminal state index: {model['terminal_state']}")
    print(f"Transition array shape: {model['transition_probabilities'].shape}")
    print(f"Reward array shape: {model['rewards'].shape}")
    print(f"Model construction time: {model['construction_time']:.4f} s")
    print("Probability row-sum check: passed")
    print(f"Expected stick reward for player 20, dealer 10: {stick_reward(20, 10):.6f}")
    print(f"Saved model to: {output_path}")


if __name__ == "__main__":
    main()