from functools import lru_cache


# Card 1 represents an ace. Cards 10, J, Q, and K all have value 10.
CARD_PROBABILITIES = {
    1: 1 / 13,
    2: 1 / 13,
    3: 1 / 13,
    4: 1 / 13,
    5: 1 / 13,
    6: 1 / 13,
    7: 1 / 13,
    8: 1 / 13,
    9: 1 / 13,
    10: 4 / 13,
}

DEALER_OUTCOMES = (17, 18, 19, 20, 21, "bust")


def add_card(total, usable_ace, card):
    """Return the new total and usable-ace status after drawing a card."""
    if card == 1 and total + 11 <= 21:
        total += 11
        usable_ace = True
    else:
        total += card

    if total > 21 and usable_ace:
        total -= 10
        usable_ace = False

    return total, usable_ace


@lru_cache(maxsize=None)
def dealer_distribution(total, usable_ace):
    """Return probabilities for dealer outcomes 17 through 21 and bust."""
    if total > 21:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    if total >= 17:
        probabilities = [0.0] * len(DEALER_OUTCOMES)
        probabilities[total - 17] = 1.0
        return tuple(probabilities)

    probabilities = [0.0] * len(DEALER_OUTCOMES)

    for card, card_probability in CARD_PROBABILITIES.items():
        next_total, next_usable_ace = add_card(total, usable_ace, card)
        next_distribution = dealer_distribution(next_total, next_usable_ace)

        for index, probability in enumerate(next_distribution):
            probabilities[index] += card_probability * probability

    return tuple(probabilities)


def dealer_distribution_from_upcard(upcard):
    """Calculate dealer outcomes after accounting for the hidden card."""
    total, usable_ace = add_card(0, False, upcard)
    probabilities = [0.0] * len(DEALER_OUTCOMES)

    for hidden_card, card_probability in CARD_PROBABILITIES.items():
        next_total, next_usable_ace = add_card(total, usable_ace, hidden_card)
        next_distribution = dealer_distribution(next_total, next_usable_ace)

        for index, probability in enumerate(next_distribution):
            probabilities[index] += card_probability * probability

    return tuple(probabilities)


def main():
    upcard = 10
    distribution = dealer_distribution_from_upcard(upcard)

    print("Blackjack dealer outcome distribution")
    print(f"Dealer visible card: {upcard}")

    for outcome, probability in zip(DEALER_OUTCOMES, distribution):
        print(f"Outcome {outcome}: {probability:.6f}")

    print(f"Probability sum: {sum(distribution):.6f}")


if __name__ == "__main__":
    main()