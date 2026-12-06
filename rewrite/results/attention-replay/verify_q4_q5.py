"""Check the replay controls and the finite examples used in the value-error derivation."""
import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path


def verify_channels(noisy_path, perfect_path):
    noisy, perfect = [json.loads(path.read_text()) for path in (noisy_path, perfect_path)]
    assert noisy["args"]["fixed_speaker"] == 0.75 and perfect["args"]["fixed_speaker"] == 1
    for run in (noisy, perfect):
        assert run["args"]["k"] == 3 and run["args"]["ratio"] == 0.8
        reference = run["methods"]["none"]
        column = reference["cols"].index("emitted_message_matches_original_goal")
        for entry in run["methods"].values():
            for key in ("final", "curve"):
                def emitted(data):
                    if key == "final":
                        return [row[column] for row in data]
                    return [[row[column] for row in seed] for seed in data]
                assert emitted(entry[key]) == emitted(reference[key])
        for seed in run["methods"]["canon"]["cooc"]:
            for _, counts in seed:
                assert sum(sum(row) for row in counts) > 0
                assert all(count == 0 for i, row in enumerate(counts)
                           for j, count in enumerate(row) if i != j)
    perfect_arms = perfect["methods"]
    assert perfect_arms["consistent"] == perfect_arms["canon_rel"] == perfect_arms["canon"]
    noisy_arms = noisy["methods"]
    assert all(0 < row[-1] < 1 for row in noisy_arms["none"]["final"])
    assert any(sum(row) > row[index] for seed in noisy_arms["consistent"]["cooc"]
               for _, counts in seed for index, row in enumerate(counts))


def verify_values():
    q = Fraction(3, 4)
    channel = [[q * (goal == word) + (1 - q) / 3 for word in range(3)] for goal in range(3)]
    for prior in [(Fraction(1, 3),) * 3, (Fraction(1, 20), Fraction(9, 20), Fraction(1, 2))]:
        for word in range(3):
            joint = [prob * channel[goal][word] for goal, prob in enumerate(prior)]
            posterior = [mass / sum(joint) for mass in joint]
            if word == 0:
                expected = Fraction(5, 6) if prior[0] == Fraction(1, 3) else Fraction(10, 29)
                assert posterior[word] == expected
            for values in product((-2, 0, 1, 3), repeat=3):
                noisy = sum(prob * val for prob, val in zip(posterior, values))
                canonical = values[word]
                spread = max(abs(val - canonical) for val in values)
                assert abs(noisy - canonical) <= (1 - posterior[word]) * spread
                def risk(fit):
                    return sum(prob * (val - fit) ** 2 for prob, val in zip(posterior, values))
                assert risk(canonical) - risk(noisy) == (canonical - noisy) ** 2
    assert 1 - Fraction(5, 6) == Fraction(1, 6)
    assert Fraction(9, 10) - Fraction(5, 6) == Fraction(1, 15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("noisy", type=Path)
    parser.add_argument("perfect", type=Path)
    args = parser.parse_args()
    verify_channels(args.noisy, args.perfect)
    verify_values()
    print("Replay and evaluation channel checks passed. Exact value examples and bounds passed.")
