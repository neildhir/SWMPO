"""Comparing sequences of mode sequences."""
from itertools import permutations
import math


def _get_levenshtein(a: list[int], b: list[int]) -> float:
    """Levenshtein distance."""
    # Adapted from Wikipedia
    m = len(a)
    n = len(b)

    # d is an m by n array of zeros
    d = [
        [0 for _ in range(n+1)]
        for _ in range(m+1)
    ]
    for i in range(m+1):
        d[i][0] = i

    for j in range(n+1):
        d[0][j] = j

    for j in range(1, n+1):
        for i in range(1, m+1):
            if a[i-1] == b[j-1]:
                substitutionCost = 0
            else:
                substitutionCost = 1

            d[i][j] = min(
                d[i-1][j] + 1,                   # deletion
                d[i][j-1] + 1,                   # insertion
                d[i-1][j-1] + substitutionCost)  # substitution

    return d[m][n]


def get_error(visited_states: list[int], ground_truth: list[int]) -> float:
    """Levenshtein distance."""
    return _get_levenshtein(visited_states, ground_truth)


def get_best_permutation(
    sequence: list[int],
    ground_truth: list[int],
    initial_state: int,
) -> list[int]:
    """Returns a sequence `new` with the property that `new[i] = perm[sequence[i]]`,
    where `perm` is a permutation of the mode indices that preserves the initial
    mode. The permutation is such that the returned sequence has the minimum
    error.

    That is, if we have a sequence `[1, 2, 3, 2, 4]`, we could return
    `[1, 3, 2, 3, 4]`.
    """
    non_initials = list(set(sequence) - set([initial_state]))
    best_error = math.inf
    best_sequence = sequence
    for permutation in permutations(non_initials):
        perm = {
            original: new
            for original, new in zip(non_initials, permutation)
        }
        perm[initial_state] = initial_state
        new_sequence = [
            perm[original]
            for original in sequence
        ]
        new_error = get_error(
            new_sequence,
            ground_truth,
        )
        if new_error < best_error:
            best_error = new_error
            best_sequence = new_sequence
    return best_sequence
