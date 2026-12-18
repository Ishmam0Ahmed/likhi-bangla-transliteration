def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences (strings or lists)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(pred: str, refs) -> float:
    """Character error rate against the closest of several references."""
    return min(edit_distance(pred, r) / max(1, len(r)) for r in refs)
