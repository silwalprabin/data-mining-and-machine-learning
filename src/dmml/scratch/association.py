"""Apriori, FP-Growth and association rules."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import pandas as pd


def _minimum_count(min_support, n):
    # a tiny allowance stops 0.2 * 5 = 1.0000000000000002 style surprises
    return min_support * n - 1e-9


def apriori(baskets, min_support=0.05, trace=None):
    """Frequent itemsets as ``{frozenset: support}``.

    Pass a list as ``trace`` to collect one row per level: size, candidates
    counted and candidates kept.
    """
    baskets = [frozenset(b) for b in baskets]
    n = len(baskets)
    need = _minimum_count(min_support, n)
    candidates = {frozenset([i]) for b in baskets for i in b}
    frequent, size = {}, 1
    while candidates:
        counts = Counter(c for b in baskets for c in candidates if c <= b)
        kept = {c: k / n for c, k in counts.items() if k >= need}
        if trace is not None:
            trace.append({"size": size, "candidates": len(candidates), "frequent": len(kept)})
        frequent.update(kept)
        size += 1
        joined = {a | b for a, b in combinations(kept, 2) if len(a | b) == size}
        # pruning: every smaller subset must itself be frequent
        candidates = {c for c in joined if all(frozenset(s) in kept for s in combinations(c, size - 1))}
    return frequent


class _Node:
    __slots__ = ("children", "count", "item", "parent")

    def __init__(self, item, parent):
        self.item, self.parent, self.count, self.children = item, parent, 0, {}


def _build_tree(weighted, need):
    """Build an FP-tree from (items, count) pairs. Returns root and header table."""
    counts = Counter()
    for items, k in weighted:
        for i in items:
            counts[i] += k
    counts = {i: k for i, k in counts.items() if k >= need}
    root, header = _Node(None, None), defaultdict(list)
    for items, k in weighted:
        node = root
        for i in sorted((i for i in items if i in counts), key=lambda i: (-counts[i], i)):
            if i not in node.children:
                node.children[i] = _Node(i, node)
                header[i].append(node.children[i])
            node = node.children[i]
            node.count += k
    return root, header, counts


def fp_growth(baskets, min_support=0.05):
    """The same answer as :func:`apriori`, without generating candidates."""
    n = len(baskets)
    need = _minimum_count(min_support, n)
    frequent = {}

    def mine(weighted, suffix):
        _, header, counts = _build_tree(weighted, need)
        for item, k in counts.items():
            found = suffix | {item}
            frequent[found] = k / n
            paths = []  # everything that comes above this item in the tree
            for node in header[item]:
                path, up = [], node.parent
                while up.item is not None:
                    path.append(up.item)
                    up = up.parent
                if path:
                    paths.append((path, node.count))
            if paths:
                mine(paths, found)

    mine([(set(b), 1) for b in baskets], frozenset())
    return frequent


def association_rules(frequent, min_confidence=0.5, min_lift=0.0) -> pd.DataFrame:
    """All rules "if A then C" that pass both limits, strongest lift first."""
    rows = []
    for itemset, support in frequent.items():
        for r in range(1, len(itemset)):
            for left in combinations(sorted(itemset), r):
                a, c = frozenset(left), itemset - frozenset(left)
                confidence = support / frequent[a]
                lift = confidence / frequent[c]
                if confidence >= min_confidence - 1e-9 and lift >= min_lift - 1e-9:
                    rows.append((", ".join(sorted(a)), ", ".join(sorted(c)), support, confidence, lift,
                                 support - frequent[a] * frequent[c]))  # fmt: skip
    table = pd.DataFrame(rows, columns=["if", "then", "support", "confidence", "lift", "leverage"])
    return table.sort_values(["lift", "confidence", "if", "then"], ascending=[False, False, True, True], ignore_index=True)
