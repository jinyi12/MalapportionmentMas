"""Check tree cuts on a two-by-three grid and reweighting on two outcomes."""

from itertools import combinations, product
from math import exp, lcm, log

import numpy as np

from analysis import reweight
from sampler import LEVELS, graph, random, sample

# The three cells in the first row are numbered 0, 1 and 2.
cells = tuple(range(6))
edges = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
area = (1, 4, 1, 4, 1, 4)


def component(vertices, links):
    seen = {min(vertices)}
    for _ in vertices:
        for i, j in links:
            if i in seen or j in seen:
                seen.update((i, j))
    return tuple(sorted(seen))


def trees(block):
    inside = [(i, j) for i, j in edges if i in block and j in block]
    return [t for t in combinations(inside, len(block) - 1) if component(block, t) == block]


def blocks(labels):
    return tuple(tuple(i for i in cells if labels[i] == j) for j in sorted(set(labels)))


def exact(k, lo, hi, tilt):
    maps, weights, log_scores = [], [], []
    for labels in product(range(k), repeat=len(cells)):
        if sorted(set(labels)) != list(range(k)):
            continue
        parts = blocks(labels)
        if sorted(parts) != list(parts) or any(not lo <= len(b) <= hi for b in parts):
            continue
        count = np.prod([len(trees(b)) for b in parts])
        if not count:
            continue
        e = d = 0
        for b in parts:
            r = sum(area[i] for i in b if i % 2) / sum(area[i] for i in b)
            e += (len(b) * k / 6 - 1 + r / 2) ** 2
            d += abs(len(b) / 6 - 1 / k) / 2
        maps.append(parts)
        log_scores.append(-5 * e + tilt * d)
        weights.append(count * exp(log_scores[-1]))
    pi = np.array(weights) / sum(weights)
    q = np.zeros((len(pi), len(pi)))
    for i, parts in enumerate(maps):
        for u, v in edges:
            rest = [b for b in parts if u not in b and v not in b]
            if len(rest) != k - 2:
                continue
            union = tuple(x for x in cells if all(x not in b for b in rest))
            options = trees(union)
            for t in options:
                for cut in t:
                    a = component(union, set(t) - {cut})
                    b = tuple(x for x in union if x not in a)
                    if not (lo <= len(a) <= hi and lo <= len(b) <= hi):
                        continue
                    j = maps.index(tuple(sorted(rest + [a, b])))
                    if i != j:
                        q[i, j] += min(1, exp(log_scores[j] - log_scores[i])) / (
                            len(edges) * len(options) * len(t))
        q[i, i] = 1 - sum(q[i])
    flow = pi[:, None] * q
    assert q.min() >= 0 and np.allclose(flow, flow.T, atol=1e-14, rtol=0)
    assert np.allclose(pi @ q, pi, atol=1e-14, rtol=0)
    return maps, pi


def check(k, lo, hi, tilt):
    maps, pi = exact(k, lo, hi, tilt)
    assert len(maps) == {2: 9, 3: 19}[k]
    start = tuple(i // 3 if k == 2 else i % 3 for i in cells)
    g = graph(start, (1,) * 6, area, edges, (lo, hi))
    draws = np.vstack([np.asarray(sample(g, g.initial, random.key(491 + j), 0.5, tilt,
                                        steps=101_000, warmup=1000, thin=1))
                       for j in range(4)])
    labels, counts = np.unique(draws, axis=0, return_counts=True)
    by_map = {blocks(row): count for row, count in zip(labels, counts)}
    assert set(by_map) == set(maps)
    freq = np.array([by_map[p] for p in maps]) / len(draws)
    distance = abs(freq - pi).sum() / 2
    print(k, "seats,", len(maps), "maps, tilt", tilt, "empirical distance", distance)
    assert distance < 0.025
    if k == 2 and tilt == 0:
        probability = {parts[0]: p for parts, p in zip(maps, pi)}
        assert np.isclose(probability[0, 3], 4 * probability[0, 1])
        for p, exact_p, observed in zip(maps, pi, freq):
            print(p, f"{exact_p:.6f}", f"{observed:.6f}")


def check_reweighting():
    # Two equiprobable outcomes at ±h give odds of 2**j after j tilts.
    h = log(2) / (2 * LEVELS.step)
    totals = [1 + 2**j for j in range(len(LEVELS))]
    n = lcm(*totals)
    x = np.full((len(LEVELS), n), h)
    for row, total in zip(x, totals):
        row[:n // total] = -h
    # Translating the upper outcome onto the threshold also checks ties.
    probabilities = reweight(np.stack((x, x - h)), 0.0)
    np.testing.assert_allclose(probabilities, 0.5, rtol=0, atol=1e-12)


if __name__ == "__main__":
    check_reweighting()
    assert len(trees(cells)) == 15
    check(2, 2, 4, 0)
    check(3, 1, 3, 0)
    check(2, 2, 4, 12)
