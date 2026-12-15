"""Run python sampler.py to regenerate the map draws and Sarawak trajectories."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
STATES = ("Selangor", "Sarawak")
ALLOWANCES = (25, 50)
CHAINS = 8
LEVELS = range(0, 301, 60)
STEPS, WARMUP, THIN = 120_000, 24_000, 10
SEED = 20261215


class Graph(NamedTuple):
    initial: np.ndarray
    pop: np.ndarray
    area: np.ndarray
    rural: np.ndarray
    edges: np.ndarray
    neighbours: np.ndarray
    k: int
    lo: int
    hi: int


def graph(initial, pop, area, edges, bounds=None):
    # Use the lowest vertex in a block as its label, including in the initial map.
    _, first, group = np.unique(initial, return_index=True, return_inverse=True)
    initial = first[group].astype(np.int32)
    n = len(initial)
    if n > 256:
        raise ValueError("Saved assignments use one byte per vertex.")
    pop = np.asarray(pop, dtype=np.int64)
    area = np.asarray(area, dtype=float)
    assert len(pop) == len(area) == n and (pop > 0).all() and (area > 0).all()
    assert all(0 <= i < j < n for i, j in edges) and len(edges) == len(set(edges))
    density = pop / area
    adjacent = [[] for _ in initial]
    for i, j in edges:
        adjacent[i].append(j)
        adjacent[j].append(i)
    # Pad with the vertex itself. A self-loop never enters the neighbour draw.
    neighbours = np.empty((n, max(map(len, adjacent))), dtype=np.int32)
    for v, row in enumerate(adjacent):
        neighbours[v] = v
        neighbours[v, :len(row)] = row
    actual = []
    for label in np.unique(initial):
        group = set(np.where(initial == label)[0])
        reached = {min(group)}
        for _ in group:
            reached |= {j for i in reached for j in adjacent[i] if j in group}
        if reached != group:
            raise ValueError(f"Disconnected starting seat {label}")
        actual.append(pop[initial == label].sum())
    lo, hi = bounds or (min(actual) * 99 // 100, (max(actual) * 101 + 99) // 100)
    assert lo <= min(actual) and max(actual) <= hi
    return Graph(initial, pop, area, area * (density < np.median(density)),
                 np.asarray(edges, dtype=np.int32), neighbours, len(actual), lo, hi)


def load(state, *, bounded=True):
    def records(filename):
        with (HERE / "inputs" / filename).open(encoding="utf-8") as f:
            return [r for r in csv.DictReader(f) if r["state"] == state]

    rows = records("units.csv")
    assert [int(r["dun"][2:4]) for r in rows] == list(range(1, len(rows) + 1))
    seats = [r["parlimen"] for r in rows]
    pop = [int(r["electors"]) for r in rows]
    return graph([seats.index(s) for s in seats], pop,
                 [float(r["area_km2"]) for r in rows],
                 [(int(r["from_dun"]) - 1, int(r["to_dun"]) - 1) for r in records("edges.csv")],
                 bounds=None if bounded else (1, sum(pop)))


def choose(mask, u):
    counts = jnp.cumsum(mask, dtype=jnp.int32)
    return jnp.argmax(counts > u * counts[-1]).astype(jnp.int32)


def split(union, root, neighbours, key, cut_draw):
    """Aldous–Broder tree on the merged seat, cut at a uniform non-root vertex."""
    vertices = jnp.arange(len(union), dtype=jnp.int32)
    parent = jnp.full_like(vertices, -1).at[root].set(root)

    def visit(carry):
        p, u, left, key = carry
        key, draw = random.split(key)
        row = neighbours[u]
        v = row[choose(union[row] & (row != u), random.uniform(draw))]
        first = p[v] < 0
        p = p.at[v].set(jnp.where(first, u, p[v]))
        return p, v, left - first, key

    parent, _, _, _ = lax.while_loop(lambda t: t[2] > 0, visit,
                                     (parent, root, union.sum() - 1, key))
    cut = choose(union & (vertices != root), cut_draw)
    # Repeated squaring reaches the root of each of the two components.
    parent = jnp.where(union, parent, vertices).at[cut].set(cut)
    for _ in range((len(union) - 1).bit_length()):
        parent = parent[parent]
    return union & (parent == root), union & (parent == cut)


def transition(plan, key, g, allowance, tilt):
    draw, walk = random.split(key)
    u, cut, accept = random.uniform(draw, (3,))
    i, j = g.edges[(u * len(g.edges)).astype(jnp.int32)]
    total = g.pop.sum()

    def propose(plan):
        a, b = plan == plan[i], plan == plan[j]
        c, d = split(a | b, i, g.neighbours, walk, cut)

        def score(block):
            size = jnp.sum(block * g.pop)
            z = g.k * size - total
            r = jnp.sum(block * g.rural) / jnp.sum(block * g.area)
            value = -5 * (z / total + allowance * r) ** 2 + tilt * abs(z) / (2 * total * g.k)
            return value, (g.lo <= size) & (size <= g.hi)

        vc, valid_c = score(c)
        vd, valid_d = score(d)
        # Choosing from all graph edges cancels both crossing counts in the ratio.
        log_ratio = vc + vd - score(a)[0] - score(b)[0]
        changed = jnp.where(c, jnp.argmax(c), jnp.where(d, jnp.argmax(d), plan))
        return jnp.where(valid_c & valid_d & (jnp.log(accept) < log_ratio),
                         changed.astype(plan.dtype), plan)

    return lax.cond(plan[i] != plan[j], propose, lambda p: p, plan)


@partial(jax.jit, static_argnames=("steps", "warmup", "thin"))
def sample(g, initial, key, allowance, tilt, *, steps=STEPS, warmup=WARMUP, thin=THIN):
    def update(_, state):
        plan, key = state
        key, proposal = random.split(key)
        return transition(plan, proposal, g, allowance, tilt), key

    def save(state, _):
        state = lax.fori_loop(0, thin, update, state)
        return state, state[0].astype(jnp.uint8)

    assert (steps - warmup) % thin == 0
    state = lax.fori_loop(0, warmup, update, (initial, key))
    return lax.scan(save, state, None, length=(steps - warmup) // thin)[1]


@jax.jit
def numerators(plans, pop, k):
    def one(plan):
        counts = jnp.zeros_like(pop).at[plan].add(pop)
        return jnp.where(counts > 0, abs(k * counts - pop.sum()), 0).sum()
    return jax.vmap(one)(plans)


def run(g, seed, pct, tilted, duration, replicate):
    schedule = {"steps": STEPS * duration, "warmup": WARMUP * duration, "thin": THIN * duration}
    keys = random.split(random.key(seed + replicate), len(LEVELS) + 1)
    initial = g.initial
    if replicate:
        initial = sample(g, initial, keys[0], pct / 100, 0, steps=1500, warmup=0,
                         thin=1500)[0].astype(jnp.int32)
    if not tilted:
        return np.asarray(sample(g, initial, keys[1], pct / 100, 0, **schedule))
    ladder = []
    for lam, key in zip(LEVELS, keys[1:]):
        plans = sample(g, initial, key, pct / 100, lam, **schedule)
        ladder.append(np.asarray(numerators(plans, g.pop, g.k)))
        initial = plans[-1].astype(jnp.int32)
    return np.stack(ladder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    cases = [(s, p, "maps") for s in STATES for p in ALLOWANCES]
    cases.extend(("Sarawak", p, "tilt") for p in ALLOWANCES)
    cases.extend((s, p, "free") for s in ("Sarawak", "Selangor") for p in ALLOWANCES)
    draws = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (state, pct, mode) in enumerate(cases):
            key = f"{state}_{pct}_{mode}"
            # Sarawak mixed more slowly in the pilot. Keep the same number of saved plans.
            duration = 4 if state == "Sarawak" else 1
            g = load(state, bounded=mode != "free")
            task = partial(run, g, SEED + 100 * i, pct, mode == "tilt", duration)
            draws[key] = np.stack(list(pool.map(task, range(CHAINS))))
            print(key, draws[key].shape, flush=True)
    np.savez_compressed(HERE / "draws.npz", **draws)
