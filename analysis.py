"""Recompute the article from the aggregate inputs and saved JAX simulations."""

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from sampler import ALLOWANCES, HERE, LEVELS, STATES, load

INPUT = HERE / "inputs"


def national():
    roll = pd.read_csv(INPUT / "seats.csv")
    counts = roll.groupby("state").electors.agg(["sum", "mean", "size"])
    k, n = len(roll), roll.electors.sum()
    assert (k, n) == (222, 21_173_638)
    gap = roll.electors / n - 1 / k
    floor = counts["sum"] / n - counts["size"] / k
    print("National D, allocation bound and difference", gap.abs().sum() / 2,
          floor.abs().sum() / 2, (gap.abs().sum() - floor.abs().sum()) / 2)
    print(counts.sort_values("mean"))
    print(roll.iloc[[roll.electors.argmin(), roll.electors.argmax()]])
    assert np.isclose(gap[gap > 0].sum(), gap.abs().sum() / 2)
    t = pd.read_csv(INPUT / "review.csv")
    assert len(t) == t.old_dm_code.nunique() == t.new_dm_code.nunique() == 945
    assert t.electors.sum() == 2_078_311
    for assignment in ("old_par_code", "new_par_code"):
        x = t.groupby(assignment).electors.sum()
        print(assignment, "D", abs(x / x.sum() - 1 / len(x)).sum() / 2,
              "Kapar and Klang", x.loc[["P.109", "P.110"]].to_list())
    moved = t[(t.old_par_code == "P.109") & (t.new_par_code == "P.110")]
    print("Kapar to Klang", len(moved), moved.electors.sum())
    assert moved.new_dm_code.str.startswith("110/45/").all()
    proposal = pd.read_csv(INPUT / "sarawak.csv")
    districts = pd.read_csv(INPUT / "districts.csv")
    assert districts.new_dm_code.nunique() == len(districts) == 1141
    prefix = districts.old_dm_code.str[:3]
    conflicts = districts[prefix.notna() & (prefix != districts.old_par_code.str[-3:])]
    assert (len(conflicts), conflicts.electors.sum()) == (12, 23_171)
    for side, column in [("old", "TOTAL ELECTORS (PRE-REDELINEATION 2025)"),
                         ("new", "TOTAL ELECTORS (2026)")]:
        x = proposal.set_index("UNIQUE CODE (2022)")[column]
        assert len(x) == 31 and x.sum() == 2_037_648
        assert x.equals(districts.groupby(side + "_par_code").electors.sum())
        print(column, "P.207", x.loc["P.207"], "smallest", x.idxmin(), x.min(),
              "largest", x.idxmax(), x.max(), "ratio", x.max() / x.min(),
              "D", abs(x / x.sum() - 1 / len(x)).sum() / 2)
    moved = districts.query("old_par_code == 'P.197' and new_par_code == 'P.200'")
    assert (len(moved), moved.electors.sum()) == (19, 19_330)
    print("Kota Samarahan to Batang Sadong", moved.electors.sum() / x.sum())
    print(moved[moved.new_dm_name == "BELIONG"].to_string(index=False))


def votes():
    units = pd.read_csv(INPUT / "units.csv").query("state == 'Selangor'")
    by_unit = pd.read_csv(INPUT / "ordinary.csv").pivot(
        index="dun", columns="label", values="ordinary").fillna(0).astype(np.int64).loc[units.dun]
    other = pd.read_csv(INPUT / "other.csv")
    special = other.assign(votes=other.advance + other.postal).pivot(
        index="seat", columns="label", values="votes").fillna(0).astype(np.int64)
    assert special.columns.equals(by_unit.columns)
    return units, by_unit, special


def exchange():
    units, ballots, extra = votes()
    g = load("Selangor")
    before = g.initial
    after = before.copy()
    after[43], after[44] = before[44], before[43]
    numerators = []
    for plan in (before, after):
        seats = units.groupby(plan).electors.sum()
        numerators.append(abs(len(seats) * seats - seats.sum()).sum())
        for i in (41, 45):
            idx = np.flatnonzero(plan == plan[i])
            assert len(idx) == 3 and sum(u in idx and v in idx for u, v in g.edges) >= 2
            top = ballots.iloc[idx].sum().nlargest(2)
            print(idx + 1, seats[plan[i]], top.to_dict(), "margin", top.iloc[0] - top.iloc[1])
    assert numerators[0] == numerators[1]
    print("Advance and postal", extra.loc[units.parlimen.iloc[41:47].unique()].values.sum())
    print("PH minus PN", (ballots.PH - ballots.PN).iloc[41:47])


def recount(plans):
    """Count strict PH leads. Each independent candidate has a separate column."""
    units, ballots, extra = votes()
    ph = ballots.columns.get_loc("PH")
    r, seats = np.where(plans == np.arange(plans.shape[-1]))
    assert np.all(np.bincount(r) == len(extra))
    members = plans[r] == seats[:, None]
    scores = members @ ballots.to_numpy()
    rival = np.delete(scores, ph, axis=1).max(axis=1)
    leads = scores[:, ph] > rival
    # In Tanjong Karang the alliance candidate used MUDA's symbol.
    muda = members @ (ballots.PH.to_numpy() * units.parlimen.str.startswith("P.095 ").to_numpy())
    separate = np.maximum(scores[:, ph] - muda, muda) > rival
    # A whole old seat brings all its other votes. Any overlap admits all of a rival's.
    old = (units.parlimen.to_numpy()[:, None] == extra.index.to_numpy()).astype(int)
    overlap = members @ old
    guaranteed = scores[:, ph] + (overlap == old.sum(0)) @ extra.PH.to_numpy()
    upper = scores + (overlap > 0) @ extra.to_numpy()
    certain = guaranteed > np.delete(upper, ph, axis=1).max(axis=1)
    return [flag.reshape(len(plans), -1).sum(axis=1) for flag in (leads, separate, certain)]


def ordered(plans, g):
    rows = plans.reshape(-1, len(g.pop))
    counts = np.zeros(rows.shape, dtype=np.int64)
    np.add.at(counts, (np.arange(len(rows))[:, None], rows), g.pop)
    counts.sort(axis=1)
    assert (counts[:, :-g.k] == 0).all()
    assert counts[:, -g.k].min() >= g.lo and counts.max() <= g.hi
    return counts[:, -g.k:].reshape(*plans.shape[:-1], g.k)


def estimate(x):
    return np.mean(x), np.std(x, ddof=1) / np.sqrt(len(x))


def diagnostics(y):
    """Split R-hat and an initial-positive-sequence estimate of ESS for D."""
    halves = y.reshape(2 * len(y), -1)
    w = halves.var(axis=1, ddof=1).mean()
    rhat = np.sqrt(1 - 1 / halves.shape[1] + halves.mean(axis=1).var(ddof=1) / w)
    x = y - y.mean(axis=1, keepdims=True)
    ac = np.fft.irfft(abs(np.fft.rfft(x, n=2 * x.shape[1])) ** 2)
    pairs = (ac[:, :x.shape[1]] / ac[:, :1]).reshape(len(x), -1, 2).sum(axis=2)
    tau = 2 * (pairs * np.cumprod(pairs > 0, axis=1)).sum(axis=1) - 1
    print("Split R-hat", rhat, "ESS per chain", np.round(x.shape[1] / np.maximum(tau, 1)))


@jax.jit
def reweight(x, threshold):
    """Each row describes one independent sequence of tempered simulations."""
    levels = jnp.array(LEVELS)
    log_ratios = jax.scipy.special.logsumexp(
        jnp.diff(levels)[None, :, None] * x[:, :-1], axis=2) - jnp.log(x.shape[2])
    log_z = jnp.cumsum(jnp.pad(log_ratios, ((0, 0), (1, 0))), axis=1)
    inverse = jnp.exp(log_z[:, :, None] - levels[None, :, None] * x)
    return jnp.where(x >= threshold, inverse, 0.0).mean(axis=2)


def rare(scores, num, den, direct):
    x = (scores - num) / den
    print("Draws at or above GE15 at each tilt", (x >= 0).sum(axis=(0, 2)))
    p = np.asarray(reweight(x, 0.0)) * 1e6
    print("Per million, endpoints 240 and 300", estimate(p[:, -2]), estimate(p[:, -1]))
    print("Replicates", p[:, -1])
    for part in np.split(x, 2, axis=2):
        print("Half-run", estimate(np.asarray(reweight(part, 0))[:, -1] * 1e6))
    lower = np.asarray(reweight(x, 0.16 - num / den))[:, 1]
    print("D >= .16, direct vs tilted", estimate((direct >= .16).mean(axis=1)), estimate(lower))


def match(plans, num, actual, den):
    all_maps = plans.reshape(-1, plans.shape[-1])
    ph = np.concatenate([recount(batch)[0] for batch in np.array_split(all_maps, 48)])
    print("All draws, median and share above 16", np.median(ph), (ph > 16).mean())
    for width in (1000, 2000):
        keep = abs(num - actual) * width <= den
        near = plans[keep]
        leads, symbols, certain = recount(near)
        n = keep.sum(axis=1)
        hits = np.bincount(np.where(keep)[0][leads > 16], minlength=len(n))
        # Jackknife over entire chains because the number of matches varies by chain.
        loo = (hits.sum() - hits) / (n.sum() - n)
        se = np.sqrt((len(n) - 1) * np.mean((loo - loo.mean()) ** 2))
        print("Window", 1 / width, "matched", len(near), "distinct", len(np.unique(near, axis=0)))
        print("PH seats", dict(sorted(Counter(leads.tolist()).items())))
        print("P(>16 | match), jackknife SE", hits.sum() / n.sum(), se)
        print("Medians", np.median(leads), np.median(symbols),
              "strictly above 16", [int((v > 16).sum()) for v in (leads, symbols, certain)])


def compare(draws, state, mode):
    g = load(state, bounded=mode == "maps")
    n, k = g.pop.sum(), g.k
    base = ordered(g.initial, g)
    actual, den = abs(base * k - n).sum(), 2 * n * k
    print(state, mode, "D", actual / den, "max/min", base[-1] / base[0])
    if state == "Selangor":
        assert recount(g.initial[None, :])[0][0] == 16
    for pct in ALLOWANCES:
        print(state, pct, mode)
        plans = draws[f"{state}_{pct}_{mode}"]
        counts = ordered(plans, g)
        num = abs(counts * k - n).sum(axis=-1)
        diagnostics(num / den)
        high = num >= actual
        hits = high.sum(axis=1)
        print("D at least GE15", hits.sum(), "by chain", hits, "ties", (num == actual).sum(),
              "estimate and SE", estimate(high.mean(axis=1)) if hits.sum() else "unresolved")
        if state == "Selangor":
            match(plans, num, actual, den)
        else:
            print("Smallest at most Igan", estimate((counts[:, :, 0] <= base[0]).mean(axis=1)))
            if hits.sum():
                print("Largest minimum among those at or above GE15", counts[high, 0].max())
            lo, median, hi = np.quantile(counts, [.005, .5, .995], axis=(0, 1))
            print("Median seat, observed vs simulated median", base[k // 2], median[k // 2])
            print("Ranks below the band", np.flatnonzero(base < lo) + 1)
            print("Ranks above the band", np.flatnonzero(base > hi) + 1)
            if mode == "maps":
                rare(draws[f"Sarawak_{pct}_tilt"], actual, den, num / den)


if __name__ == "__main__":
    national()
    exchange()
    with np.load(HERE / "draws.npz") as data:
        for state in STATES:
            for mode in ("maps", "free"):
                compare(data, state, mode)
