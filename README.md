# Malapportionment in Malaysia

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/downloads/)
[![JAX 0.9.2](https://img.shields.io/badge/JAX-0.9.2-9E44F7.svg)](https://github.com/jax-ml/jax)

Official code, aggregate input tables, exact verification suite, and saved JAX simulation trajectories for [**Malapportionment in Malaysia**](https://jinyiyong.vercel.app/blog/malapportionment-in-malaysia) (snapshot dated 15 December 2026).

This repository implements:
1. **Constitutional decomposition** of the national [Samuels–Snyder (2001)](https://doi.org/10.1017/S0007123401000254) malapportionment index $D = D_{\mathrm{state}} + (D - D_{\mathrm{state}})$, separating inter-state seat allocations under Article 46 from within-state boundary drawing under the Thirteenth Schedule.
2. **Metropolized forest recombination** ([Autry et al., 2023](https://doi.org/10.1137/21M1418010)) in 64-bit JAX over state assembly adjacency graphs ($56$ units / $22$ seats in Selangor; $82$ units / $31$ seats in Sarawak) under two rural-weightage allowances ($a \in \{0.25, 0.50\}$) and both constrained and unconstrained seat-size regimes.
3. **Stepped exponential tilting** ([Gelman & Meng, 1998](https://doi.org/10.1214/ss/1028905934); [Neal, 2001](https://doi.org/10.1023/A:1008923215028)) over $\lambda \in \{0, 60, 120, 180, 240, 300\}$ to estimate far-tail malapportionment probabilities in size-constrained Sarawak.
4. **Fixed-malapportionment electoral recounts** in Selangor (holding $D_s$ near the observed GE15 level using vote-blind neutral maps) and **common-roll evaluation** of Sarawak's September 2026 redelineation proposal (*Syor 1*).

> **Methodological note:** The neutral ensembles $\pi_a$ and exponential tilting on $D_s$ are strictly **vote-blind** and measure departures in electorate distribution (malapportionment) relative to neutral baselines. Separately, the Selangor recount holds $D_s$ fixed to examine how partisan vote concentration (packing and cracking) can alter seat outcomes without changing malapportionment.

---

## Headline Results

| Analysis | Quantity / Finding | Reported Value |
| --- | --- | --- |
| **GE15 National Decomposition** (222 seats, 21,173,638 electors) | Total index $D$ / Allocation bound $D_{\mathrm{state}}$ / Within-state excess | `18.04%` / `11.17%` / `6.87 pp` |
| **Selangor Fixed-$D_s$ Recount** ($D_s \approx 13.49\%$, GE15 = 16 PH leads) | Neutral median PH leads ($a = 0.25, 0.50$) & tail $\le 16$ | `19 / 22` seats (`1.3%` at $a=0.25$, `2.2%` at $a=0.50$) |
| **Sarawak Rare-Event Tail** (GE15 $D_s = 21.00\%$, size-constrained) | $\Pr_{\pi_a}(D_s \ge D_s(P_0) \mid \mathcal{C}_s)$ via 8 tilted ladders | `0.62` / million ($a=0.25$, SE `0.025`); `4.14` / million ($a=0.50$, SE `0.18`) |
| **Sarawak Sep 2026 *Syor 1*** (2025 principal roll, 2,037,648 electors) | Max-to-min ratio vs. $D_s$ (old $\to$ proposed) | Ratio `5.11` $\to$ `5.57`; $D_s$ `21.10%` $\to$ `20.22%` |

---

## Repository Structure

```text
.
├── sampler.py           # JAX Metropolized forest recombination & exponential-tilting sampler
├── check_sampler.py     # Exact enumeration, detailed-balance, TV-distance & tilting tests
├── analysis.py          # Recomputes all statistics, diagnostics, recounts & tail estimates
├── figures.py           # Generates statistical SVG plots in figures/
├── maps.py              # Generates geographic SVG maps in figures/
├── draws.npz            # Saved MCMC and tilted-ladder trajectories (seed 20261215)
├── inputs/              # Aggregate electoral rolls, votes, edges & simplified geometries
│   ├── seats.csv
│   ├── units.csv
│   ├── edges.csv
│   ├── ordinary.csv
│   ├── other.csv
│   ├── review.csv
│   ├── sarawak.csv
│   ├── districts.csv
│   ├── seats.geojson
│   └── units.geojson
├── fonts/               # Geist font family (SIL OFL 1.1) used in figure rendering
├── requirements.txt     # Pinned Python dependencies (Python 3.12)
└── LICENSE              # MIT License for source code
```

---

## Environment & Installation

Tested with **Python 3.12** on Linux and macOS (CPU execution via 64-bit JAX):

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export JAX_PLATFORMS=cpu
```

Pinned dependencies in [`requirements.txt`](requirements.txt): `jax==0.9.2`, `jaxlib==0.9.2`, `numpy==2.4.3`, `scipy==1.18.1`, `pandas==3.0.2`, `matplotlib==3.10.6`, and `geopandas==1.2.1`.

---

## Reproducing Results

### 1. Exact Sampler Verification

Run the analytical verification suite before reproducing downstream analyses:

```sh
python check_sampler.py
```

`check_sampler.py` performs three exact checks:
- Enumerates all connected partitions of a 2×3 checkerboard grid into two or three seats and constructs the exact transition matrix from all spanning trees and single-edge cuts.
- Verifies detailed balance across every partition pair and compares empirical JAX sampler frequencies against exact target probabilities in total variation distance.
- Validates the exponential-tilting reweighting estimator on a two-outcome model with known doubling odds per rung, confirming recovery of $p = 1/2$ at every step.

### 2. Recompute All Statistics & Figures from Saved Draws

To reproduce every numerical result and SVG figure using the archived `draws.npz` trajectories (also distributed via the essay archive):

```sh
python analysis.py
python figures.py        # Writes all plots and maps as SVG files to figures/ (or pass --out DIR)
```

### 3. Re-run Full MCMC Sampling from Scratch (Optional)

To regenerate `draws.npz` using the essay seed (`SEED = 20261215`, `CHAINS = 8`, `STEPS = 120_000`, `WARMUP = 24_000`, `THIN = 10` for Selangor; $4\times$ length/thinning for Sarawak; `LEVELS = 0..300` step `60`):

```sh
python sampler.py        # Defaults to 4 worker threads; overwrites draws.npz
python analysis.py
python figures.py
```

> **Reproducibility note:** Saving `draws.npz` allows bit-exact reproduction of `analysis.py` and `figures.py` even when hardware or BLAS/XLA differences across platforms alter PRNG-driven random walks in `sampler.py`.

---

## Data Provenance & Saved Array Schema

### Input Tables & Geometries (`inputs/`)

| File | Description | Source & License |
| --- | --- | --- |
| `seats.csv`, `units.csv` | GE15 registered electors across 222 parliamentary seats and 138 DUNs (Selangor 56, Sarawak 82), plus EPSG:6933 land areas ($\text{km}^2$). | [ElectionData.MY GE15 Voter Roll](https://electiondata.my/data-catalogue/voter-roll-anonymised-ge15/) & [MECo](https://github.com/Thevesh/paper-meco-maps/tree/7266f4e3539a64a9cba0bc60500b9f0a234458b1) (CC0) |
| `edges.csv` | Shared-boundary adjacency pairs on unsimplified 2018 Peninsular and 2015 Sarawak DUN polygons (1-indexed in CSV, 0-indexed in Python). | [Malaysian Election Corpus (MECo)](https://github.com/Thevesh/paper-meco-maps/tree/7266f4e3539a64a9cba0bc60500b9f0a234458b1) (CC0) |
| `ordinary.csv`, `other.csv` | GE15 polling-stream ordinary votes by Selangor DUN/coalition (`ordinary.csv`, including Tanjong Karang MUDA with PH, tested separately in sensitivity checks) and seat-level advance/postal votes (`other.csv`). | [ElectionData.MY Polling Stream Returns](https://electiondata.my/data-catalogue/saluran-ballots-ge15/) (CC0) |
| `seats.geojson`, `units.geojson` | Coverage-simplified boundaries (Lambert azimuthal equal-area centered at 4° N, 110° E; 120 m parliamentary, 15 m assembly; 5-decimal lon/lat). | [MECo](https://github.com/Thevesh/paper-meco-maps/tree/7266f4e3539a64a9cba0bc60500b9f0a234458b1) (CC0) |
| `review.csv` | All 945 Selangor polling districts matched by name and elector count between the 2016 notice roll and 2018 final report (total 2,078,311 electors). | [Selangor 2016 Roll](https://github.com/TindakMalaysia/Selangor-Maps/blob/bc5efd3a850c53f61dcbd36c0911f8d7ff9b8e7a/2016/VOTERS/Daftar_Pemilih_Selangor.pdf) & [EC 2018 Final Report Vol. 1](https://govdocs.sinarproject.org/documents/elections-commission/laporan-kajian-semula-persempadanan/jilid-1-kajian-semula-persempadanan.pdf#page=397) |
| `sarawak.csv`, `districts.csv` | Sarawak September 2026 *Syor 1* parliamentary totals and 1,141 polling-district transfers on the 2025 principal roll (29 January 2026). | [TindakMalaysia Sarawak 2026 Syor 1](https://github.com/TindakMalaysia/Historical-Redelineation-Exercises-of-Malaysia/tree/49c3cacc3f3242cd1a5e781e3252b1f6b032ce28/2026%20Redelineation%20Exercise%20of%20Sarawak/SYOR%201) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) |

<details>
<summary>Notes on Sarawak 2026 polling-district reconciliation (`districts.csv`)</summary>

- `old_dm_code` is unavailable for 512 of the 1,141 district entries in the Commission notice.
- For 12 entries in Kuala Rajang and Semop whose `old_dm_code` begins with `208`, the accompanying `old_par_code` field assigns their 23,171 electors to `P.206` (Tanjong Manis). The analysis uses `old_par_code` throughout—matching published totals for all 31 parliamentary constituencies—while retaining `old_dm_code` for provenance.

</details>

### Saved Array Format (`draws.npz`)

- **Ordinary ensembles (`*_maps`, `*_free`):** Arrays ending in `_maps` enforce the 1% outward-buffered GE15 seat-size bounds; arrays ending in `_free` remove size bounds. Each row stores one retained chain state (including repeats after Metropolis–Hastings rejections) labeled by the minimum vertex index in each parliamentary block.
- **Sarawak tilted ladders:** Stored under size-constrained bounds as exact integer numerators $\sum_{B \in P} |K_s n_B - N_s|$ indexed by repetition, tilt rung $\lambda$, and retained draw, where $D_s(P) = \text{numerator} / (2 K_s N_s)$. All threshold comparisons (`>=` observed GE15 index and Selangor $|D_s(P) - D_s(P_0)| \le 0.10\%$) evaluate exact unrounded values.

---

## Citation

```bibtex
@misc{yong2026malapportionment,
  author       = {Yong, Jin Yi},
  title        = {Malapportionment in Malaysia},
  year         = {2026},
  howpublished = {\url{https://jinyiyong.vercel.app/blog/malapportionment-in-malaysia}},
  note         = {Code and simulation archive: https://github.com/jinyi12/MalapportionmentMas}
}
```

## Licenses

- **Source code:** Released under the [MIT License](LICENSE).
- **Input datasets (`inputs/`):** Retain their upstream licenses (CC0 / CC BY 4.0) as listed above.
- **Typography (`fonts/`):** Geist fonts are distributed under the SIL Open Font License ([`fonts/OFL.txt`](fonts/OFL.txt)).
