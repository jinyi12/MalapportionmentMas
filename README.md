# Malapportionment in Malaysia

The calculations for the [essay](https://jinyiyong.vercel.app/blog/malapportionment-in-malaysia) use the GE15 electoral roll and votes from 2022. The two comparisons of boundary reviews use separate registers. The snapshot is dated 15 December 2026.

This repository holds the code, the aggregate inputs and the saved draws behind the essay. The essay's [download](https://jinyiyong.vercel.app/data/malapportionment-in-malaysia/ge15.zip) contains the same files.

The code is released under the MIT License in `LICENSE`. The files in `inputs/` keep the licences of their sources, which are listed under Inputs. The Geist fonts in `fonts/` keep the SIL Open Font License in `fonts/OFL.txt`.

## Reproduce the results

In the directory containing this file, run the following commands with Python 3.12 on Linux or macOS.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export JAX_PLATFORMS=cpu
python check_sampler.py
python analysis.py
python figures.py
```

To draw new samples with the seeds used in the essay, run `python sampler.py` before the analysis. This replaces `draws.npz`. The sampler defaults to four workers. The analysis and plots can be repeated with the saved arrays even when a different platform produces different random walks.

`python figures.py` writes every figure of the essay, both plots and maps, as SVG files in `figures/`. Pass `--out DIR` to write to another folder. Every figure uses the Geist fonts in `fonts/` for its labels.

## Inputs

- [Thevesh Thevananthan, ElectionData.MY](https://electiondata.my/data-catalogue/voter-roll-anonymised-ge15/), compiled from Election Commission records, CC0. The file `seats.csv` gives the number of registered electors in each of 222 parliamentary constituencies. The counts in `units.csv` use the assembly constituencies in the same roll for Selangor and Sarawak.
- [ElectionData.MY polling stream returns](https://electiondata.my/data-catalogue/saluran-ballots-ge15/), CC0. The file `ordinary.csv` gives ordinary votes by Selangor assembly constituency and electoral alliance, with a separate identifier for each independent candidate. The ordinary polling district codes were joined to the register. Advance and postal votes in `other.csv` are known only by parliamentary seat. The PH column includes the MUDA ticket in Tanjong Karang. The recount also tests separate tickets.
- [Thevesh Thevananthan and Danesh Prakash Chacko, Malaysian Election Corpus](https://github.com/Thevesh/paper-meco-maps/tree/7266f4e3539a64a9cba0bc60500b9f0a234458b1), CC0. The unsimplified 2018 Peninsular and 2015 Sarawak assembly polygons give the areas in square kilometres in `units.csv` (EPSG:6933) and the pairs sharing a boundary segment in `edges.csv`. For drawing, `seats.geojson` gives the outlines of all 222 parliamentary constituencies (Peninsular boundaries of 2018, Sabah 2019, Sarawak 2015) and `units.geojson` gives the 138 assembly constituencies of Selangor (56) and Sarawak (82). I simplified both sets of outlines in a Lambert azimuthal equal-area projection centred at 4° N, 110° E, at 120 m for parliamentary and 15 m for assembly constituencies, with a coverage simplification that keeps shared borders shared. I then stored the coordinates as longitude and latitude to five decimal places. Graph vertices follow the state assembly number, starting at one in the files and zero in Python.
- The [Selangor roll used in 2016](https://github.com/TindakMalaysia/Selangor-Maps/blob/bc5efd3a850c53f61dcbd36c0911f8d7ff9b8e7a/2016/VOTERS/Daftar_Pemilih_Selangor.pdf) and the [2018 final report, volume 1](https://govdocs.sinarproject.org/documents/elections-commission/laporan-kajian-semula-persempadanan/jilid-1-kajian-semula-persempadanan.pdf#page=397) of the Election Commission supply the 945 polling districts in `review.csv`. Each name and elector count has one match. Page numbers refer to the PDF files.
- [TindakMalaysia Network Services PLT, Sarawak 2026, first proposal](https://github.com/TindakMalaysia/Historical-Redelineation-Exercises-of-Malaysia/tree/49c3cacc3f3242cd1a5e781e3252b1f6b032ce28/2026%20Redelineation%20Exercise%20of%20Sarawak/SYOR%201), [CC BY](https://creativecommons.org/licenses/by/4.0/), compiled from Election Commission records. The file `sarawak.csv` reproduces the parliamentary totals. The file `districts.csv` selects and renames fields from the district comparison and adds the page of the proposed district in the Commission’s first notice. Each side uses the 2025 principal roll gazetted on 29 January 2026. The old parliamentary assignments come from Tindak Malaysia. The old district code is unavailable for 512 of the 1,141 pieces.

For 12 entries in Kuala Rajang and Semop the old district code starts with 208. The parliamentary field in the same file assigns their 23,171 electors to P.206 (Tanjong Manis). I use this field, `old_par_code`, throughout. With these assignments the totals agree with the published figures for all 31 constituencies. The district codes have been retained for comparison.

## Read the saved draws

For each state and allowance, the array ending in `_maps` applies the GE15 size limits. The array ending in `_free` drops them. Each array has one row of labels per retained draw, grouped by chain. A label is the lowest vertex number of the seat. Two vertices have the same label if and only if they belong to the same seat. A rejection leaves the current map in the chain.

The Sarawak tilt arrays use the GE15 limits and hold the integer numerators of the index by repetition, tilt and retained draw. With state total N, seat count K and seat electorates n, the numerator is the sum of |K n − N| over seats. The denominator is 2 K N. The comparison with the observed index includes ties. The Selangor interval uses the unrounded index in the same units.

The exact check enumerates all connected partitions of six cells into two or three seats. It constructs the transition matrix from every spanning tree and cut, checks detailed balance and compares the resulting probabilities with the JAX draws. A separate test uses two equally likely outcomes for which the odds double at each step. After reweighting, the probability of the upper outcome must be one half at every step.
