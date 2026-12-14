# Blade geometry and caliber allocation shape simulated damage responses in cacao and coffee leaf networks

Reproducible analysis code, curated morphometric and multigraph hydraulic datasets, figure-generation scripts, and unit tests accompanying the study:

**Authors:** Ezekiel Ahn (ORCID: 0000-0003-4447-4104), Insuck Baek, Sunchung Park, Moon S. Kim, and Lyndel W. Meinhardt  
**Affiliations:** Sustainable Perennial Crops Laboratory & Environmental Microbial and Food Safety Laboratory, USDA–ARS, Beltsville, MD, USA  
**License:** MIT License (`LICENSE`)

## Overview

This repository provides passive Kirchhoff multigraph hydraulic models, simulated foliar damage sweeps, exact equal-volume counterfactual interventions, gradual midrib obstruction analyses, optical observability audits, and exploratory regional flux comparisons across 706 cleared leaves of *Theobroma cacao* ($n = 366$) and *Coffea arabica* ($n = 340$).

All vascular cuts and circular lesions are computational simulations applied to reconstructed leaf networks; no experimental injury was applied to photographed leaves.

## Repository Structure

- `run_all.py`: Tier-separated reproducibility runner (`--tier table`, `--tier graph`, `--tier full_raw`).
- `scripts/`: Multigraph Robin hydraulic solver, observability/perturbation audits, counterfactual and near-severing engines, exploratory within-leaf/paired contrasts (`v5_2_04b_exploratory_contrasts.py`), statistical consolidation, and figure generators.
- `tests/test_pipeline.py`: Scientific regression tests verifying solver conservation, Rayleigh bounds, 706-leaf completeness, figure axis bounds, and cell-for-cell parity across all 33 worksheets of `supplementary/Supplementary_Data_S1.xlsx`.
- `data/`: Curated morphometric, multigraph hydraulic, optical-perturbation, multi-center simulation, counterfactual, near-severing, exploratory contrast, and cross-validation tables.
- `figures/`: Main Figures 1–7, Supplementary Figure S1 (300 DPI PNG and vector PDF), and figure source CSV tables.
- `supplementary/Supplementary_Data_S1.xlsx`: Public 33-worksheet data workbook.
- `historical_ot/`: Coarse-lattice optimal-transport benchmark script archived for transparency.
- `config_v5_closeout.json`, `provenance_v5.json`: Frozen hash-verified analysis configuration and provenance records retained verbatim for deterministic SHA-256 seed reproducibility (the original base seed identifiers in `scripts/v4_seed_utils.py` and `scripts/v5_seed_utils.py` are preserved unchanged so all bootstrap and cross-validation draws reproduce identically).
- `SHA256SUMS.txt`: LF-normalized SHA-256 checksums for all tracked repository files.

## Quick Start (Offline Table-Tier Reproduction)

```bash
python -m venv .venv
# Activate virtual environment, then install dependencies:
pip install -r requirements.txt

# Run full offline table-tier reproduction and unit tests (no network required):
python -B run_all.py --tier table
```

## Graph-Tier and Raw-Image Data Scope

- **`--tier table` (included here):** Runs directly from this repository using the curated tables in `data/`, regenerating all statistical summaries, exploratory contrast tables, 33-sheet `supplementary/Supplementary_Data_S1.xlsx`, Figures 2–7, Supplementary Figure S1, and passing `tests/test_pipeline.py`.
- **`--tier graph` (requires external `.npz` archive):** Recomputes all multigraph hydraulic solves from the 706 curated `.npz` leaf multigraphs (~220 MB, prepared for external public archival deposit). Exits cleanly with code `5` (`NOT_RUN_MISSING_INPUT`) when `--graph-root` is not supplied.
- **`--tier full_raw`:** Recomputes optical phantoms, 36-leaf image perturbations, and 90-leaf unified areole extractions from the full ~35 GB raw camera archive (not bundled in GitHub due to size).
- **Column dictionary note:** In `data/counterfactuals/near_severing_phi_half_60leaves_v5.csv`, the retained column `nonmidrib_flow_share` stores the fraction of total vascular power dissipated outside the midrib in the intact network (`scripts/v5_hydraulics_core.py`, lines 966–970; outside-xylem sink dissipation is excluded from the denominator).

## Citation & Archival Release

A permanent archival snapshot of this repository is assigned a Zenodo DOI upon publication of release `v1.0.0`.
