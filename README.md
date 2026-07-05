# cr-cluster-diffusion

Code and data to reproduce the figures in
**"Diffusion-Learned Geometric Priors Accelerate Global Optimization of Chromium Clusters."**

An equivariant diffusion model is adapted into an initial-structure generator for
chromium (Cr*<sub>N</sub>*) clusters and embedded in a generation-and-refinement
pipeline — reverse-diffusion sampling, an adaptive classifier-free guidance search,
single-point pre-screening, and basin-hopping refinement — with candidates relaxed by
a machine-learning interatomic potential and ranked by formation energy. Across four
cluster sizes, model-generated candidates relax far more reliably and efficiently than
random structures, with the advantage widening as clusters grow.

This repository contains the audited result data and the plotting/analysis scripts that
regenerate every figure in the paper and its supplement.

## Repository structure

```
cr-cluster-diffusion/
├── run_all.py            # regenerate every figure into output/
├── requirements.txt
├── scripts/              # one script per figure (main text + supplement)
├── data/                 # sampler, relaxation, and DFT results for the model runs (JSON); random-baseline summary data are in figures_final/
├── supplementary/
│   ├── structures/       # 42 Cr_N geometries (.xyz): training GM + three best model/DDIM/DDPM samples per size, plus two DFT-evaluated model structures (N=20, 23)
│   ├── tables/           # numerical tables (CSV)
│   └── figures/          # per-figure source data + descriptions (S1–S5)
├── figures_final/        # per-figure source data + descriptions (main figures)
└── output/               # figures are written here by run_all.py (git-ignored)
```

## Installation

```bash
pip install -r requirements.txt
```

Python 3.9+ with `numpy`, `matplotlib`, and `Pillow`. (`python-pptx` is optional and
only needed for the editable Figure 1 deck.)

## Reproducing the figures

```bash
python run_all.py                # all main-text and supplementary figures -> output/
python run_all.py --with-pptx    # additionally build the editable Figure 1 PowerPoint
```

Each figure is produced by a self-contained script in `scripts/`; running a script
directly regenerates just that figure.

## Data

- `data/relaxed_xyz_N{13,17,20,23}.json` — model-generated candidates and
  their ML-potential relaxation trajectories at each cluster size.
- `data/relaxed_xyz_N23_{DDIM,DDPM}.json`, `cfg_scan_n23.json`, `cfg_closed_loop.json`,
  `finetune_n23_results.json`, `basin_hopping_probe.json` — sampler comparison,
  guidance scan, fine-tuning, and basin-hopping refinement at N = 23.
- `data/dft_batch_results.json` — DFT/PBE validation of the best structures.
- `supplementary/structures/Cr{N}_DDPM_best_1.xyz` and `Cr{N}_train_best.xyz` —
  the best model (DDPM) and training global-minimum geometries shown in Figure 5.

Formation energies are MACE values after relaxation; training global minima are the
DFT-relaxed geometries from the Quantum Cluster Database.

## Data dictionary (relaxed_xyz_*.json)

One record per generated candidate: `ef` relaxed per-atom formation
energy (eV/atom, MACE-MP medium, atomic reference); `steps` BFGS steps;
`conv` BFGS convergence flag (fmax 0.05 eV/A within 200 steps); `min_d`
minimum interatomic distance (A); `class` strict-filter outcome
(`good` / `collapsed` / `unconverged`); `gen_pos` / `relaxed_pos`
Cartesian coordinates (A). Files without a suffix are the main
benchmark runs; `_DDIM` / `_DDPM` are the matched sampler comparison;
`_DDPM_200` is the independent 200-sample verification at N = 23
(schema without `class`; apply the strict criteria to reproduce the
95% strict-OK rate and best of -1.7069 eV/atom of Table S4).

## Provenance notes

* Manuscript Table 1 derives from these JSONs. At N = 17, 20, and 23 all
  entries come from the main (no-suffix) runs; BFGS step statistics use
  strict-OK relaxations and agree with the table to within rounding.
* N = 13 provenance: the main-run file `relaxed_xyz_N13.json` is a
  superseded earlier run (59/60 strict-OK, one collapsed structure) kept
  for completeness. The audited Table 1 row uses the sampler-comparison
  runs at this size: strict-OK 95% and zero collapse (both
  `relaxed_xyz_N13_DDIM.json` and `relaxed_xyz_N13_DDPM.json`), best
  energy -1.8029 eV/atom (DDPM), and step statistics 75 +/- 36 from the
  DDIM run (strict-OK-only mean 74.7 +/- 35.7).
* DFT validation structures (Section 3.7 / SI Table S5 for calculation
  parameters, Table S6 for per-structure results): the model
  geometries actually evaluated with DFT are deposited as
  `supplementary/structures/Cr20_dft_model.xyz` and `Cr23_dft_model.xyz`.
  At N = 13 and 17 the DFT inputs are the benchmark best
  (`Cr13/Cr17_DDPM_best_1.xyz`). At N = 20 the DFT input is a recurring
  low-energy isomer with MACE E_form = -1.6517 eV/atom (0.019 above the
  benchmark best; it appears as index 0 of every N = 20 run file). At
  N = 23 the DFT input has MACE E_form = -1.6954 eV/atom (0.011 above
  the benchmark best; index 59 of `relaxed_xyz_N23_DDPM_200.json`).
  A 2026-06-24 edit of `dft_batch_results.json` had replaced the N = 20
  per-structure value with the benchmark best (-1.6710); this has been
  reverted, and all records (JSON, CSVs, SI Table S6, Figure 9) now
  carry the true per-structure values (-1.6517 at N = 20, -1.6954 at
  N = 23). The change leaves the conclusions unchanged: N = 23 is the
  only meaningful MACE/DFT sign flip.
* `supplementary/tables/tableS5_S6_dft_validation.csv` holds both the
  calculation-parameter block (SI Table S5) and the per-structure
  results block (SI Table S6) as originally exported; the two are
  presented as separate tables in the submitted Supporting Information.

## Citation

If you use this code or data, please cite:

```bibtex
@article{cr_cluster_diffusion_2026,
  title   = {Diffusion-Learned Geometric Priors Accelerate Global Optimization of Chromium Clusters},
  author  = {[Author names]},
  year    = {2026},
  journal = {[Journal]}
}
```

## License

Released under the MIT License (see [`LICENSE`](LICENSE)).
