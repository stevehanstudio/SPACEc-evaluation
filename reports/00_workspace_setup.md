# Workspace setup

Date: 2026-12-26

## What was created

`/home/steve/Projects/HeLab/SPACEc-evaluation/` now exists as a separate write location for SPACEc evaluation of BladderDIVE.

Created directories: `configs/`, `inventory/`, `scripts/`, `notebooks/`, `results/`, `figures/`, `benchmarks/`, `reports/`, `docs/`, `logs/`.

No BladderDIVE or SPACEc files were modified. No research images, masks, or h5ad matrices were copied.

## Source status

- BladderDIVE is readable, including local `raw/`, `input/`, `data/`, `output/`, notebooks, QC, and phenotyping files.
- SPACEc is readable at version `v2.0.0-6-g495b1bc`.
- Configured historical `/mnt/data/...` PIPEX paths are absent. The live dataset is already inside BladderDIVE.
- BladderDIVE currently has uncommitted edits in `README.md` and one notebook. Those edits were left as found.

## Evaluation constraints

1. Keep original repositories and research data read-only.
2. Write all new results here.
3. Do not upload private data or commit it to GitHub.
4. Prefer ROI-scale tests first: the full slide is 64,624 × 73,957 with 23 channels.
5. The existing `spacec` conda env imports SPACEc 2.0.0 with Cellpose 4.3, but its PyTorch build cannot see the GB10 GPU.
6. Production BladderDIVE masks used Cellpose `cyto3`; a default SPACEc run in the current env would use Cellpose-SAM.

## Ready inputs for the first SPACEc comparison

- Validation ROIs: lymphoid, vascular, invasive
- Production DAPI-only masks and protein matrix
- Existing Cellpose vs InstanSeg bakeoff scores
- Gating thresholds, spillover rules, and failed-channel notes

The next experimental step is to run SPACEc on those ROIs and compare masks, extracted intensities, and downstream spatial summaries against the existing BladderDIVE outputs.
