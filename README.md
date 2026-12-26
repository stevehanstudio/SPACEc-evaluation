# SPACEc evaluation of BladderDIVE

Local evaluation workspace for applying [SPACEc](https://github.com/yuqiyuqitan/SPACEc) to the existing Leica Cell DIVE bladder tissue project.

## Read-only sources

| Role | Path |
| --- | --- |
| BladderDIVE project | `/home/steve/Projects/HeLab/BladderDIVE/` |
| SPACEc repository | `/home/steve/Projects/Bioinformatics/SPACEc/` |
| Evaluation outputs | `/home/steve/Projects/HeLab/SPACEc-evaluation/` |

Treat BladderDIVE, SPACEc, and all research data as read-only. Write new experimental results, figures, benchmarks, and reports only under this directory.

Do not upload private research data to external services or commit it to GitHub.

## Layout

```
SPACEc-evaluation/
├── README.md
├── configs/          # Path and run configuration (no image copies)
├── inventory/        # Source inventory of data, masks, and analysis outputs
├── scripts/          # Evaluation scripts
├── notebooks/        # Evaluation notebooks
├── results/          # Tables and derived metrics
├── figures/          # Evaluation figures
├── benchmarks/       # Runtime and comparison benchmarks
├── reports/          # Written evaluation reports
├── docs/             # Notes that are not reports
└── logs/             # Run logs
```

## Dataset snapshot

- Slide: `SLIDE-045`
- Image: 23-channel CellDIVE, level-0 shape `(23, 64624, 73957)`, `uint16`
- Pixel size: 0.325 µm
- Production segmentation: Cellpose `cyto3`, DAPI-only, 9 tiles, 926,005 masks / 926,006 cells in the protein matrix
- Production matrix: `output/celldive_protein_matrix_celltypes.h5ad`

See `inventory/source_inventory.md` and `configs/paths.yaml` for exact paths.

## Environment notes

A conda environment named `spacec` already exists:

- Python 3.12
- SPACEc 2.0.0 installed from site-packages
- Cellpose 4.3 (Cellpose-SAM / `cpsam` by default)
- PyTorch 2.5.1 in this environment is CPU-only (`torch.cuda.is_available()` is false)

The machine has an NVIDIA GB10 GPU, but the current `spacec` env cannot use it. Full-slide GPU segmentation would need a CUDA-enabled PyTorch build in an evaluation environment created under this directory, without modifying the original repositories.

The local SPACEc checkout is `v2.0.0-6-g495b1bc`. Prefer installing or importing that checkout for evaluation so results match the authorized source tree.

## Constraints already known from BladderDIVE

- PDGFRA and EPCAM failed as lineage stains; PANCK is the usable epithelial marker.
- CD20 has a real bright tail but is contaminated by leftover CD3E-AF555 and segmentation spillover.
- CD56 is weak and should be treated as suspect.
- Production typing includes 146,584 `Artifact_Spillover` cells and 106,703 `Unassigned` cells.
- Historical PIPEX paths under `/mnt/data/Projects/HeLab/` are not mounted. Current data live inside BladderDIVE (`raw/`, `input/`, `data/`, `output/`).

## Next evaluation steps

1. Point SPACEc at the existing 4096×4096 validation ROIs (`lymphoid`, `vascular`, `invasive`) before any full-slide run.
2. Compare SPACEc Cellpose-SAM segmentation against the production DAPI-only masks and the existing Cellpose/InstanSeg bakeoff.
3. Convert the production protein matrix into SPACEc AnnData format and run preprocessing, clustering, neighborhood, and patch-proximity analyses.
4. Keep failed/contaminated channels out of phenotype calls unless a salvage rule is being tested explicitly.
# SPACEc-evaluation
