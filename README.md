# SPACEc-evaluation

Public evaluation workspace for running [SPACEc](https://github.com/yuqiyuqitan/SPACEc) on multiplexed tissue images.

This repository stores methodology, installation notes, and generic benchmark code. Research images, segmentation masks, cell matrices, specimen identifiers, local filesystem paths, and unpublished QC findings stay on the local machine and are not committed.

## Layout

```
SPACEc-evaluation/
├── README.md
├── configs/paths.example.yaml
├── docs/                 # Public installation and methodology notes
├── scripts/              # Evaluation scripts
├── notebooks/
├── results/              # Local tables; gitignored
├── figures/              # Local figures; gitignored
├── benchmarks/           # Local runtime measurements; gitignored
├── reports/              # Local evaluation reports; gitignored
└── logs/
```

## Local setup

1. Copy `configs/paths.example.yaml` to `configs/paths.yaml`.
2. Point the local config at read-only source data and the SPACEc checkout.
3. Write all new outputs under this repository.

Do not upload private research data to external services.

## Scope of the current evaluation

Phase 1 covers:

- ARM64 / NVIDIA GB10 GPU enablement for SPACEc 2.0.0 and Cellpose 4.3
- ROI-scale segmentation comparison against an existing production mask
- Visual review tools, including a napari comparison viewer

Phase 2 adds later-round nuclear comparison, nuclear expansion candidates, coordinate-aware viewing, and manual-validation support.

Phase 2B adds whole-slide channel QC, overview composites, and figure-review tools.

Phase 2C adds acquisition-metadata checks, reusable multiscale panels, and exploratory imaging-QC investigations.

Whole-slide segmentation, phenotyping, and spatial analysis are out of scope for these phases.

See:

- `docs/arm64_installation.md`
- `docs/segmentation_methodology.md`
- `docs/napari_viewer.md`
- `docs/multiscale_visualization.md`
- `docs/imaging_quality_control.md`
- `docs/grid_artifact_detection.md`
- `docs/roadmap.md`
