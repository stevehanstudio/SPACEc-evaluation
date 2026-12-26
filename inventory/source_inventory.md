# Source inventory

Inspected 2026-12-26. All paths below are read-only sources. No image or matrix files were copied into this evaluation directory.

## Repositories

| Item | Value |
| --- | --- |
| BladderDIVE | `/home/steve/Projects/HeLab/BladderDIVE` |
| BladderDIVE git | `main` at `daffebe`; dirty working tree in `README.md` and `notebooks/compare_pixel_intensities_inmask_vs_all.ipynb` |
| SPACEc | `/home/steve/Projects/Bioinformatics/SPACEc` |
| SPACEc git | `master` at `495b1bc` (`v2.0.0-6-g495b1bc`), clean |
| Installed SPACEc | conda env `spacec`, version 2.0.0, imported from site-packages |

BladderDIVE uncommitted changes were left untouched.

## Local data footprint

| Directory | Size | Contents |
| --- | ---: | --- |
| `BladderDIVE/raw` | 187G | Aivia TIFF and six H&E SVS files |
| `BladderDIVE/input` | 237G | 23 channel TIFFs plus H&E preparations |
| `BladderDIVE/data` | 128G | Registered CellDIVE Zarr and H&E at CellDIVE resolution |
| `BladderDIVE/output` | 229G | Masks, h5ad matrices, ROI bakeoff, presentation figures |

Historical PIPEX locations in BladderDIVE docs (`/mnt/data/Projects/HeLab/pipex` and `/mnt/data/Projects/HeLab/bladder_proteomics_data`) are not mounted. Current analysis uses files inside the BladderDIVE tree.

## Image

- Store: `data/CellDIVE_SLIDE-045.zarr`
- Pyramid levels: 0–4, chunks `(1, 1024, 1024)`
- Level 0: `(23, 64624, 73957)` `uint16`
- Channel order matches `qc_config.yaml`: DAPI, CD45, CD3E, Ki67, CD8a, VIM, CD68, HLADR, CD31, ACTA2, CD20, CD163, CD44, PANCK, CD38, CD11c, PDGFRA, COL1A1, CD14, EPCAM, CD56, CD45RO, DAPI2

## Segmentation masks

Production mask used by QC, napari, and the protein matrix:

- `output/cellpose_output/cellpose_masks_dapi_only_9tiles.zarr`
- Cellpose `cyto3`, DAPI only, 9 tiles, 926,005 detected cells
- Level-0 mask shape `(64624, 73957)` `uint32`

Other whole-slide Cellpose masks:

| Mask | Cells |
| --- | ---: |
| `cellpose_masks_126tiles` | 1,083,650 |
| `cellpose_masks_dapi_only_9tiles` | 926,005 |
| `cellpose_masks_dapi+panck_9tiles` | 940,356 |
| `cellpose_masks_dapi+vim_9tiles` | 1,068,294 |
| `segmentation_summary.txt` (dapi+panck+cd45) | 969,850 |

## Single-cell tables

All production h5ad files contain 926,006 cells and 23 markers.

| File | Extra content |
| --- | --- |
| `celldive_protein_matrix.h5ad` | intensities, area, centroids, spatial |
| `celldive_protein_matrix_continuous.h5ad` | continuous intensities |
| `celldive_protein_matrix_celltypes.h5ad` | `cell_type`, `qc_label`, `is_clean` |
| `celldive_protein_matrix_celltypes_umap_leiden.h5ad` | UMAP, Leiden, PCA |
| `celldive_protein_matrix_qc.h5ad` | per-cell QC flags; 854,727 `qc_pass` |

`cell_id` starts at 0. The Cellpose summary reports 926,005 cells, while the matrix has 926,006 rows. Evaluation code should join on mask labels carefully and not assume a 1-based Cellpose ID without checking.

### Production cell-type counts

| Cell type | Cells |
| --- | ---: |
| Myofibroblast | 261,073 |
| Artifact_Spillover | 146,584 |
| Unassigned | 106,703 |
| Collagen_stroma | 95,916 |
| Mesenchymal | 68,725 |
| Epithelial_EPCAM | 61,775 |
| Endothelial | 53,082 |
| Fibroblast | 48,012 |
| CD8_T | 34,340 |
| Epithelial | 15,686 |
| B_cell | 8,394 |
| CD4_T | 7,244 |
| T_cell | 7,052 |
| Other_immune | 4,001 |
| Macrophage | 2,217 |
| Dendritic | 2,094 |
| Monocyte | 1,977 |
| M2_like | 710 |
| NK_cell | 421 |

The later failed-channel review concluded that `Epithelial_EPCAM` and `Fibroblast` labels are not trustworthy, and that CD20-based B-cell calls need a T-cell veto.

## Validation ROIs

Three 4096×4096 crops already exist for segmentation comparison:

| ROI | Origin yx | Production DAPI-only cells |
| --- | --- | ---: |
| lymphoid | 21600, 58560 | 11,614 |
| vascular | 59632, 47968 | 22,623 |
| invasive | 58256, 50688 | 13,010 |

Existing bakeoff compared production DAPI-only masks with Cellpose and InstanSeg on these ROIs. Scores are in `output/bakeoff_scores.csv`.

## QC snapshot

`qc/SLIDE-045/qc_summary.json` overall status is `fail`:

- Image: illumination CV and vignetting fail; bleedthrough correlation fail
- Segmentation: tile density MAD-z fail; DAPI-in-mask ratio pass
- Marker: CD20, CD38, and COL1A1 flagged failed by the automated QC
- Spatial: density CV fail

The later channel review is more specific than automated QC: PDGFRA and EPCAM failed, CD20 is contaminated, and EPCAM was a false pass.

## SPACEc surface relevant to this dataset

SPACEc 2.0 can take this project from images or from an existing cell table:

- Segmentation: `sp.tl.cell_segmentation` with Cellpose, tiling, and feature extraction
- Table ingest: `sp.pp.read_segdf`, `sp.pp.filter_data`, `sp.pp.format`, `sp.hf.make_anndata`
- Spillover: `sp.pp.compensate_cell_matrix`
- Clustering / annotation: `sp.tl.clustering`, `sp.tl.subclustering`, `sp.tl.suggest_annotation`, `sp.tl.annotate_clusters`
- Spatial: `sp.tl.neighborhood_analysis`, `sp.tl.identify_interactions`, `sp.tl.patch_proximity_analysis`
- Visualization: mask overlays, UMAP, neighborhood maps, patch QC

The installed env uses Cellpose 4.3, so SPACEc will default to Cellpose-SAM unless the model is set explicitly. BladderDIVE production masks were generated with Cellpose `cyto3`.

## Hardware / environment

- GPU present: NVIDIA GB10, driver 580.196.07, CUDA 13.0 reported by `nvidia-smi`
- Current `spacec` env: PyTorch 2.5.1 CPU build, `torch.cuda.is_available() == False`
- Disk free on the project filesystem: about 777G
