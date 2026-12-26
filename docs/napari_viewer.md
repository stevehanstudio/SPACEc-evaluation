# Napari comparison viewer

The viewer is local-only. It reads research images from the gitignored path config.

```bash
conda activate napari-env
cd /path/to/SPACEc-evaluation
python scripts/napari_compare_rois.py --roi lymphoid
```

Controls:

- Marker image layers can be toggled independently.
- Label layers are named by configuration and start with production and DAPI-only Cellpose-SAM visible.
- The right-hand dock switches among the three validation regions.
- Click a label to select a cell; napari shows the label value and layer controls for measurements.

Available configs after Phase 1:

- production
- B_cpsam_dapi
- C_cpsam_dapi_panck
- D_cpsam_dapi_panck_vim
- E_cpsam_dapi_panck_cd45ro
