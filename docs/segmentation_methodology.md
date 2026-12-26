# ROI segmentation methodology

This document describes the public computational procedure used for Phase 1. Specimen identifiers, local paths, and research-specific measurements stay in local reports.

## Scope

- Compare an existing production nuclear mask with SPACEc Cellpose-SAM on three fixed 4096 × 4096 validation regions.
- Do not run whole-slide segmentation.
- Treat the production mask as a reference comparator, not ground truth.

## Inputs

Each region is a registered multiplexed crop with a nuclear channel and optional structural channels. Pixel size is recorded in the local path config.

Configurations:

| ID | Input passed to SPACEc |
| --- | --- |
| A | Existing production DAPI-only mask |
| B | Cellpose-SAM, DAPI only |
| C | Cellpose-SAM, DAPI + one epithelial/structural channel |
| D | Cellpose-SAM, DAPI + two structural channels |
| E | Cellpose-SAM, DAPI + epithelial and immune structural channels |

A second nuclear acquisition from a later imaging round is inspected for registration and intensity before any extra segmentation run.

## SPACEc / Cellpose-SAM channel handling

SPACEc `cell_segmentation` is called with `input_format="Channels"`, `model="cpsam"`, `diameter=None`, `flow_threshold=0.4`, `cellprob_threshold=0.0`, and `batch_size=8`.

Observed behavior in SPACEc 2.0.0 with Cellpose 4.3:

1. DAPI-only mode keeps only the nuclear image and passes a 2D array to Cellpose. Cellpose-SAM pads grayscale internally.
2. When membrane channels are supplied, SPACEc max-projects them into `segmentation_channel`.
3. SPACEc then stacks `[membrane, zeros, nucleus]` and, for Cellpose-SAM, sets `channel_axis=-1`. The Cellpose 3 `channels=[1, 3]` argument is ignored by Cellpose 4.
4. Cellpose `eval()` keeps its default `normalize=True`. SPACEc does not apply an extra percentile stretch before segmentation.
5. A 4096 × 4096 crop is below the default SPACEc tiling threshold of 5000, so each region is segmented as one image. Cellpose still uses its internal 256 px tiles.

## Boundary handling

- Production masks are cropped from the whole-slide label image onto the same region coordinates.
- Candidate masks are generated on that crop.
- Objects touching the crop border are retained and counted separately.
- No nuclear expansion is applied in this benchmark.

## Metrics

For each region and configuration:

- cell count
- density per mm²
- median area and equivalent diameter
- mask coverage
- touching-mask percentage
- runtime and peak PyTorch GPU memory
- object matching at IoU ≥ 0.5 against the production mask
- foreground IoU
- potential splits and merges, defined as one object overlapping at least two partners that each cover ≥ 10% of its area

## Visual review

Local figures show the nuclear channel, a structural composite, production and candidate outlines, disagreement maps, and magnified crops with physical scale bars. An interactive napari viewer loads the same regions, marker channels, and toggleable label layers.

## Launching the viewer

```bash
conda activate napari-env
python scripts/napari_compare_rois.py --roi lymphoid
```

Use the dock widget to switch regions. Marker layers can be toggled independently of the label layers.
