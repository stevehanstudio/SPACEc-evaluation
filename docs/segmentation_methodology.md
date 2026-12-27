# ROI segmentation methodology

This document describes the public computational procedure. Specimen identifiers, local paths, ROI coordinates, and research-specific measurements stay in local reports.

## Scope

- Compare an existing production nuclear mask with SPACEc Cellpose-SAM on three fixed validation regions.
- Do not run whole-slide segmentation.
- Treat the production mask as a reference comparator, not ground truth.
- Treat nuclear expansion as a territory approximation, not verified whole-cell segmentation.

## ROI selection

Validation regions are selected by an algorithmic marker-density search on a downsampled pyramid level. The search maximises local high-signal density for a configured marker set. Region names are selection labels for that search. They are not confirmed histopathological diagnoses.

## Inputs

Each region is a registered multiplexed crop with a nuclear channel and optional structural channels. Pixel size is recorded in the local path config.

Configurations:

| ID | Input passed to SPACEc |
| --- | --- |
| A | Existing production nuclear mask |
| B | Cellpose-SAM, primary nuclear channel |
| C | Cellpose-SAM, nuclear + one epithelial/structural channel |
| D | Cellpose-SAM, nuclear + two structural channels |
| E | Cellpose-SAM, nuclear + epithelial and immune structural channels |
| F | Cellpose-SAM, later-round nuclear channel only |
| G / H / I | 1 / 2 / 3 µm nearest-label expansion of B |

## Production model provenance

Historical production identity is determined from run artifacts, container records, and the segmentation script that wrote those artifacts. The currently installed Cellpose version is not sufficient evidence. A summary field copied from a CLI default can disagree with the weights actually loaded by Cellpose 4.

## SPACEc / Cellpose-SAM channel handling

SPACEc `cell_segmentation` is called with `input_format="Channels"`, `model="cpsam"`, `diameter=None`, `flow_threshold=0.4`, `cellprob_threshold=0.0`, and `batch_size=8`.

Observed behavior in SPACEc 2.0.0 with Cellpose 4.3:

1. Nuclear-only mode keeps only the nuclear image and passes a 2D array to Cellpose. Cellpose-SAM pads grayscale internally.
2. When membrane channels are supplied, SPACEc max-projects them into `segmentation_channel`.
3. SPACEc then stacks `[membrane, zeros, nucleus]` and, for Cellpose-SAM, sets `channel_axis=-1`. The Cellpose 3 `channels=[1, 3]` argument is ignored by Cellpose 4.
4. Cellpose `eval()` keeps its default `normalize=True`.
5. A crop smaller than the default SPACEc tiling threshold of 5000 is segmented as one image. Cellpose still uses its internal 256 px tiles.

Configuration F uses the same settings as B, substituting the later-round nuclear channel.

## Nuclear expansion

Expansion starts from the B nuclear mask and preserves original label identities. Background pixels within the requested physical radius are assigned to the nearest original nucleus. Shared territory is resolved by nearest-label distance. Original nuclear masks are stored separately.

## Boundary handling

- Production masks are cropped from the whole-slide label image onto the same region coordinates.
- Candidate masks are generated on that crop.
- Objects touching the crop border, or lying within a fixed interior margin, are counted separately from interior disagreements.

## Metrics

For each region and configuration:

- cell count
- density per mm²
- median area and equivalent diameter
- mask coverage
- touching-mask percentage
- runtime and peak PyTorch GPU memory
- greedy one-to-one object matching at IoU ≥ 0.5
- matched centroid displacement and area difference
- unmatched objects in both directions
- foreground IoU
- potential splits and merges, defined as one object overlapping at least two partners that each cover ≥ 10% of its area

Matching reports the definition and both object-count denominators.

Nuclear-channel comparison before segmentation includes intensity distributions, foreground and background intensity, dynamic range, acquisition saturation at the integer ceiling, display clipping, local contrast, boundary gradient, adjacent-nucleus valley intensity, and global plus local registration.

## Channel QC and overview figures

Whole-slide channel QC uses a downsampled pyramid level for display and streams level-0 pixels for intensity and acquisition-ceiling statistics. Downsampled maxima are not used to infer original saturation. Overview composites assign markers to RGB channels and normalize each channel independently. Overlapping display colors are not single-cell co-expression evidence.

A local figure index lists review order, color assignments, normalization, and interpretation limits.

## Visual review

Local figures show nuclear channels under identical and independent intensity scales, segmentation outlines, disagreement maps, expansion rings, and downsampled whole-slide overviews. An interactive napari viewer loads the same regions, marker channels, and toggleable label layers.

## Launching the viewer

```bash
conda activate napari-env
python scripts/napari_compare_rois.py --roi lymphoid
```
