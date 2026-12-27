# Napari comparison viewer

The viewer is local-only. It reads research images from the gitignored path config.

```bash
conda activate napari-env
cd /path/to/SPACEc-evaluation
python scripts/napari_compare_rois.py --roi lymphoid
```

Manual review set:

```bash
python scripts/11_prepare_manual_validation.py
python scripts/manual_validation.py
```

## Layer names

Visible label layers use descriptive names. Internal configuration IDs remain in layer metadata.

- Production — Original BladderDIVE DAPI masks
- B — Cellpose-SAM / DAPI
- C — Cellpose-SAM / DAPI + PanCK
- D — Cellpose-SAM / DAPI + PanCK + VIM
- E — Cellpose-SAM / DAPI + PanCK + CD45RO
- F — Cellpose-SAM / DAPI2
- G / H / I — Nuclear expansion 1 / 2 / 3 µm

## Outline colors

All objects in a configuration share one outline color:

| Configuration | Color |
| --- | --- |
| Production | yellow |
| B | cyan |
| C | magenta |
| D | lime |
| E | orange |
| F | red |

The viewer applies a direct label colormap rather than storing a preferred color only in metadata. Default display is thin contours. Opacity, contour thickness, and optional random object colors are adjustable. A two-configuration comparison can keep a second outline visible.

## Visualization presets

- A. Nuclear inspection: DAPI grayscale
- B. DAPI comparison: DAPI and DAPI2 independently toggleable, with optional contrasting colors
- C. Tissue architecture: DAPI + PanCK + VIM
- D. Immune microenvironment: DAPI + PanCK + CD45RO + CD68
- E. Segmentation comparison: grayscale DAPI with colored mask outlines
- F. Custom: user-controlled channel visibility

Marker channels remain individually accessible. Display settings are saved locally under the gitignored results directory.

Channel colors follow the original multiplex palette, with brighter display colors for very dark nuclear channels so nuclei remain visible.

## Coordinates

The coordinate dock reports ROI name, local pixel coordinates, whole-slide pixel coordinates, and physical micrometre coordinates. Selecting a label reports object ID, area, equivalent diameter, whole-slide centroid, original production ID when available, and overlapping IDs from other configurations. A copy button places the current coordinate string on the clipboard.

A downsampled overview image is shown when the local overview figure exists.

## Keyboard shortcuts

- `1`–`6`: production through F
- `g` / `h` / `i`: expansion G / H / I
- `a`: swap the active and comparison configurations
- `b`: toggle boundary-only display
- `n`: jump to the next disagreement location

Switching configurations preserves the current camera center and zoom.
