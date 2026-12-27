# Multiscale channel panels

`scripts/multiscale_panels.py` writes registered grayscale crops from a local multiplex pyramid.

## Coordinates

- Level-0 pixels
- Origin top-left
- Y increases downward, X increases rightward
- End coordinates are exclusive

A field of view in micrometers is converted with the local pixel size. Crops may be centered on a named ROI or on an explicit level-0 center. Nested rectangles mark the next smaller field when requested.

## Normalization

Supported modes:

- `independent`: percentile limits computed separately for each crop
- `fixed_channel`: limits estimated on the largest requested field and reused at finer scales
- `shared`: one pair of limits for all channels in the request
- `user`: caller-supplied limits

Original fluorescence values are not modified. Display limits are written to a JSON sidecar with the crop box, center, channels, and generation command.

## Usage

```bash
python scripts/multiscale_panels.py \
    --roi example_roi \
    --channels DAPI MARKER_A MARKER_B \
    --fov-um 500 200 100 \
    --output figures/example/
```

Named ROIs are resolved from local metadata. Do not hardcode specimen coordinates into the public script.
