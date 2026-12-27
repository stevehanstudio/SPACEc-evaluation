# Grid artifact detection

Periodic intensity structure is measured from image data. Preliminary visual estimates are not used as ground truth.

## Measurements

- Robust row and column residual profiles
- Profile autocorrelation
- Two-dimensional Fourier peak, preferring the fundamental over harmonics
- Tile-template summaries when a period can be estimated

Tissue masks and detrending reduce the influence of large biological structures and empty fill.

## Correction pilot

A limited crop-level pilot may compare additive, multiplicative, template, and notch approaches. Correction quality is checked on held-out regions. A method is not selected only because the image looks smoother. Whole-slide correction is out of scope unless a later review accepts a method.

BaSiC or similar flat-field tools require a tile stack or flat-field frames. If those inputs are absent, the method is skipped.
