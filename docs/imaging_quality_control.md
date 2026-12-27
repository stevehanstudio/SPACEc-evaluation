# Imaging quality control

This evaluation treats exported multiplex images as processed products. Missing controls are recorded rather than assumed.

## Checks

- Compare the local imaging-order table with image channel labels
- Inventory whether prestain, blank, dye-inactivation, tile, exposure, and flat-field records exist
- Inspect suspected autofluorescence separately from nearby textured signal
- Compare same-fluorophore channels across rounds and same-round channels across fluorophores
- Compute exploratory correlations without treating correlation as proof of contamination

## Artifact masks

Candidate masks are reversible and stored separately from the source image. Invalid pixels are left invalid. They are not filled with zero and are not treated as marker-negative.

## Limits

A single specimen cannot validate a staining panel. Historical QC labels should be traced to their source files before they are treated as experimental facts.
