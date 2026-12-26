# Public repository privacy rules

This repository is public.

## Allowed in Git

- Generic installation procedures
- Hardware and software versions
- Segmentation methodology that does not identify a specimen
- Scripts that read local paths from a gitignored config file

## Kept local

- Absolute paths to research projects
- Specimen or slide identifiers
- Research inventories, cell-type counts, and unpublished QC findings
- Images, masks, matrices, figures, and ROI coordinates
- Local evaluation reports that contain those results

## Git history note

Earlier commits already contain local paths, a specimen identifier, inventory tables, and QC summaries. Those commits are left unchanged. Future commits should not add more research-specific material.
