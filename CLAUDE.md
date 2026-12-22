# Deep Quality Estimation

Python package `deep_quality_estimation` (Poetry): quality prediction for brain tumor segmentation on a scale from 1 to 6 stars, inspired by Deep Quality Estimation (arXiv 2205.10355). It expects images in atlas space and the BraTS segmentation labels (see the README notes).

## Layout
- `deep_quality_estimation/`: package, the model weights are in `deep_quality_estimation/weights/`. `tests/`: pytest suite with data in `tests/data`. `docs/source/`: Sphinx documentation. `CONTRIBUTING.md`.

## Commands
```bash
poetry install --with dev
poetry run pytest --cov deep_quality_estimation --cov-report=xml
poetry run flake8 .
```
Python >= 3.9. Versions come from git tags (poetry-dynamic-versioning).

## Project-specific review points
- Input assumptions: atlas space, label values and image shape must be checked or documented where the model is called. Review changes that relax these checks with particular care.

## Rules for reviews and answers

- This repository is public, so everything you write here is public. Never quote patient data, credentials or private information about people.
- Claude only reviews and answers in this repository, it does not push to branches.
- Report problems that a change introduces and that you checked, with the file and line. Do not comment on formatting: it is done automatically by black (a maintainer comments `/format` on the pull request).
- Check the numerics of image code: array axes and orientation, voxel spacing, dtype and value range, and whether label maps stay integer-valued.
- Check that a change keeps the public API and the documented behavior (README, `docs/`) consistent, and that new behavior has a test.
