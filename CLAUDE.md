# Deep Quality Estimation

Python package `deep_quality_estimation` (Poetry): quality prediction for brain tumor segmentation on a scale from 1 to 6 stars, inspired by Deep Quality Estimation (arXiv 2205.10355). It expects images in atlas space and the BraTS segmentation labels (see the README notes).

## Layout
- `deep_quality_estimation/`: package, the model weights are in `deep_quality_estimation/weights/`. `tests/`: pytest suite with data in `tests/data`. `docs/source/`: Sphinx documentation. `CONTRIBUTING.md`.

## Commands
```bash
poetry install
poetry run pytest --cov deep_quality_estimation --cov-report=xml
poetry run flake8 . --select=E9,F63,F7,F82
```
Python >= 3.10. Versions come from git tags (poetry-dynamic-versioning).

## Project-specific review points
- Input assumptions (README): images in atlas space, and BraTS-style labels (1 necrotic and non-enhancing tumor core, 2 peritumoral edema, 3 enhancing tumor, where 4 from older data is also supported). Check that these are validated or documented where the model is called. Review changes that relax these checks with particular care.

## Rules for reviews and answers

- This repository is public, so everything you write here is public. Never quote patient data, credentials or private information about people.
- Claude pushes only when a user with write access asks for it with `@claude`. It never pushes to the default branch and never force-pushes. It works on the branch of the pull request, or on a new branch. For a pull request from a fork, it pushes to a branch `pr-N` of this repository, not to the fork. A review that nobody asked to fix does not push.
- Report problems that a change introduces and that you checked, with the file and line. Do not comment on formatting: the lint workflow checks it with black, and a separate autoformat workflow fixes it. Never write a slash command (a word that starts with `/`) in a comment, because comments can trigger that workflow.
- Check the numerics of image code: array axes and orientation, voxel spacing, dtype and value range, and whether label maps stay integer-valued.
- Check that a change keeps the public API and the documented behavior (README and the Sphinx documentation in `docs/source`, where the repository has one) consistent, and that new behavior has a test.
