# CLAUDE.md

## Project Overview

SBAF (Spectral Band Adjustment Factor) is a Python package for creating and applying Spectral Band Adjustment Factors using MetOp IASI (Infrared Atmospheric Sounding Interferometer) data. It provides tools for reading spectral response functions (SRFs), converting between brightness temperature and radiance for satellite instruments (GOES-16 ABI, MSG4 SEVIRI), and fitting/applying polynomial SBAFs.

**Author:** Vincent Meijer (vrmeijer@tudelft.nl)
**Version:** 0.1.0
**Python:** >=3.11
**Package manager:** uv (build backend: hatchling)

## Repository Structure

```
sbaf/               # Main installable package
  __init__.py       # Public API: SpectralResponseFunction, Instrument, SBAF,
                    #   download, available_sensors, SRFNotFoundError
  srf.py            # SpectralResponseFunction class (core)
  instrument.py     # Instrument — all SRFs of one sensor
  registry.py       # Sensor registry, SRF download, data dir resolution
  sbaf.py           # SBAF class — sklearn-style fit/predict for polynomial SBAFs
  abi.py            # GOES-16 ABI brightness temp / radiance conversions
  seviri.py         # MSG4 SEVIRI brightness temp / radiance conversions
  fci.py            # MTG1 FCI brightness temp / radiance conversions
  model_selection.py  # Grouped k-fold splitting and CV metrics
scripts/            # Data download and processing scripts (all click CLIs)
  download_iasi.py  # Download IASI L1C data via eumdac (supports --product-list)
  unzip_iasi.py     # IASI file extraction
  create_iasi_dataset.py  # Convolve IASI spectra with SRFs -> Parquet
  fit_sbafs.py      # Deterministic SBAF fitting from the Parquet dataset
  evaluate_sbafs_grouped.py  # Granule-/month-held-out evaluation -> grouped_metrics.json
  fit_sbafs_legacy.py     # Historical (bug-included) MTG SBAF fit + verification
  download_fci.py   # Download the pinned FCI L1C chunks via eumdac
  make_ash_comparison.py  # Ash RGB comparison figure (native/old/new SBAFs)
  apply_sbaf_mtg_fci.py   # Apply MTG->GOES SBAFs; get_ash utility
data/
  iasi_products.txt # Manifest of the 110 IASI granules used for the SBAFs
  fci_files.txt     # Manifest of the FCI L1C chunks for the ash figure
  sbaf/             # Fitted reference SBAFs (JSON), metrics, provenance
  iasi/, fci/       # Local downloaded datasets (gitignored)
tests/              # pytest test suite
```

## Common Commands

```bash
# Install dependencies (includes dev group with pytest)
uv sync

# Install with optional extras
uv sync --extra download   # for IASI download scripts
uv sync --extra dataset    # for IASI dataset creation

# Run tests
uv run pytest

# Run a specific test file
uv run pytest tests/test_sbaf.py
```

## Code Conventions

- **Docstrings:** Use numpy docstring format (Parameters, Returns, Examples sections)
- **Class design:** Follow sklearn conventions — `fit()`/`predict()` pattern, trailing `_` for fitted attributes (e.g., `coef_`, `input_mean_`)
- **Imports:** Use `from sbaf.<module> import ...` for package imports
- **Testing:** pytest with `pytest.approx()` for floating-point comparisons
- **Naming:** Functions use `camelCase` for conversion functions (e.g., `BT2radiance`, `radiance2BT`); constants use `UPPER_SNAKE_CASE`; classes use `PascalCase`
- **Scripts:** Use click for CLI interfaces with sensible defaults
- **No linter/formatter configured** — follow existing code style

## Key Concepts

- **SRF (Spectral Response Function):** Defines how a satellite sensor responds to different wavelengths. The `SpectralResponseFunction` class reads SRF files and provides interpolation/integration.
- **SBAF:** Adjustment factors that correct for differences in spectral response between satellite instruments. The `SBAF` class fits multivariate polynomials via least squares.
- **Brightness Temperature (BT):** Temperature derived from radiance using Planck's law with instrument-specific coefficients.

## Important Notes

- Dependencies: numpy, pandas, scipy, matplotlib are core. click, eumdac are optional (for download scripts). iasi-nat-reader is optional (for dataset creation); it is not on PyPI and is pinned to a git commit via `[tool.uv.sources]`. SRF archives are pinned by SHA-256 in `sbaf/registry.py`. `scripts/create_iasi_dataset.py` carries PEP 723 inline metadata and a lock file (`create_iasi_dataset.py.lock`) pinning NumPy 1.26.4 / SciPy 1.12.0 — run it as `uv run scripts/create_iasi_dataset.py` to reproduce the dataset bit-for-bit; it also patches two NumPy-2 incompatibilities in iasi_nat_reader.
- Scripts in `scripts/` accept CLI arguments for paths. Run with `--help` for usage.
