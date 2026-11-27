# SBAF: Spectral Band Adjustment Factors

This is a Python package for creating Spectral Band Adjustment Factors (SBAFs) using MetOp IASI observations. The IASI observations provide observed longwave radiation spectra at high spectral resolution, which are then convolved with spectral response functions to estimate the radiance that a given multispectral imager band would "see". This process can be done for different imager bands, and the resulting "simulated" radiances can be used to learn a regression to convert between the two measurement bands. Such a regression is known as a Spectral Band Adjustment Factor (SBAF) - and once created - it can be used to make one satellite image look as if it was observed by a different satellite. The SBAF can be created to map between radiances or brightness temperatures, depending on the intended application. 

We have created the `sbaf` package specifically to make ash RGB images produced using MTG FCI brightness temperatures look more like those obtained using GOES-16 ABI brightness temperatures.  Most of the code within this package is based on human-written code used to produce the "legacy" SBAFs, which are affected by a bug in the radiance to brightness temperature conversion: see "Mapping MTG-FCI imagery to GOES-ABI proxies" for more information on this. We show the differences in the ash RGB product produced using these legacy SBAFs (affected by the bug) and newly fitted ones (with the correct conversion between radiance and brightness temperature) below, as well as the ash RGB produced using the MTG FCI brightness temperatures without application of SBAFs. From a qualitative point of view, we consider the application of both the legacy and corrected SBAFs to improve the resemblance of the ash RBG images to those obtained using GOES-16.

![Ash RGB over western Europe from MTG-FCI on 2025-07-11: native FCI bands, old SBAFs and new IASI-refit SBAFs (top), and old minus new SBAF differences in each RGB component (bottom)](docs/ash_sbaf_comparison.png)

*Top: ash RGB from the native FCI bands, with the historical ("old") SBAFs,
and with the IASI-refit ("new") SBAFs. Bottom: old minus new SBAF
difference (K) in each RGB component (red: $T_{12.3} - T_{11.2}$, green:
$T_{11.2} - T_{8.4}$, blue: $T_{11.2}$). `make_ash_comparison.py` renders the top row.*


The remainder of this README.md is LLM-generated (Claude Opus 5.5), although parts of it are based on older, human-written README.md files.

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management:

```bash
uv sync
```

For downloading IASI data from EUMETSAT:
```bash
uv sync --extra download
```

For creating IASI datasets:
```bash
uv sync --extra dataset
```

## Usage

### 1. Downloading and working with Spectral Response Functions (SRFs)

SRF data is downloaded per sensor via the registry and cached in
`~/.cache/sbaf/srf/` (override with the `SBAF_DATA_DIR` environment
variable):

```python
import sbaf

sbaf.available_sensors()   # ['GOES16_ABI', 'HIMAWARI_9', 'MSG4_SEVIRI', 'MTG1_FCI']
sbaf.download("GOES16_ABI")

# All channels of a sensor
abi = sbaf.Instrument("GOES16_ABI")
srf = abi[14]

# Or a single channel directly
from sbaf import SpectralResponseFunction

srf = SpectralResponseFunction("GOES16_ABI", channel=14)
print(srf)  # Shows central wavelength and channel info

# Plot the spectral response curve
srf.plot()

# Evaluate response at a specific wavelength (μm)
response = srf(wavelength=11.2)

# Synthetic channel radiance from IASI hyperspectral radiances.
# `radiances` must be spectral radiance per unit wavenumber,
# mW/(m2 sr cm-1); get_response returns their SRF-weighted band average
# (integrated in wavenumber) in the same units.
radiance = srf.get_response(radiances, wavenumbers=wavenumbers)

# Then convert the band radiance to brightness temperature with the
# sensor-specific Planck coefficients
from sbaf import abi

bt = abi.radiance2BT(radiance, 14)
```

`get_response` is a linear band average of whatever it is given. Always
convolve radiances and convert the result to brightness temperature
afterwards. Averaging spectral brightness temperatures does not give the
channel brightness temperature, because the Planck function is nonlinear.
Passing `wavelengths=` (μm) instead of `wavenumbers=` only changes how the
sample locations are given; it does not convert per-wavelength radiance to
per-wavenumber radiance.

### 2. Downloading IASI data and creating datasets

**Step 1:** Register at [EUMETSAT](https://eoportal.eumetsat.int/) and store credentials in `~/.eumdac/credentials.json`:
```json
{"key": "your_consumer_key", "secret": "your_consumer_secret"}
```

**Step 2:** Download IASI L1C data:
```bash
python scripts/download_iasi.py /path/to/download/dir
```

By default this downloads data for 4 seasonal days in 2024. Specify custom dates with:
```bash
python scripts/download_iasi.py /path/to/download/dir -d 2024-01-15 -d 2024-07-15
```

**Step 3:** Unzip downloaded files:
```bash
python scripts/unzip_iasi.py /path/to/download/dir
```

**Step 4:** Process IASI files into Parquet datasets:
```bash
uv run scripts/create_iasi_dataset.py --iasi-dir /path/to/iasi/ --output-dir data/iasi/
```

This convolves IASI hyperspectral radiances with each sensor's SRFs, producing Parquet files with per-pixel brightness temperatures, geolocation, and cloud/land metadata.

### Reproducing the published SBAFs

The fitted SBAFs in `data/sbaf/` were created from 110 MetOp-B and MetOp-C
IASI L1C granules (four seasonal days in 2024). The exact granules are listed
in `data/iasi_products.txt`. To reproduce them bit-for-bit from a fresh
clone (EUMETSAT credentials set up as in step 1 above):

```bash
uv sync --extra download --extra dataset --extra fit

# 1. Download the exact IASI granules used
uv run python scripts/download_iasi.py /path/to/iasi/ --product-list data/iasi_products.txt
uv run python scripts/unzip_iasi.py /path/to/iasi/

# 2. Download the SRFs (archives are checked against pinned SHA-256 sums)
uv run python -c "import sbaf; [sbaf.download(s) for s in sbaf.available_sensors()]"

# 3. Convolve the IASI spectra with the SRFs into Parquet files. Run the
#    script directly (not via "python") so uv uses its pinned environment
uv run scripts/create_iasi_dataset.py --iasi-dir /path/to/iasi/ --output-dir data/iasi/

# 4. Refit the SBAFs into data/sbaf/ and check nothing changed
uv run python scripts/fit_sbafs.py --iasi-dir data/iasi/
git diff --exit-code data/sbaf/
```

All inputs are pinned: the granules by product ID, the SRF archives by
checksum (`sbaf/registry.py`), and the IASI reader
([iasi_nat_reader](https://github.com/ronnychou/iasi_nat_reader), not on
PyPI) by git commit.

Step 3 runs in its own environment, declared in the script's inline
metadata and locked in `scripts/create_iasi_dataset.py.lock` (NumPy 1.26.4,
SciPy 1.12.0, pandas 2.2.0, pyarrow 15.0.0, the versions that built the
published dataset). The SRF convolution with `scipy.integrate.simpson`
differs in the last bits of float64 between SciPy releases; with current
NumPy/SciPy the band radiances agree to ~1e-14 relative and the fitted
coefficients to ~1e-9 relative (predictions within 1e-10 K), but not
byte-for-byte. The pinned environment reproduces the Parquet values
exactly; this was verified for 2 of the 110 granules (one MetOp-B, one
MetOp-C).

The pipeline is deterministic — with the pinned Python version
(`.python-version`) and locked dependencies (`uv.lock`), repeated runs on the
same machine produce byte-identical JSON files. Across platforms/BLAS
implementations, the explicit singular-value truncation in `SBAF.fit`
(`SBAF.RCOND`) keeps coefficients stable to numerical precision.
`data/sbaf/metrics.json` records the held-out test RMSE, bias, and R² for
each fitted model together with the fit configuration.

The two metric files answer different questions:

- `metrics.json` scores the committed reference SBAFs on a random 20 % of
  the subsampled pixels. Training and test pixels come from the same
  granules and days, so it measures interpolation within the sampled
  scenes, not performance on unseen scenes.
- `grouped_metrics.json` refits each model with no group shared between
  training and test data: a 5-fold split over source granules, and a
  leave-one-month-out split (one sampled day per month, i.e. per season).
  The month split is the stricter one: MetOp-B and MetOp-C granules from
  the same day likely sample similar scenes, so a granule split may still
  leak scene information between training and test data. The file
  records the granule list hash, split definitions, held-out groups and
  sample counts per fold, per-fold in-sample (train) and out-of-sample
  (test) metrics, and pooled out-of-fold metrics. These refits are for
  evaluation only; they do not replace the reference coefficients.

```bash
uv run python scripts/evaluate_sbafs_grouped.py --iasi-dir data/iasi/
```

Load a fitted SBAF with:

```python
from sbaf import SBAF
sbaf = SBAF.load("data/sbaf/goes16_to_msg4_MSG4_CH09_d5.json")
```

### 3. Creating SBAFs

Fit a polynomial SBAF from paired sensor data:

```python
import numpy as np
from sbaf import SBAF

# X: source sensor brightness temperatures (n_samples, n_bands)
# y: target sensor brightness temperature (n_samples,)
sbaf = SBAF(degree=2)
sbaf.fit(X, y)

print(f"R² = {sbaf.score(X, y):.6f}")

# Save for later use
sbaf.save("goes16_to_msg4_ch10.json")
```

### 4. Applying SBAFs

Load a fitted SBAF and apply it to new observations:

```python
from sbaf import SBAF

sbaf = SBAF.load("goes16_to_msg4_ch10.json")
adjusted_bt = sbaf.predict(X_new)
```

### Mapping MTG-FCI imagery to GOES-ABI proxies

`data/sbaf/mtg1_to_goes16_*.json` contains degree-3 polynomial SBAFs that map
the MTG-FCI IR8.7/IR10.5/IR12.3 brightness temperatures to proxies for
GOES-R ABI bands 11/14/15 (the ash-RGB bands). Apply them to an FCI L1C
scene with:

```python
from scripts.apply_sbaf_mtg_fci import apply_sbafs, get_ash

ch11, ch14, ch15 = apply_sbafs(ir87, ir105, ir123)  # 2D arrays in K
ash_rgb = get_ash(ch11, ch14, ch15)
```

`scripts/apply_sbaf_mtg_fci.py` also contains a satpy-based example that
renders side-by-side ash RGBs with and without the adjustment. See
`data/sbaf/mtg1_to_goes16_provenance.json` for the origin of these
coefficients; `tests/test_mtg_sbaf.py` pins their exact numerical output.

The ash RGB comparison figure is fully reproducible: the FCI L1C scene it
uses (repeat cycle 0043 of 2025-07-11, chunks 29–41 covering Europe,
~240 MB) is pinned in `data/fci_files.txt` and downloaded from the
EUMETSAT Data Store with the same credentials setup as the IASI download:

```bash
uv sync --extra download
uv run python scripts/download_fci.py data/fci/

uv sync --extra ash
cd scripts && uv run python make_ash_comparison.py --fci-dir ../data/fci/
```



Two variants exist. **Use `mtg1_to_goes16_iasi_*_d3.json`** (the default in
`apply_sbaf_mtg_fci.py`): these are refit from the IASI dataset by
`scripts/fit_sbafs.py`, reproducible from `data/iasi_products.txt`, and are
consistent with FCI brightness temperatures from the operational (PUG/satpy)
radiance-to-BT conversion. The historical `mtg1_to_goes16_*_d3.json`
variant was trained on FCI BTs converted with a flawed formula and is only
self-consistent with inputs converted the same way — see
`data/sbaf/mtg1_to_goes16_provenance.json` for the full story. The
historical pipeline (bug included) can be re-run and verified against the
committed originals with `scripts/fit_sbafs_legacy.py`
(`uv sync --extra legacy`). The FCI
radiance-to-BT conversion in `sbaf/fci.py` uses the operational conversion
coefficients from the MTG FCI L1C file attributes (the same values satpy
applies when reading FCI L1C data), so `predict` inputs and the fitted
coefficients share one BT convention.

### Sensor-specific brightness temperature conversions

Convert between brightness temperature and radiance for individual sensors:

```python
from sbaf.abi import BT2radiance, radiance2BT

# GOES-16 ABI band 14
radiance = BT2radiance(280.0, band_id=14)
bt = radiance2BT(radiance, band_id=14)
```

```python
from sbaf.seviri import BT2radiance, radiance2BT

# MSG4 SEVIRI band 9
radiance = BT2radiance(280.0, band_id=9)
bt = radiance2BT(radiance, band_id=9)
```

## Supported sensors

| Sensor | Satellite | Registry name | Registered SRF channels | BT/radiance conversion bands | SRF Source |
|--------|-----------|---------------|-------------------------|------------------------------|------------|
| ABI | GOES-16 | `GOES16_ABI` | 8-16 | 7-16 (`sbaf.abi`) | [NOAA NESDIS](https://ncc.nesdis.noaa.gov/GOESR/) |
| SEVIRI | MSG-4 | `MSG4_SEVIRI` | 5-11 | 4-11 (`sbaf.seviri`) | [NWP SAF](https://nwp-saf.eumetsat.int/) |
| FCI | MTG-1 | `MTG1_FCI` | 10-16 | 10-16 (`sbaf.fci`) | [NWP SAF](https://nwp-saf.eumetsat.int/) |
| AHI | Himawari-9 | `HIMAWARI_9` | 7-16 | none | [NWP SAF](https://nwp-saf.eumetsat.int/) |

"Registered SRF channels" are the channels you can load with `Instrument` or
`SpectralResponseFunction(sensor, channel=...)`; they are set in
`sbaf/registry.py` and match the channels convolved into the IASI dataset
by `scripts/create_iasi_dataset.py`. The
downloaded SRF archives contain more bands (for example ABI band 7 and
SEVIRI band 4), but the registry does not expose them. "BT/radiance
conversion bands" are the bands accepted by `BT2radiance`/`radiance2BT` in
the sensor's conversion module.

## License

The source code is licensed under the [Apache License 2.0](LICENSE).

The fitted SBAFs and other files in `data/`, and the figures in `docs/`,
are licensed under [CC-BY-4.0](LICENSE-DATA). They are derived from EUMETSAT
data. When you reuse them, include the attribution "Contains modified
EUMETSAT Metop data 2026" (SBAFs) or "Contains modified EUMETSAT Meteosat
data 2026" (ash RGB figure).
