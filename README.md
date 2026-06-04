# Radar Forest Disturbance Monitoring with Sentinel-1 and ALOS PALSAR

This repository is a compact, reproducible radar remote-sensing demo for
forest disturbance monitoring over the Šumava National Park / Bavarian
Forest region on the Czech-German border. The site is a well-known European
spruce disturbance landscape affected by bark beetle outbreaks, wind damage,
and forest management.

The project uses public satellite data in Google Earth Engine:

- Sentinel-1 C-band VV/VH time series for alert-style disturbance detection.
- ALOS PALSAR / PALSAR-2 L-band yearly mosaics for pre/post comparison.
- Hansen Global Forest Change loss-year labels for lightweight validation.

**Study area context**

![Study area locator map](figures/fig00_study_area_locator.png)

**Sentinel-1 disturbance map**

![Sentinel-1 disturbance map](figures/fig07_s1_disturbance_map.png)

## Why radar?

Optical forest-loss maps are powerful, but cloud, smoke, haze, and daylight
constraints limit near-real-time monitoring. Synthetic Aperture Radar (SAR)
is active, cloud-penetrating, and sensitive to vegetation structure, so canopy
loss, windthrow, harvest, fire, and bark-beetle mortality can produce
measurable backscatter changes.

## Why C / L / P band behavior matters

Radar wavelength controls how deeply the signal interacts with the canopy.

| Band | Example missions | Main interaction | Disturbance relevance |
|---|---|---|---|
| C-band | Sentinel-1 | upper canopy, leaves, small branches | frequent observations; good for rapid canopy-change signals |
| L-band | ALOS PALSAR, NISAR, ROSE-L | branches and larger woody structure | better sensitivity to structural loss and some under-canopy change |
| P-band | BIOMASS | trunks and high-biomass structure | useful for biomass and severe structural disturbance |

The core detector code is band-agnostic: it works on a one-dimensional dB
time series, so the same baseline logic can be reused for denser future
L-band and P-band products after mission-specific preprocessing.

## What is included

- [notebooks/01_sentinel1_forest_disturbance_demo.ipynb](notebooks/01_sentinel1_forest_disturbance_demo.ipynb):
  Sentinel-1 VV/VH time-series extraction, pixel sampling, baseline
  disturbance detection, Hansen comparison, and a mapped alert layer.
- [notebooks/02_alos_palsar_longwave_comparison.ipynb](notebooks/02_alos_palsar_longwave_comparison.ipynb):
  ALOS PALSAR / PALSAR-2 L-band 2017 vs. 2020 HH/HV comparison and threshold
  validation.
- [src/change_detection.py](src/change_detection.py):
  median-drop, z-score, CUSUM, and sequential probabilistic change detectors.
- [src/validation.py](src/validation.py):
  confusion matrix, precision, recall, F1, IoU, precision-recall curve, and
  temporal agreement helpers.
- [src/data_utils.py](src/data_utils.py):
  Google Earth Engine helpers for Sentinel-1, ALOS PALSAR, Hansen labels, and
  AOI sampling.

## Current demo outputs

- Sentinel-1 AOI time series: `figures/fig01_s1_aoi_timeseries.png`
- Example alerted pixel time series: `figures/fig02_s1_pixel_examples.png`
- Precision-recall and confusion summaries: `figures/fig03_*`, `figures/fig04_*`
- ALOS PALSAR L-band delta distributions and threshold sweep: `figures/fig05_*`,
  `figures/fig06_*`
- Study-area locator and disturbance map: `figures/fig00_*`, `figures/fig07_*`

The validation numbers are intended as workflow diagnostics, not final
scientific accuracy. Hansen loss year is annual and can miss partial canopy
or bark-beetle disturbance, so the metrics are best read as relative checks
between simple detectors and bands.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
earthengine authenticate
jupyter lab notebooks/
```

Set `GEE_PROJECT` in the notebook setup cells if your Earth Engine account
requires a specific Google Cloud project.

Logic tests that do not require Earth Engine:

```bash
PYTHONPATH=. python tests/test_change_detection.py
PYTHONPATH=. python tests/test_data_utils_assembly.py
```

## How this extends to NISAR / BIOMASS / ROSE-L

- **NISAR / ROSE-L:** replace the PALSAR yearly pre/post comparison with dense
  L-band time series, add L-band-specific preprocessing, and run the same
  probabilistic detector per polarization.
- **BIOMASS:** calibrate P-band stable/loss distributions against biomass
  reference data and focus on severe structural disturbance and biomass
  change.
- **Multi-frequency fusion:** combine Sentinel-1 C-band, L-band, and where
  available P-band evidence through posterior or score-level fusion to reduce
  false alerts and improve sensitivity to different disturbance types.

## Data sources

- Sentinel-1 GRD: ESA Copernicus, via Google Earth Engine.
- ALOS PALSAR / PALSAR-2 yearly mosaics: JAXA, via Google Earth Engine.
- Hansen Global Forest Change: Hansen et al. 2013, via Google Earth Engine.
