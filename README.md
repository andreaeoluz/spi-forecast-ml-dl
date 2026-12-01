# Satellite-Based SPI Forecasting with Machine and Deep Learning

Code, data and results for the manuscript

> **Satellite-Based Drought Forecasting Across Multiple Horizons: A Comparative Analysis of Machine and Deep Learning**
> Andréa Eliza de Oliveira Luz, Felipe Nascimento Souza, Fellipe Mira Chaves and Rogério Galante Negri
> São Paulo State University (Unesp), Institute of Science and Technology, and Graduate Program in Natural Disasters (Unesp/Cemaden)

The study compares Random Forest (RF), XGBoost and a deliberately simple ConvLSTM3D for forecasting the 3-month Standardized Precipitation Index (SPI-3) `Q` months after a `P`-month input window, in two hydroclimatically distinct areas of Brazil: Cáceres (Area 1, Pantanal) and Itamarati (Area 2, Amazon), using monthly CHIRPS precipitation from 1994 to 2025.

---

## Method in brief

| Component | Setting |
|---|---|
| Data | Monthly CHIRPS precipitation per pixel, 1994–2025, exported with Google Earth Engine |
| Inputs | Precipitation, SPI-3 and its one-step change ΔSPI-3 over the `P`-month window (3 channels) |
| Split | Training 1994–2018, validation 2019–2024, test 2025. The SPI Gamma fit uses the training period only, and validation and test SPI are computed incrementally (no leakage) |
| ConvLSTM3D | Stacked ConvLSTM3D cells with batch normalization, sequence-to-one encoder without attention, residual refinement and convolutional head; it predicts the Q-step SPI change, added to the last observed SPI (persistence anchor); Smooth L1 loss (β = 0.5) |
| RF and XGBoost | Per-pixel windows flattened into 3 × P features, on 10% of the pixels sampled once and shared by all partitions |
| Tuning | Randomized search with the WI as criterion: five-fold time-series cross-validation for RF and XGBoost, six candidates on a chronological split for ConvLSTM3D |
| Grid | `P ∈ {3, 6, 9, 12}` × `Q ∈ {1, 3, 6, 9, 12}` × 3 models × 2 areas; each model predicts its single target month directly |
| Metrics | Willmott index of agreement (WI), RMSE and MAE over valid pixels |

All defaults are in `config.py` and correspond to the configuration reported in the manuscript.

---

## Repository structure

```
├── main.py                       # Full experiment grid for one area (ConvLSTM3D, RF and XGBoost, all P x Q)
├── config.py                     # Area selection, split dates, search spaces and hyperparameters
├── utils_data.py                 # Data loading, leakage-free SPI, split indices, caching
├── dataset.py                    # Spatiotemporal windows (SPIDataset)
├── data_preparation.py           # Flattened feature matrices for RF and XGBoost
├── model_convlstm3d.py           # ConvLSTM3D
├── model_classic.py              # RF and XGBoost search, training and evaluation
├── train_model.py                # ConvLSTM3D training (masked Smooth L1) and random search
├── metrics.py                    # WI, RMSE and MAE (mask-aware)
├── plots.py                      # Training curves (called during training)
├── visualization_spi.py          # Per-run prediction maps and GeoTIFFs (called by main.py)
├── data_acquisition/
│   └── export_chirps_gee.ipynb   # Export of the monthly CHIRPS precipitation per pixel (Google Earth Engine)
├── data/
│   ├── pr_Area1.xlsx             # Monthly precipitation per pixel, Area 1
│   └── pr_Area2.xlsx             # Monthly precipitation per pixel, Area 2
└── EXPERIMENTS_AREA1/metrics/, EXPERIMENTS_AREA2/metrics/   # Results reported in the manuscript
```

---

## Installation

```bash
git clone https://github.com/andreaeoluz/spi-forecast-ml-dl.git
cd spi-forecast-ml-dl
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.9 was used. Install the PyTorch build that matches your CUDA driver (see pytorch.org); a GPU is recommended for the ConvLSTM3D. The experiments were run on an NVIDIA RTX 4090 (CUDA 12.4) with 64 GiB of RAM.

---

## Data

The monthly precipitation of both areas is included in `data/` (one row per pixel, one column per month), so the experiments can be run without downloading anything.

To regenerate it, run `data_acquisition/export_chirps_gee.ipynb` with your Google Earth Engine project (`initialize_gee(project=...)`). The notebook aggregates daily CHIRPS (`UCSB-CHG/CHIRPS/DAILY`) into monthly totals over the bounding box of the selected area and saves one Excel file; set the coordinates of Area 1 or Area 2 in `main()` and rename the output to `data/pr_Area1.xlsx` or `data/pr_Area2.xlsx`.

---

## Reproducing the experiments

Each area is run separately, selected with the environment variable `SPI_AREA`:

```bash
SPI_AREA=Area1 python main.py    # reads data/pr_Area1.xlsx, writes EXPERIMENTS_AREA1/
SPI_AREA=Area2 python main.py    # reads data/pr_Area2.xlsx, writes EXPERIMENTS_AREA2/
```

For each (P, Q), `main.py` tunes, trains and evaluates the three models and saves them under `EXPERIMENTS_<AREA>/P{P}_Q{Q}/<model>/`. At the end it gathers all runs into `EXPERIMENTS_<AREA>/metrics/test_results_all_models.xlsx` and `best_params_all_models.xlsx`. Rows marked `test_source = "validation_as_test"` (too few test windows for that (P, Q)) are not held-out results.

Seeds are fixed in `config.py`, but results can differ slightly across hardware and library versions because of non-deterministic GPU operations.

---

## Results included

| File | Content |
|---|---|
| `EXPERIMENTS_AREA1/metrics/test_results_all_models.xlsx` | Test-period WI, RMSE and MAE for every model and (P, Q), Area 1 |
| `EXPERIMENTS_AREA1/metrics/best_params_all_models.xlsx` | Selected hyperparameters, Area 1 |
| `EXPERIMENTS_AREA2/metrics/test_results_all_models.xlsx` | Test-period WI, RMSE and MAE for every model and (P, Q), Area 2 |
| `EXPERIMENTS_AREA2/metrics/best_params_all_models.xlsx` | Selected hyperparameters, Area 2 |

---

## Related repositories

| Repository | Content |
|---|---|
| [spi-forecast-continuous](https://github.com/andreaeoluz/spi-forecast-continuous) | Continuous SPI forecasting with ConvLSTM representation learning |
| [drought_forecast_binary](https://github.com/andreaeoluz/drought_forecast_binary) | Binary forecasting of rare drought events |
| [drought-datasets](https://github.com/andreaeoluz/drought-datasets) | Datasets for drought forecasting in Brazil |
| [review_droughtDL](https://github.com/andreaeoluz/review_droughtDL) | Systematic review of deep learning for drought |

---

## Citation

The citation will be added when the manuscript is published.

## Acknowledgments

This research was supported by the São Paulo Research Foundation (FAPESP) and the National Council for Scientific and Technological Development (CNPq).

## License

MIT, see [LICENSE](LICENSE).
