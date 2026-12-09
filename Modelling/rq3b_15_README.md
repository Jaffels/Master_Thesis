# rq3b_15: 2026 holdout + bigger Swiss model (exploratory, 5 Dec 2026)

Two extra checks for RQ3b. None of this changes the thesis results or anything in Clean/ or Modelling/.

1. **Fresh holdout, Jan-Aug 2026.** TFT, LightGBM, graph network and ens3 trained only on data before
   each fold, tested on 2026. 2026 was never used before. 2025 is re-run only as burn-in for the daily
   ewp30 recalibration.
2. **Bigger Swiss model.** CH node with all Swiss series, plus a 7-day hourly encoder, width 128,
   5 seeds; folds 2021-01 to 2026-08. Designed after seeing the 2021-25 results, so only 2026 is a clean test.

EPEX: `Clean/Data/views/rq3_epex_2026.parquet` comes from `Clean/build_epex_2026.py`, which reuses the clean-layer code
on EpexSpot_curr. Values for 2016-2025 are identical to `Clean/Data/views/rq3_epex.parquet` (checked).
EpexSpot_curr has no continuous-intraday data for 2026, so the 27 `ch_idc_*` features are dropped in
every run here. All other EPEX features (DA curves, block bids, IDA1/IDA2 results and curves) cover 2026.

## Files
| What | Where |
|---|---|
| EPEX features incl. 2026 | `Clean/build_epex_2026.py` → `Clean/Data/views/rq3_epex_2026.parquet`, `_rq3_epex_dictionary_2026.csv`, `build_epex_features_2026_report.txt` |
| A: TFT + LightGBM, 2026 holdout | `Modelling/rq3b_15a_h26_tft.py` → `Modelling/Output/rq3b_15a_h26_tft/` |
| B: graph network + ens3, 2026 holdout | `Modelling/rq3b_15b_h26_stgnn.py` → `Modelling/Output/rq3b_15b_h26_stgnn/` |
| C: bigger Swiss model | `Modelling/rq3b_15c_big_ch.py` → `Modelling/Output/rq3b_15c_big_ch/` |
| Colab driver (A → B → C) | `Modelling/rq3b_15_runs.ipynb` |

Each output folder has the console log as `run.log`.

## Run on Colab
1. Copy the three scripts to `MyDrive/Master_Thesis/Modelling/` and the two EPEX 2026 files to `MyDrive/Master_Thesis/Data/`.
2. Open `Modelling/rq3b_15_runs.ipynb` on a T4 and run all cells. It runs A -> B -> C, prints the results and
   stops the runtime. Estimated 7-10 h, about 10-15 compute units.
