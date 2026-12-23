# Notes on the code and file names

## This is the code that produced the paper

The Python files are the ones used for the analyses. For this release:

- Comments and docstrings were corrected in `build_data.py`, `cnn_beats.py`, `config.py`, `data.py`, `deep.py` and `wp2_stats.py`. The executable code of these files is unchanged.
- `make_supplementary_tables.py` reads from the folder layout used here. `kendall_tau.py` was tidied and gives the same values.
- `fit_rf.py` and `paper_tables.py` were added. `fit_rf.py` replaces an interactive step that refitted and saved the random forest. `paper_tables.py` prints tables 2 to 4.
- The shell scripts in `scripts/` were rewritten so that they do not depend on the original folders.

Not included: the first, superseded evaluation (one denoiser seed, 1,200 segments, segment-level bootstrap; see "Analysis history and protocol deviations" in the paper), and scripts that only formatted working tables. `metrics.bootstrap_diff` and the command-line part of `run_all.py` belong to that first evaluation. They are kept because other functions in the two files are used, but no result in the paper comes from them.

## Names in the code and in the paper

| In code and result files | In the paper |
|---|---|
| `wp1_` ... `wp5_` in file names | Stages of the analysis: 1 patient-clustered statistics for one seed, 2 five denoiser seeds, 3 1D CNN, 4 mismatch against degradation and segment level, 5 INCART |
| `[seen]`, `[unseen_em]` | seen-noise training, training without EM |
| `Beat_macroF1`, `Beat_F1_V`, `Rpeak_F1` | macro-F1, V-beat F1, R-peak F1 |
| `SNR_imp_dB`, `PRD_%` | SNR improvement, PRD |
| `winner`, `best_by_signal`, `best_by_task` | SNR- (or PRD-) selected denoiser, task-best denoiser |
| `loss` | selection loss |
| `twolevel` (random forest), `principal` (1D CNN) | patient + seed bootstrap, the principal test |
| `cluster` (random forest), `patient` (1D CNN) | patient-only bootstrap, the secondary test |
| `cnn`, `v1` | clean-trained 1D CNN, revised schedule (primary) |
| `v0` | first 1D CNN training schedule (sensitivity analysis) |
| `matched` | 1D CNN trained on denoised DS1 |
| `crosswalk` | winner mismatch against downstream degradation |
| `window` | 10-s segment |
| `fullDS2` | the complete test set of that dataset: all of DS2 for MIT-BIH, all of INCART for `incart/` |

In the clean-input condition, the column `SNR_imp_dB` holds the output-versus-clean SNR, because SNR improvement is not defined there.

Conventional filters have no denoiser seeds, so `twolevel` and `cluster` agree for comparisons between two filters with the random forest.

## Reproducibility

Random generators are fixed (Methods, "Random generators"). Results were computed with the versions in `requirements.txt` on CPU. Other library versions can change the random forest slightly; `fit_rf.py` therefore checks its predictions before the forest is used on INCART. Weights retrained on other hardware may not be bit-identical to the released ones.

The model files (`.pt`) are PyTorch pickles. `cnn_beats.py` loads its classifiers with `weights_only=False`, so load only files you trust, such as those that pass `CHECKSUMS.md5`.
