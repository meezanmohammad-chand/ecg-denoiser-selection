# Where each result in the paper comes from

Paths are relative to `results/`. "Script" is the file in `code/` that writes the result file.

| Paper | Result file | Script |
|---|---|---|
| Figure 1 | none (diagram) | `make_figures.py` |
| Figure 2 | `mitbih/crosswalk/crosswalk_mismatch_vs_degradation.csv` | `wp4_crosswalk.py`, drawn by `make_figures.py` |
| Figure 3 | `mitbih/window/A_window_correlations.csv` | `wp4_window.py`, drawn by `make_figures.py` |
| Table 1 | none (description of the methods) | |
| Tables 2 and 3: mismatch, degradation, net effect | `<dataset>/crosswalk/` | `wp4_crosswalk.py`, printed by `paper_tables.py` |
| Tables 2 and 3: pooled selection loss, RF and R-peak | `<dataset>/statistics/pooled_loss_seedmean_fullDS2.csv` (columns `twolevel`) | `wp2_stats.py` |
| Tables 2 and 3: pooled selection loss, 1D CNN | `<dataset>/cnn/statistics/` and `<dataset>/cnn/matched/statistics/`, `pooled_loss_cnn_fullDS2.csv` (columns `principal`) | `wp3_stats.py` |
| Table 4 | `<dataset>/statistics/em_vs_no_denoising_seedmean_fullDS2.csv` | `wp2_stats.py`; Holm correction in `paper_tables.py` and `wp5_compare.py` |
| Kendall's tau, RF and R-peak | `mitbih/statistics/method_scores_mean_sd_ci_fullDS2.csv` | `kendall_tau.py` |
| Selection loss by condition, split-half analysis | `winner_loss_seedmean_fullDS2.csv`, `winner_loss_cnn_fullDS2.csv` | `wp2_stats.py`, `wp3_stats.py` |
| Per-seed analysis | `<dataset>/statistics/seed<S>/`, `seed_stability_*.csv` | `wp1_stats.py`, `wp2_stats.py` |
| Clean-through-denoiser evaluation | `clean_through_denoiser_*.csv` | `wp2_stats.py`, `wp3_stats.py` |
| Comparisons between classifier set-ups | `cnn_vs_rf_`, `matched_vs_rf_`, `matched_vs_clean_cnn_loss_difference.csv` | `compare_losses.py` |
| INCART replication criteria | `incart/comparison/replication_verdicts.txt` | `wp5_compare.py` |
| Tables S1 to S3 | `mitbih/crosswalk/` and the winner-loss files | `make_supplementary_tables.py` |
| Table S4, section S11 | `mitbih/window/` | `wp4_window.py`, `make_supplementary_tables.py` |
| Section S9 | `mitbih/cnn/statistics/rf_vs_cnn_per_condition_fullDS2.csv` and the same file in `cnn/matched/` | `wp3_stats.py` |
| Section S10 | `mitbih/crosswalk/crosswalk_pooled.csv` ("gap to clean input") | `wp4_crosswalk.py` |
| Section S12, PRD | rows with `signal_metric` = `PRD_%` in the files above | |
| Section S12, first 1D CNN schedule | `mitbih/cnn/statistics_first_schedule/` | `wp3_stats.py` |
