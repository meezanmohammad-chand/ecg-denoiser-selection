#!/bin/bash
# Figures 1 to 3, supplementary tables S1 to S4, and the numbers of tables 2 to 4. Takes under a minute.
# Uses the released results/ by default; for your own run: RESULTS="$PWD/work" bash scripts/06_figures_tables.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
RESULTS="${RESULTS:-$REPO/results}"
mkdir -p figures tables
"$PY" "$CODE/make_figures.py" "$RESULTS/mitbih/crosswalk/crosswalk_mismatch_vs_degradation.csv" "$RESULTS/mitbih/window/A_window_correlations.csv" figures
"$PY" "$CODE/make_supplementary_tables.py" "$RESULTS/mitbih" tables
"$PY" "$CODE/paper_tables.py" "$RESULTS" | tee tables/tables_2_3_4.txt
"$PY" "$CODE/kendall_tau.py" "$RESULTS/mitbih/statistics/method_scores_mean_sd_ci_fullDS2.csv" | tee tables/kendall_tau.txt
echo "figures and tables in $WORK"
