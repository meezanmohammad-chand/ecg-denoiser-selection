# WP5 protocol: external validation on INCART (written 16 Dec 2026, before any INCART method result)

Status: fixed before any denoiser or classifier was run on INCART. Only the dataset checks in section 2 were looked at before this was written. Nothing in this protocol may be changed after INCART results are seen; any later addition is labelled post hoc in the report.

## 1. Question
Do the MIT-BIH findings carry over to a different database (other patients, recording system, lead, sampling rate)? Specifically:
- (Q1) Metric-task mismatch: does the SNR- (or PRD-) selected denoiser often differ from the task-best one?
- (Q2) Mismatch vs degradation: does the SNR-selected denoiser lower downstream performance compared with no denoising, and does this depend on the classifier (random forest, clean-trained CNN, CNN trained on denoised data)?
- (Q3) Unseen noise: do deep denoisers trained without EM still lose on EM?

## 2. Data and compatibility (checked on clean data only)
- INCART 12-lead Arrhythmia Database 1.0.0 (PhysioNet; AWS open-data mirror physionet-open/incartdb/1.0.0): 75 records x 30 min, 257 Hz, 32 patients (1 to 4 records each, patient id from the header).
- Lead: II (closest to MIT-BIH MLII). No other lead is analysed.
- Resampling: 257 -> 360 Hz with scipy.signal.resample_poly(x, 360, 257). Annotation positions: round(sample x 360 / 257). Each record gives 648,000 samples = 180 non-overlapping 10-s segments; 13,500 segments in all.
- Annotations: the same MIT codes and the frozen code, unchanged: beats = config.BEAT_SYMBOLS (R-peak task), AAMI map of beats.py (N = N L R e j, S = A a J S, V = V E, F = F). Beats with codes outside that map (INCART: n 32, Q 6, B 1) count as beats for R-peak detection but are not classified, exactly as in MIT-BIH. First and last beat of a record and beats too close to a segment edge are skipped as before.
- Scored beats: N 143,675, S 1,831, V 18,701, F 202 (MIT-BIH DS2: N 41,305, S 1,713, V 2,993, F 361).
- Compatibility checks (compat_checks.txt): segment SD median 0.31 mV (MIT-BIH DS2 0.29 mV); median distance from annotation to local amplitude peak 5.6 ms (90th percentile 22 ms; MIT-BIH 2.8 ms); median RR 0.73 s (MIT-BIH 0.76 s). Annotations are NOT re-aligned.
- Noise: the same NSTDB test pool (last 30 % of bw, ma, em), the same 16 conditions (BW, MA, EM, Mixed x -6, 0, 6, 12 dB input SNR) and the same generator (data.add_noise, rng = default_rng(2027 + SNR) per condition), plus the clean condition.

## 3. Methods and classifiers (all frozen, nothing retrained on or tuned to INCART)
- Denoisers: No denoising, 4 classical filters, and the 20 frozen WP2 deep models (CNN-DAE and U-Net, seen / trained without EM, seeds 2027-2031). md5 checked against the WP2 checksums.
- Random forest: retrained on MIT-BIH DS1 with the frozen code; gate = identical predictions to frozen WP2 on clean MIT-BIH DS2 (passed: 46,372 / 46,372 beats).
- Clean-trained CNN: the 5 frozen WP3 v1 models. CNN trained on denoised DS1 ("matched"): the 40 frozen WP3 models (No denoising uses the clean-trained CNN, as in WP3). md5 checked.
- R-peak detector, signal metrics and beat windows: frozen metrics.py / beats.py, sampling rate 360 Hz after resampling.

## 4. Endpoints and statistics (frozen scripts, unchanged)
- Co-primary: beat macro-F1 and V-beat F1. Secondary: R-peak F1. Signal metrics: SNR improvement and PRD.
- Winners chosen on the full INCART set (seed-mean / run-mean scores), as in WP2/WP3.
- Selection loss (task-best minus SNR-selected): wp2_stats.py (random forest; principal = patient + denoiser-seed bootstrap) and wp3_stats.py (clean-trained CNN; matched CNN with paired runs), B = 5000, one-sided p, Holm over the 16 conditions per endpoint. Cluster = INCART patient (32 clusters).
- Mismatch vs degradation: wp4_crosswalk.py (net effect of the SNR-selected denoiser vs No denoising, two-sided, Holm over 16), with the same principal design per classifier.
- Also produced by the same scripts: per-seed results, split-half winner check, pooled loss, clean-through-denoiser, EM vs no denoising (Q3), CNN vs RF loss difference (compare_losses.py).
- Output file names keep the frozen suffix "fullDS2"; in WP5 it means the full INCART set.

## 5. What counts as replication (fixed now)
- Q1 replicates if, for macro-F1 and for V-beat F1, the SNR-selected denoiser is not the task-best in at least 8 of 16 conditions, for each classifier.
- Q2 replicates if the classifier pattern holds: no Holm-significant degradation vs No denoising for the random forest and the matched CNN, and degradation in at least one condition for the clean-trained CNN; and the pooled effects have the same sign as on MIT-BIH.
- Q3 replicates if the EM-vs-no-denoising harm for models trained without EM is Holm-significant in the same direction.
- Every outcome is reported, including non-replication. INCART is reported separately from MIT-BIH; the two are not pooled.

## 6. Known differences to report as limitations
Different lead (II vs MLII), resampling, about 4 x more N and 6 x more V beats but few F beats (202, mostly few patients), slightly less precise annotation positions, 32 clusters instead of 22. The noise is still synthetic NSTDB noise; real-noise validation (BUT-QDB) is out of scope for WP5.

## 7. Clarification added 16 Dec 2026, 03:01 UTC (still before any INCART result)
- Q3 is tested on R-peak F1 (the endpoint where WP2 found the unseen-EM harm), with wp2_stats.py's EM-vs-no-denoising rows (patient-clustered bootstrap, two-sided). Holm family = all 8 methods x 4 EM SNR levels for R-peak F1 (32 tests). Replicates if both models trained without EM are Holm-significantly below no denoising at EM -6 dB.
- The side-by-side MIT-BIH vs INCART tables use SNR improvement as the signal metric; PRD results are given in the CSV files.
