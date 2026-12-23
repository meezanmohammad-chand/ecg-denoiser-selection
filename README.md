# Selecting ECG denoisers by signal-to-noise ratio: code, trained models and summary results

This repository accompanies the paper *Selecting electrocardiogram denoisers by signal-to-noise ratio: consequences for R-peak detection and beat classification* (M. M. Chand and M. T. Khan, manuscript). The paper asks whether the denoiser that scores best on SNR improvement or PRD is also the best one for R-peak detection and AAMI beat classification.

Eight denoisers (four conventional filters; a CNN autoencoder and a 1D U-Net, each trained with and without electrode-motion noise) are compared in 16 noise conditions. Development and the main evaluation use the MIT-BIH Arrhythmia Database (inter-patient split); the St Petersburg INCART database is an external test set.

## What is in here

| Folder | Content |
|---|---|
| `code/` | All Python code: data preparation, denoisers, classifiers, evaluation, statistics, figures and tables |
| `scripts/` | Six numbered shell scripts that run the code in order |
| `models/` | Released weights: 20 denoisers (2 architectures x 2 noise regimes x 5 seeds) and the 1D CNN classifiers |
| `results/` | Summary statistics behind the paper, for `mitbih/` and `incart/` |
| `docs/` | [Where each paper result comes from](docs/PAPER_MAP.md), [notes on the code and file names](docs/CODE_NOTES.md), [the INCART protocol](docs/INCART_protocol.md) |

No ECG or noise recordings are included. The scripts download them from PhysioNet. The per-segment outputs and per-beat predictions (about 450 MB) are also not included; scripts 03 and 04 recreate them.

## Quick start: figures and tables from the stored results

Python 3.13 and a Unix-like shell (Linux, macOS, or WSL on Windows) with `curl` and `md5sum`.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
bash scripts/06_figures_tables.sh          # under a minute, no download; output in work/
```

This draws figures 1 to 3, writes supplementary tables S1 to S4 and prints the numbers of tables 2, 3 and 4.

## Full reproduction

| Step | Command | Time on 4 CPU cores |
|---|---|---|
| 1. Download and prepare the data | `bash scripts/01_prepare_data.sh` | a few minutes |
| 2. Retrain all models (optional) | `bash scripts/02_train.sh` | about 4.5 h for the denoisers, plus the classifiers |
| 3. Evaluate on MIT-BIH | `bash scripts/03_evaluate_mitbih.sh` | several hours |
| 4. Evaluate on INCART | `bash scripts/04_evaluate_incart.sh` | about 5 h |
| 5. Statistics | `bash scripts/05_statistics.sh mitbih` then `bash scripts/05_statistics.sh incart` | about 15 to 30 min each |
| 6. Figures and tables | `RESULTS="$PWD/work" bash scripts/06_figures_tables.sh` | under a minute |

Steps 3 and 4 use the released weights unless you set `MODELS="$PWD/work/models"` after step 2. `JOBS` sets the number of parallel jobs (default 4). Everything is written to `work/`; `models/` and `results/` are never changed. No GPU is needed.

`md5sum -c CHECKSUMS.md5` checks that the files are complete and unchanged.

## Data and attribution

| Database | Version | DOI |
|---|---|---|
| MIT-BIH Arrhythmia Database (Moody and Mark 2001) | 1.0.0 | [10.13026/C2F305](https://doi.org/10.13026/C2F305) |
| MIT-BIH Noise Stress Test Database (Moody *et al* 1984) | 1.0.0 | [10.13026/C2HS3T](https://doi.org/10.13026/C2HS3T) |
| St Petersburg INCART 12-lead Arrhythmia Database | 1.0.0 | [10.13026/C2V88N](https://doi.org/10.13026/C2V88N) |

All three are distributed by PhysioNet (Goldberger *et al* 2000) under the Open Data Commons Attribution License v1.0. The weights and results in this repository were derived from them; please cite the databases as well if you use either.

## Use of AI

The Python code was written and run with the generative AI tool Claude Opus 5.6 (Anthropic), as disclosed in the paper.

## Licence and citation

The code, weights and results are released under the [MIT License](LICENSE). To cite this repository, use [CITATION.cff](CITATION.cff) (the "Cite this repository" button on GitHub). This is research code and is not intended for clinical use.
