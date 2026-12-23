"""Shared settings for the ECG denoising experiments."""

FS = 360                 # MIT-BIH and NSTDB sampling rate (Hz)
SEG_SECONDS = 10         # segment length used everywhere
SEG_LEN = FS * SEG_SECONDS
LEAD = 0                 # channel 0 of the noise records; MIT-BIH is read by lead name (MLII), see data.py

# Standard inter-patient split (de Chazal et al., 2004). Paced records 102, 104, 107, 217 excluded.
DS1_TRAIN = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
             124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2_TEST = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
            212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

NOISE_RECORDS = {"bw": "bw", "ma": "ma", "em": "em"}   # NSTDB noise-only records
NOISE_TRAIN_FRACTION = 0.7   # first 70 % of each noise record for training, last 30 % for testing

TEST_SNRS_DB = [-6, 0, 6, 12]       # input SNR levels for evaluation
TEST_NOISE_TYPES = ["bw", "ma", "em", "bw+ma+em"]

# Unseen-noise protocol for the deep models (step 3): train without EM, test on EM.
SEEN_TRAIN_NOISE = ["bw", "ma"]
UNSEEN_TEST_NOISE = ["em"]

# Beat symbols counted as true heartbeats (MIT-BIH annotation codes)
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
RPEAK_TOLERANCE_S = 0.15     # 150 ms matching window (ANSI/AAMI EC57)

SEED = 2027
