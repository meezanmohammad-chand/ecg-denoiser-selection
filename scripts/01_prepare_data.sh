#!/bin/bash
# Download MIT-BIH, NSTDB and INCART (version 1.0.0 of each) and cut the 10-s segments.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
S3=https://physionet-open.s3.amazonaws.com            # PhysioNet's open-data mirror
PN=https://physionet.org/files
mkdir -p "$RAW/mitdb" "$RAW/nstdb" "$RAW/incartdb"
get() { [ -s "$2" ] || { curl -sfL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
export -f get
MIT=$("$PY" -c "import sys; sys.path.insert(0, '$CODE'); import config as C; print(*C.DS1_TRAIN, *C.DS2_TEST)")
for r in $MIT; do for e in hea dat atr; do echo "$S3/mitdb/1.0.0/$r.$e $RAW/mitdb/$r.$e"; done; done | xargs -P 8 -L 1 bash -c 'get "$0" "$1"'
for r in bw ma em; do for e in hea dat; do get "$PN/nstdb/1.0.0/$r.$e" "$RAW/nstdb/$r.$e"; done; done
get "$S3/incartdb/1.0.0/RECORDS" "$RAW/incartdb/RECORDS"
for r in $(tr -d '\r' < "$RAW/incartdb/RECORDS"); do for e in hea dat atr; do echo "$S3/incartdb/1.0.0/$r.$e $RAW/incartdb/$r.$e"; done; done | xargs -P 8 -L 1 bash -c 'get "$0" "$1"'
"$PY" "$CODE/build_data.py" "$CODE" "$RAW/mitdb" "$RAW/nstdb" data
"$PY" "$CODE/build_incart.py" "$CODE" "$RAW/incartdb" data data_incart
"$PY" "$CODE/wp5_compat.py" "$CODE" data_incart data incart_compat_checks.txt      # checks on clean signals only
echo "data ready in $WORK/data and $WORK/data_incart"
