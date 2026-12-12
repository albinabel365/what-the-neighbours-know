#!/usr/bin/env bash
# Download the 4 Maryland Chesapeake Land Cover tiles used in the real-data check (~400 MB).
# Source: LILA public bucket (https://lila.science/datasets/chesapeakelandcover).
# Imagery: USDA NAIP (public domain per LILA). Labels: Chesapeake Conservancy (credit required).
set -euo pipefail
D=real_data/chesapeake_md
mkdir -p "$D"
B=https://storage.googleapis.com/public-datasets-lila/lcmcvpr2019/cvpr_chesapeake_landcover/md_1m_2013_extended-debuffered-val_tiles
for t in m_3807526_se_18_1 m_3907526_ne_18_1 m_3907650_se_18_1 m_3907731_nw_18_1; do
  for k in naip-new lc; do
    curl -sSf -o "$D/${t}_${k}.tif" "$B/${t}_${k}.tif"
  done
done
echo "downloaded to $D"
