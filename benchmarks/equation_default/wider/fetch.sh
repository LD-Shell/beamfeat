#!/bin/sh
# Fetch PMLB's regression datasets (pmlb_meta/all_summary_stats.tsv, task "regression") into
# pmlb_cache/, once each, from the PMLB repository.
cd "$(dirname "$0")"
mkdir -p pmlb_cache
awk -F'\t' 'NR > 1 && $10 == "regression" {print $1}' pmlb_meta/all_summary_stats.tsv |
  xargs -P 6 -I{} sh -c 'test -s pmlb_cache/{}.tsv.gz ||
    curl -sfL --max-time 600 -o pmlb_cache/{}.tsv.gz https://github.com/EpistasisLab/pmlb/raw/master/datasets/{}/{}.tsv.gz ||
    echo "FAILED {}"'
