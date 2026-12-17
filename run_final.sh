#!/usr/bin/env bash
set -u
cd /root/cmapss_run
PY=/root/autodl-tmp/venv/bin/python
S=chronos2_rul_routeA_v8.2_fastfix.py
M=/root/autodl-tmp/hf/chronos-2
D=/root/cmapss_run/data/cmapss
C=/root/autodl-tmp/cache
O=/root/autodl-tmp/out_final
export HF_HOME=/root/autodl-tmp/hf
export HF_HUB_OFFLINE=1
mkdir -p "$O"
R(){
  tag=$1; shift
  echo ""; echo "===== $tag $(date +%T) ====="
  $PY $S --mode chronos_bilstm --ablation full --cond_norm --window 30 --rmax 125 \
    --embed_pool none --cache_dtype f16 --amp off --embed_batch_size 16 --split_seed 42 \
    --chronos_model "$M" --data_dir "$D" --cache_dir "$C" --output_dir "$O/$tag" "$@" \
    && echo "OK   $tag" || echo "FAIL $tag"
}
R A_FD002_full_f100 --subsets FD002 --seeds 42 43 44 --data_fractions 1.0
R B_FD003_full_f100 --subsets FD003 --seeds 42 43 44 --data_fractions 1.0
R C_FD004_full_f100 --subsets FD004 --seeds 42 43 44 --data_fractions 1.0
for a in no_temporal_adapter no_graph no_fusion_gate no_stage_weighting; do
  R AB_${a}_f30 --ablation $a --subsets FD001 --seeds 42 43 44 --data_fractions 0.3
done
R AB_full_f30 --subsets FD001 --seeds 42 43 44 --data_fractions 0.3
R X_FD001_full_s4344 --subsets FD001 --seeds 43 44 --data_fractions 1.0
R X_FD001_full_f01 --subsets FD001 --seeds 42 43 44 --data_fractions 0.1
R X_FD001_lstm_f100 --mode lstm_backbone --subsets FD001 --seeds 42 --data_fractions 1.0
R X_FD001_lstm_f01 --mode lstm_backbone --subsets FD001 --seeds 42 --data_fractions 0.1
R X_FD001_lstm_f03 --mode lstm_backbone --subsets FD001 --seeds 42 --data_fractions 0.3
echo ""; echo "ALL DONE $(date +%T)"
