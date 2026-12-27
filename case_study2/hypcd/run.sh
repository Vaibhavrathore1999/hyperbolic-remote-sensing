#!/usr/bin/env bash
# run.sh <method> <geometry> <dataset> <partition> <gpu> [extra trainer args]
# <geometry> is hyperbolic, flat, or original (the published Euclidean method).
# Settings are those HypCD publishes for DINO v1 on ImageNet-100; it has none for GCD there, so its shared DINO v1 values are used.
set -euo pipefail
M=$1 G=$2 D=$3 P=$4 GPU=$5; shift 5
cd "$(dirname "$0")"
R=${RESULTS_ROOT:-$PWD/outputs}
export GEOMETRY=$([ "$G" = original ] && echo flat || echo "$G") CLASS_SPLIT_SEED=$P CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 PYTHONPATH=. EXP_ROOT=${EXP_ROOT:-$R/runs/${M}_${G}_${D}_p$P}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if compgen -G "$EXP_ROOT/*/log/*/final.json" >/dev/null; then echo "already complete: $EXP_ROOT"; exit 0; fi
mkdir -p "$EXP_ROOT"
exec 9>"$EXP_ROOT/lock"; flock -n 9 || { echo "already running: $EXP_ROOT"; exit 0; }
C="--dataset_name $D --batch_size 128 --epochs 200 --lr 0.1 --weight_decay 5e-5 --transform imagenet --prop_train_labels 0.5 --eval_funcs v2 --num_workers ${WORKERS:-4} --seed 0"
case $M-$G in
  GCD-original) A="train.train_original --method GCD $C --grad_from_block 11";;
  SimGCD-original) A="train.train_original --method SimGCD $C --grad_from_block 11 --memax_weight 1.0";;
  SelEx-original) A="train.train_original --method SelEx $C --grad_from_block 10 --unsupervised_smoothing 1.0";;
  GCD-hyperbolic|GCD-flat) A="train.train_HypGCD $C --grad_from_block 11 --sup_con_weight 0.35 --c 0.1 --cr 1.2 --hyper_max_weight 1.0 --dino v1";;
  SimGCD-hyperbolic|SimGCD-flat) A="train.train_HypSimGCD $C --grad_from_block 11 --sup_weight 0.35 --memax_weight 1.0 --c 0.1 --cr 1.0 --hyper_temp_scale 0.4 --model_name v1";;
  SelEx-hyperbolic|SelEx-flat) A="train.train_HypSelEx $C --grad_from_block 10 --sup_con_weight 0.35 --c 0.05 --cr 1.0 --hyper_max_weight 0.5 --unsupervised_smoothing 1.0 --mlp_out_dim 8192 --dino v1";;
  *) echo "unknown run $M $G"; exit 2;;
esac
exec nice -n 15 "${PYTHON:-python}" -m $A "$@" >> "$EXP_ROOT/train.log" 2>&1
