#!/usr/bin/env bash
# Parameterized entrypoint for the original 20260821-main-graph image.
# Bind-mount this over /root/FedDetect/main_graph.sh; rebuilding is unnecessary.
set -euo pipefail

SEED=0
DEVICE=0
DATA_PATH="/root/FedDetect/data/graph_dataset"
INIT_TYPE="random"
MODEL_TYPE="atthgcn"
HIDDEN_DIM=105
TRAIN_RATIO=0.70
VAL_RATIO=0.15
TEST_RATIO=0.15
LEARNING_RATE=0.001
WEIGHT_DECAY=0.000001
EPOCHS=300
PATIENCE=20
VERTICAL_SPLIT=1
FEATURE_OUTPUT_PATH="aby3/lr_train/"
PROB_OUTPUT_PATH="result/graph_dataset/"
MPC_LOGIT_THRESHOLD=0
POSITIVE_CLASS_WEIGHT_SCALE=1.0

usage() {
  cat <<'EOF'
Usage: ./main_graph.sh [graph-model options]

Graph model options (all are passed to main_graph.py):
  --seed N                         Default: 0
  --device N                       0 or 1; CPU is used if CUDA is unavailable
  --data-path PATH                 Default: /root/FedDetect/data/graph_dataset
  --init-type random|zero          Default: random
  --model-type atthgcn|hgcn        Default: atthgcn
  --hidden-dim N                   Default: 105 (ignored for vertical split 1/2)
  --train-ratio F                  Default: 0.70
  --val-ratio F                    Default: 0.15
  --test-ratio F                   Default: 0.15
  --learning-rate F                Default: 0.001
  --weight-decay F                 Default: 0.000001
  --epochs N                       Default: 300
  --patience N                     Default: 20
  --vertical-split 0|1|2           Default: 1
  --feature-output-path PATH       Default: aby3/lr_train/
  --prob-output-path PATH          Default: result/graph_dataset/
  --positive-class-weight-scale F  Default: 1.0; lower values reduce positive-class loss pressure

MPC post-processing option (no recompilation required):
  --mpc-logit-threshold F         Default: 0 (the original ~= probability 0.5)
  Reclassifies ABY3's exported pred_logit after MPC and before fusion.
  Raise it to predict fewer positives (usually higher precision, lower recall).

MPC options that remain fixed in the unmodified 20260821-main-graph image:
  --mpc-threshold F
  --mpc-batch-size N
  --mpc-iterations N
  --mpc-learning-rate F
  --ensemble-local-weight F
  These are deliberately rejected: the image hard-codes threshold=0.5,
  batch-size=128, iterations=100, and learning-rate=0.125 in ABY3 C++.
  Passing them here would be misleading because they cannot take effect
  without mounting a small ABY3 source override and recompiling in-container.
EOF
}

unsupported_mpc_option() {
  echo "Error: $1 cannot be changed by main_graph.sh alone in the original 20260821-main-graph image." >&2
  echo "ABY3 hard-codes threshold=0.5, batch-size=128, iterations=100, learning-rate=0.125." >&2
  exit 2
}

while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --seed) SEED="$2" ;;
    --device) DEVICE="$2" ;;
    --data-path) DATA_PATH="$2" ;;
    --init-type) INIT_TYPE="$2" ;;
    --model-type) MODEL_TYPE="$2" ;;
    --hidden-dim) HIDDEN_DIM="$2" ;;
    --train-ratio) TRAIN_RATIO="$2" ;;
    --val-ratio) VAL_RATIO="$2" ;;
    --test-ratio) TEST_RATIO="$2" ;;
    --learning-rate) LEARNING_RATE="$2" ;;
    --weight-decay) WEIGHT_DECAY="$2" ;;
    --epochs) EPOCHS="$2" ;;
    --patience) PATIENCE="$2" ;;
    --vertical-split) VERTICAL_SPLIT="$2" ;;
    --feature-output-path) FEATURE_OUTPUT_PATH="$2" ;;
    --prob-output-path) PROB_OUTPUT_PATH="$2" ;;
    --mpc-logit-threshold) MPC_LOGIT_THRESHOLD="$2" ;;
    --positive-class-weight-scale) POSITIVE_CLASS_WEIGHT_SCALE="$2" ;;
    --mpc-threshold|--mpc-batch-size|--mpc-iterations|--mpc-learning-rate|--ensemble-local-weight)
      unsupported_mpc_option "$1"
      ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift 2
done

export CUDA_VISIBLE_DEVICES="0"

python main_graph.py --seed "$SEED" --device "$DEVICE" --data_path "$DATA_PATH" \
  --init_type "$INIT_TYPE" --model_type "$MODEL_TYPE" --hid_dim "$HIDDEN_DIM" \
  --train_ratio "$TRAIN_RATIO" --val_ratio "$VAL_RATIO" --test_ratio "$TEST_RATIO" \
  --lr "$LEARNING_RATE" --weight_decay "$WEIGHT_DECAY" --epoch "$EPOCHS" \
  --patience "$PATIENCE" --vertical_split "$VERTICAL_SPLIT" \
  --positive_class_weight_scale "$POSITIVE_CLASS_WEIGHT_SCALE" \
  --output_feature_path "$FEATURE_OUTPUT_PATH" --output_prob_path "$PROB_OUTPUT_PATH" \
  --train True --ensemble_mpc None

export CUDA_VISIBLE_DEVICES=""

cd aby3
./Eval/test_lr.sh
python3 - "$MPC_LOGIT_THRESHOLD" <<'PY'
import csv
import os
import sys

threshold = float(sys.argv[1])
input_path = "prediction_output.csv"
temp_path = input_path + ".tmp"
with open(input_path, newline="") as input_file:
    rows = list(csv.DictReader(input_file))
    fieldnames = rows[0].keys() if rows else ["pred_label", "pred_prob", "pred_logit", "true_label"]

with open(temp_path, "w", newline="") as output_file:
    writer = csv.DictWriter(output_file, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        row["pred_label"] = str(int(float(row["pred_logit"]) > threshold))
        writer.writerow(row)
os.replace(temp_path, input_path)
print(f"Applied MPC logit threshold: {threshold}")
PY
cd ..

python main_graph.py --seed "$SEED" --device "$DEVICE" --data_path "$DATA_PATH" \
  --init_type "$INIT_TYPE" --model_type "$MODEL_TYPE" --hid_dim "$HIDDEN_DIM" \
  --train_ratio "$TRAIN_RATIO" --val_ratio "$VAL_RATIO" --test_ratio "$TEST_RATIO" \
  --vertical_split "$VERTICAL_SPLIT" --output_prob_path "$PROB_OUTPUT_PATH" \
  --ensemble_mpc aby3/prediction_output.csv --train False --evaluate True

