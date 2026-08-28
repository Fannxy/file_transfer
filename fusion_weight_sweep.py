#!/usr/bin/env python3
"""Evaluate fixed-weight fusion of local and ABY3 binary predictions."""

import argparse
import csv
from pathlib import Path


def read_binary_vector(path):
    values = []
    with open(path, newline="") as source:
        for line in source:
            line = line.strip()
            if line:
                values.append(int(float(line) >= 0.5))
    return values


def read_mpc_vector(path, column):
    with open(path, newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or column not in reader.fieldnames:
            raise ValueError(f"{path} does not contain column {column!r}")
        return [int(float(row[column]) >= 0.5) for row in reader]


def fuse_predictions(local, mpc, local_weight):
    return [int(round(local_weight * left + (1.0 - local_weight) * right))
            for left, right in zip(local, mpc)]


def evaluate_weight(truth, local, mpc, local_weight):
    final = fuse_predictions(local, mpc, local_weight)
    tp = sum(pred == 1 and label == 1 for pred, label in zip(final, truth))
    fp = sum(pred == 1 and label == 0 for pred, label in zip(final, truth))
    fn = sum(pred == 0 and label == 1 for pred, label in zip(final, truth))
    predicted_positive = tp + fp
    actual_positive = tp + fn
    return {
        "local_weight": local_weight,
        "mpc_weight": 1.0 - local_weight,
        "precision": tp / predicted_positive if predicted_positive else 0.0,
        "recall": tp / actual_positive if actual_positive else 0.0,
        "predicted_positive_rate": predicted_positive / len(truth) if truth else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "final": final,
    }


def parse_weights(text):
    weights = [float(item) for item in text.split(",") if item.strip()]
    if not weights or any(weight < 0 or weight > 1 for weight in weights):
        raise ValueError("weights must be comma-separated values from 0 to 1")
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="aby3/lr_train/test_label.csv")
    parser.add_argument("--local", default="result/graph_dataset/atthgcn/1/test_prob.csv")
    parser.add_argument("--mpc", default="aby3/prediction_output.csv")
    parser.add_argument("--mpc-column", default="pred_label")
    parser.add_argument("--weights", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    parser.add_argument("--target-precision", type=float, default=0.80)
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--output", help="Optional CSV path for the table")
    args = parser.parse_args()

    truth = read_binary_vector(args.labels)
    local = read_binary_vector(args.local)
    mpc = read_mpc_vector(args.mpc, args.mpc_column)
    if not truth or len(truth) != len(local) or len(truth) != len(mpc):
        raise SystemExit(
            f"Length mismatch: labels={len(truth)}, local={len(local)}, mpc={len(mpc)}. "
            "Use files produced by the same run."
        )

    rows = [evaluate_weight(truth, local, mpc, weight) for weight in parse_weights(args.weights)]
    print(f"samples={len(truth)} actual_positive_rate={sum(truth) / len(truth):.4f}")
    print("local_w  mpc_w  positive_rate  precision  recall  TP  FP  FN  target")
    for row in rows:
        target = row["precision"] >= args.target_precision and row["recall"] >= args.target_recall
        print(f"{row['local_weight']:.2f}     {row['mpc_weight']:.2f}   "
              f"{row['predicted_positive_rate']:.4f}         {row['precision']:.4f}     "
              f"{row['recall']:.4f}  {row['tp']}  {row['fp']}  {row['fn']}  "
              f"{'YES' if target else 'NO'}")

    met = [row for row in rows if row["precision"] >= args.target_precision and row["recall"] >= args.target_recall]
    print("TARGET MET" if met else "TARGET NOT MET on this fixed test set")
    if args.output:
        fieldnames = ["local_weight", "mpc_weight", "predicted_positive_rate", "precision", "recall", "tp", "fp", "fn"]
        with open(args.output, "w", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows([{key: row[key] for key in fieldnames} for row in rows])
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

