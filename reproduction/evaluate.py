"""Compute accuracy, macro precision, macro recall, macro-F1, and multiclass MCC."""

import argparse
import csv
import json
import math
from pathlib import Path


LABELS = ("minor", "moderate", "severe")


def label_index(label: str) -> int:
    if not isinstance(label, str) or label.strip().lower() not in LABELS:
        raise ValueError(f"unknown damage label: {label!r}")
    return LABELS.index(label.strip().lower())


def read_predictions(path: Path) -> dict:
    predictions = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            result = json.loads(line)
            pair_id = str(result["pair_id"]).strip()
            if not pair_id or pair_id in predictions:
                raise ValueError(f"empty or duplicate prediction pair_id: {pair_id!r}")
            if result.get("status", "ok") != "ok":
                raise ValueError(f"prediction failed for pair {pair_id}")
            predictions[pair_id] = label_index(result["predicted_damage_level"])
    return predictions


def divide(num: float, den: float) -> float:
    return num / den if den else 0.0


def metrics(matrix: list[list[int]]) -> dict:
    rows = [sum(row) for row in matrix]
    columns = [sum(column) for column in zip(*matrix)]
    diagonal = [matrix[i][i] for i in range(len(LABELS))]
    n = sum(rows)
    correct = sum(diagonal)
    per_class = {}
    for label, tp, row, column in zip(LABELS, diagonal, rows, columns):
        per_class[label] = {
            "support": row,
            "precision": divide(tp, column),
            "recall": divide(tp, row),
            "f1": divide(2 * tp, row + column),
        }
    numerator = n * correct - sum(row * column for row, column in zip(rows, columns))
    denominator = math.sqrt((n * n - sum(row * row for row in rows)) *
                            (n * n - sum(column * column for column in columns)))
    return {
        "n": n, "accuracy": divide(correct, n),
        "macro_precision": sum(x["precision"] for x in per_class.values()) / len(LABELS),
        "macro_recall": sum(x["recall"] for x in per_class.values()) / len(LABELS),
        "macro_f1": sum(x["f1"] for x in per_class.values()) / len(LABELS),
        "mcc": divide(numerator, denominator),
        "per_class": per_class, "confusion_matrix": matrix,
    }


def evaluate(reference_path: Path, prediction_path: Path) -> dict:
    predicted = read_predictions(prediction_path)
    matrices = {}
    seen = set()
    with reference_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"pair_id", "hazard", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("reference CSV requires pair_id, hazard, and label columns")
        for row in reader:
            pair_id = str(row["pair_id"]).strip()
            hazard = str(row["hazard"]).strip().lower()
            if not pair_id or pair_id in seen or not hazard:
                raise ValueError(f"invalid or duplicate reference pair_id and hazard: {pair_id!r}, {hazard!r}")
            if pair_id not in predicted:
                raise ValueError(f"reference pair has no prediction: {pair_id}")
            seen.add(pair_id)
            matrix = matrices.setdefault(hazard, [[0] * len(LABELS) for _ in LABELS])
            matrix[label_index(row["label"])][predicted[pair_id]] += 1
    if not seen:
        raise ValueError("no reference labels")
    extras = set(predicted) - seen
    if extras:
        raise ValueError(f"{len(extras)} predictions have no reference label")
    pooled = [[sum(matrix[i][j] for matrix in matrices.values())
               for j in range(len(LABELS))] for i in range(len(LABELS))]
    return {
        "class_order": LABELS,
        "per_hazard": {hazard: metrics(matrix) for hazard, matrix in sorted(matrices.items())},
        "pooled": metrics(pooled),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.references, args.predictions), indent=2))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
