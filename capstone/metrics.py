from __future__ import annotations

from .common import GT_LABELS


def ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def evaluate(y_true: list[str], y_pred: list[str], labels: tuple[str, ...] = GT_LABELS) -> dict:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("Metrics require equally sized non-empty arrays")
    if any(value is None for value in y_pred):
        raise ValueError("Missing predictions must be handled by explicit subset selection")
    if set(y_true) - set(labels):
        raise ValueError("GT includes a label outside the specified evaluation classes")
    pred_labels = list(labels) + sorted(set(y_pred) - set(labels))
    confusion = {label: {pred: sum(a == label and b == pred for a, b in zip(y_true, y_pred)) for pred in pred_labels} for label in labels}
    classes = {}
    for label in labels:
        tp = confusion[label].get(label, 0)
        fp = sum(a != label and b == label for a, b in zip(y_true, y_pred))
        fn = sum(a == label and b != label for a, b in zip(y_true, y_pred))
        classes[label] = {"support": y_true.count(label), "tp": tp, "fp": fp, "fn": fn,
                          "precision": ratio(tp, tp + fp) or 0.0, "recall": ratio(tp, tp + fn) or 0.0,
                          "f1": ratio(2 * tp, 2 * tp + fp + fn) or 0.0}
    dangerous = sum(a != "폐기" and b == "폐기" for a, b in zip(y_true, y_pred))
    non_disposal = sum(value != "폐기" for value in y_true)
    return {
        "n": len(y_true), "labels": list(labels), "accuracy": sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true),
        "macro_f1": sum(item["f1"] for item in classes.values()) / len(labels),
        "per_class": classes, "confusion_matrix": confusion,
        "out_of_gt_class_predictions": sum(value not in labels for value in y_pred),
        "dangerous_disposal_count": dangerous, "true_non_disposal_count": non_disposal,
        "dangerous_disposal_rate": ratio(dangerous, non_disposal),
        "non_disposal_recall": ratio(non_disposal - dangerous, non_disposal),
        "disposal_precision": classes["폐기"]["precision"],
    }


def baselines(records: list[dict]) -> dict:
    result = {}
    common = [r for r in records if all(r["human_reviews"][stage]["decision"] is not None for stage in ("department", "specialist"))]
    for name, subset, stage in (
        ("department_common", common, "department"), ("specialist_common", common, "specialist"),
        ("specialist_all_available", [r for r in records if r["human_reviews"]["specialist"]["decision"] is not None], "specialist"),
        ("department_all_available", [r for r in records if r["human_reviews"]["department"]["decision"] is not None], "department"),
    ):
        y = [r["decision_gt"] for r in subset]
        pred = [r["human_reviews"][stage]["decision"] for r in subset]
        result[name] = evaluate(y, pred)
        result[name]["record_ids"] = [r["record_id"] for r in subset]
        coarse = lambda value: "재책정" if value.startswith("보존기간재책정") else value
        result[name]["three_class"] = evaluate([coarse(v) for v in y], [coarse(v) for v in pred], ("폐기", "재책정", "보류"))
    result["always_dispose_all"] = evaluate([r["decision_gt"] for r in records], ["폐기"] * len(records))
    return {
        "evaluation_reference": "심의회 의견 L열; unchanged ground truth",
        "macro_f1_definition": "Arithmetic mean over the four predefined GT classes. Predictions outside these classes remain errors; they are not remapped.",
        "dangerous_disposal_definition": "GT != 폐기 and prediction == 폐기, divided by all GT != 폐기 in the evaluated subset.",
        "scope": "Descriptive baselines on source data, NOT held-out model performance.",
        "results": result,
    }
