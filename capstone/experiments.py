"""Bounded, resumable local experiment runner; test references opened only after freeze."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold

from .common import GT_LABELS, sha256, write_csv, write_json, write_jsonl
from .evidence_revision import verify_snapshot
from .metrics import evaluate
from .modeling import (LexicalRetriever, PolicyEngine, adapted_vectors, direct_classifier,
    fit_adapter, metadata_text, output_record, policy_text, validate_input)


ABSTAIN = "__REVIEW_REQUIRED__"


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def metric(y, pred):
    labels = [x if x is not None else ABSTAIN for x in pred]
    result = evaluate(list(y), labels)
    selected = [i for i, p in enumerate(pred) if p is not None]
    result.update(abstention_count=len(y) - len(selected), coverage=len(selected) / len(y),
                  selective_accuracy=float(np.mean([y[i] == pred[i] for i in selected])) if selected else None)
    return result


def weak_retrieval(scores, targets, policy_ids):
    by_id = {p: i for i, p in enumerate(policy_ids)}
    rr, at1, at5 = [], [], []
    for s, t in zip(scores, targets):
        if not t["policy_target_present"]:
            continue
        order = np.argsort(-s, kind="stable").tolist()
        rank = min(order.index(by_id[p]) + 1 for p in t["policy_target_ids"])
        rr.append(1 / rank)
        at1.append(rank <= 1)
        at5.append(rank <= 5)
    return {"n": len(rr), "mrr": float(np.mean(rr)) if rr else None,
            "recall_at_1": float(np.mean(at1)) if rr else None,
            "recall_at_5": float(np.mean(at5)) if rr else None,
            "interpretation": "Agreement with train-developed weak labels, NOT independently verified policy accuracy"}


class BinaryCalibrator:
    def fit(self, x, y):
        x = np.asarray(x).reshape(-1, 1)
        y = np.asarray(y, dtype=int)
        self.constant = float(y.mean())
        self.model = None
        if len(set(y)) == 2:
            self.model = LogisticRegression(C=1.0, max_iter=500).fit(x, y)
        return self

    def predict(self, x):
        x = np.asarray(x).reshape(-1, 1)
        return self.model.predict_proba(x)[:, 1] if self.model is not None else np.full(len(x), self.constant)


def logits(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_diagnostics(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    bins = []
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        keep = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if keep.any():
            bins.append({"lo": float(lo), "hi": float(hi), "n": int(keep.sum()),
                         "mean_probability": float(p[keep].mean()), "observed_rate": float(y[keep].mean())})
    return {"n": len(y), "positives": int(y.sum()), "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, np.column_stack([1-p, p]), labels=[0, 1])), "bins": bins}


def crossfit_calibration(raw, target, labels, groups, seed):
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    oof = np.zeros(len(raw))
    folds = []
    for train, val in splitter.split(raw, labels, groups):
        assert not set(groups[train]) & set(groups[val])
        model = BinaryCalibrator().fit(raw[train], target[train])
        oof[val] = model.predict(raw[val])
        folds.append({"fit_n": len(train), "heldout_n": len(val),
                      "fit_positives": int(target[train].sum()), "heldout_positives": int(target[val].sum()),
                      "constant_fallback": model.model is None})
    final = BinaryCalibrator().fit(raw, target)
    return final, oof, folds


def apply_risk(predictions, risk, threshold):
    return [None if p["decision_label"] == "폐기" and r > threshold else p["decision_label"]
            for p, r in zip(predictions, risk)]


def cluster_intervals(y, pred, groups, seed, repeats=500):
    rng = np.random.default_rng(seed)
    unique = sorted(set(groups))
    group_ids = {g: np.flatnonzero(np.array(groups) == g) for g in unique}
    values = {k: [] for k in ("accuracy", "macro_f1", "dangerous_disposal_rate", "coverage")}
    for _ in range(repeats):
        ids = np.concatenate([group_ids[g] for g in rng.choice(unique, len(unique), replace=True)])
        m = metric([y[i] for i in ids], [pred[i] for i in ids])
        for key in values:
            if m[key] is not None:
                values[key].append(m[key])
    return {"method": "family-cluster percentile bootstrap; rare classes may be absent in replicates",
            "repeats": repeats, "n_families": len(unique),
            "intervals_95": {k: np.quantile(v, [0.025, 0.975]).tolist() if v else None for k, v in values.items()}}


def paired_intervals(y, predictions, groups, seed, repeats=500):
    rng = np.random.default_rng(seed)
    unique = sorted(set(groups))
    group_ids = {g: np.flatnonzero(np.array(groups) == g) for g in unique}
    keys = ("accuracy", "macro_f1", "dangerous_disposal_rate")
    deltas = {f"{model}_minus_{human}": {k: [] for k in keys}
        for model in ("policy_with_risk_gate", "direct_classifier_diagnostic") for human in ("department", "specialist")}
    for _ in range(repeats):
        ids = np.concatenate([group_ids[g] for g in rng.choice(unique,len(unique),replace=True)])
        yy = [y[i] for i in ids]
        metrics = {k: metric(yy,[v[i] for i in ids]) for k,v in predictions.items()}
        for model in ("policy_with_risk_gate", "direct_classifier_diagnostic"):
            for human in ("department", "specialist"):
                for k in keys:
                    if metrics[model][k] is not None and metrics[human][k] is not None:
                        deltas[f"{model}_minus_{human}"][k].append(metrics[model][k]-metrics[human][k])
    return {name: {k: np.quantile(v,[0.025,0.975]).tolist() if v else None for k,v in values.items()} for name,values in deltas.items()}


class Experiment:
    def __init__(self, root, out, config):
        self.root, self.out, self.config = Path(root), Path(out), config
        self.out.mkdir(parents=True, exist_ok=True)
        for p in ("logs", "train_cv", "validation", "test", "model", "predictions", "metrics"):
            (self.out / p).mkdir(exist_ok=True)
        self.state_path = self.out / "status.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"stages": {}}
        self.split = self.root / "artifacts/split_v2"
        self.evidence = self.root / "artifacts/evidence_v5"
        self.policies = read_rows(self.evidence / "policy_catalog.jsonl")
        self.pids = [p["policy_id"] for p in self.policies]
        self.rules = json.loads((self.root / "config/semantic_rules_v5.json").read_text())
        self.engine = PolicyEngine(self.policies, self.rules, config["evaluation_year"])
        self.assignments = {r["record_id"]: r for r in read_rows(self.split / "assignments.jsonl")}
        self.train = self.inputs("train")
        by_id = {r["record_id"]: r for r in read_rows(self.evidence / "train_targets.jsonl")}
        if set(by_id) != {r["record_id"] for r in self.train}:
            raise ValueError("Training target IDs do not match training inputs")
        self.targets = [by_id[r["record_id"]] for r in self.train]
        self.y = np.array([t["decision_gt"] for t in self.targets])
        self.groups = self.groups_for(self.train)

    def inputs(self, split):
        rows = read_rows(self.split / f"{split}_inputs.jsonl")
        for row in rows:
            validate_input(row)
        if len({r["record_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate input IDs")
        return rows

    def groups_for(self, rows):
        return np.array([self.assignments[r["record_id"]]["family_group_id"] for r in rows])

    def stage(self, name, fn):
        if self.state["stages"].get(name, {}).get("status") == "completed":
            print(f"RESUME skip completed {name}", flush=True)
            return
        self.check_resources()
        self.state["stages"][name] = {"status": "running", "started": datetime.now(timezone.utc).isoformat()}
        self.save_state()
        print(f"START {name}", flush=True)
        try:
            fn()
        except Exception:
            self.state["stages"][name].update(status="failed", error=traceback.format_exc())
            self.save_state()
            raise
        self.state["stages"][name].update(status="completed", finished=datetime.now(timezone.utc).isoformat())
        self.save_state()
        print(f"COMPLETE {name}", flush=True)

    def check_resources(self):
        seen, total = set(), 0
        for directory in (self.root / ".venv-model", self.root / "artifacts/model_cache", self.out):
            for path in directory.rglob("*"):
                if path.is_file():
                    resolved = path.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        total += path.stat().st_size
        if total > self.config["max_artifact_gb"] * 1024**3:
            raise RuntimeError("Task disk budget exceeded; unrelated files were not deleted")
        if shutil.disk_usage(self.root).free < 10 * 1024**3:
            raise RuntimeError("Less than 10 GiB disk space remains")

    def save_state(self):
        self.state["updated"] = datetime.now(timezone.utc).isoformat()
        temp = self.state_path.with_suffix(".tmp")
        write_json(temp, self.state)
        temp.replace(self.state_path)

    def prepare(self):
        verify_snapshot(self.split)
        verify_snapshot(self.evidence)
        for n, expected in json.loads((self.evidence / "manifest.json").read_text())["inputs"].items():
            if sha256(self.root / "data" / n) != expected:
                raise ValueError(f"Source changed: {n}")
        groups, exact, ids = {}, {}, {}
        for split in ("train", "validation", "test"):
            rows = self.inputs(split)
            ids[split] = {r["record_id"] for r in rows}
            groups[split] = set(self.groups_for(rows))
            exact[split] = {self.assignments[r["record_id"]]["exact_group_id"] for r in rows}
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            if ids[a] & ids[b] or groups[a] & groups[b] or exact[a] & exact[b]:
                raise ValueError("Split overlap")
        for t in self.targets:
            if t["split"] != "train" or set(t["policy_target_ids"]) - set(self.pids):
                raise ValueError("Invalid weak training target")
        manifest = {"config": self.config, "split_manifest": sha256(self.split / "manifest.json"),
            "evidence_manifest": sha256(self.evidence / "manifest.json"),
            "rules_sha256": sha256(self.root / "config/semantic_rules_v5.json"),
            "input_files": {str(p.relative_to(self.root)): sha256(p) for p in
                [self.split / f"{s}_inputs.jsonl" for s in ("train", "validation", "test")] + [self.evidence / "train_targets.jsonl"]},
            "train_class_counts": dict(Counter(self.y)), "train_policy_target_count": sum(t["policy_target_present"] for t in self.targets),
            "split_counts": {k: len(v) for k,v in ids.items()}, "policy_count": len(self.policies),
            "test_exposure_history": "Existing GT-conditioned annotation aggregate diagnostics and previously displayed source sample exist; test labels are not used for this model selection.",
            "gpu_physical_index": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "code_sha256": {str(p.relative_to(self.root)): sha256(p) for p in (self.root / "capstone").glob("*.py")}}
        write_json(self.out / "manifest.json", manifest)
        lock = subprocess.check_output([os.sys.executable, "-m", "pip", "freeze"], text=True)
        (self.out / "requirements.lock.txt").write_text(lock)

    def load_encoder(self):
        from sentence_transformers import SentenceTransformer
        info = json.loads((self.out / "encoder.json").read_text())
        encoder = SentenceTransformer(info["path"], device="cuda:0", trust_remote_code=False, local_files_only=True)
        encoder.max_seq_length = self.config["encoder_max_length"]
        return encoder

    def embeddings(self):
        contract_path = self.out / "model/embedding_contract.json"
        expected_order = {s: [r["record_id"] for r in self.inputs(s)] for s in ("train", "validation", "test")}
        if contract_path.exists():
            contract = json.loads(contract_path.read_text())
            arrays = [self.out / f"model/{s}_vectors.npy" for s in ("policy", "train", "validation", "test")]
            if contract["row_order"] == expected_order and contract["config"] == self.config and all(p.exists() for p in arrays):
                for path,n in zip(arrays,[len(self.policies),len(self.train),648,643]):
                    a = np.load(path)
                    if a.shape != (n,1024) or not np.isfinite(a).all():
                        raise ValueError("Invalid cached embedding shape/value")
                print("Reusing frozen encoder embeddings created in this run",flush=True)
                return
        encoder = self.load_encoder()
        def encode(texts):
            return encoder.encode(texts, batch_size=self.config["encode_batch_size"],
                                  normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
        np.save(self.out / "model/policy_vectors.npy", encode([policy_text(p) for p in self.policies]))
        for split in ("train", "validation", "test"):
            rows = self.inputs(split)
            np.save(self.out / f"model/{split}_vectors.npy", encode([metadata_text(r) for r in rows]))
        write_json(self.out / "model/embedding_contract.json", {"encoder_frozen": True,
            "encoder": json.loads((self.out / "encoder.json").read_text()), "config": self.config,
            "row_order": {s: [r["record_id"] for r in self.inputs(s)] for s in ("train", "validation", "test")}})

    def cross_validate(self):
        lexical = LexicalRetriever(self.policies)
        ls = lexical.score(self.train)
        has_dense = (self.out / "model/train_vectors.npy").exists()
        names = self.config["policy_models"] if has_dense else ["lexical"]
        if has_dense:
            x = np.load(self.out / "model/train_vectors.npy")
            p = np.load(self.out / "model/policy_vectors.npy")
            ds = x @ p.T
        scores = {name: np.zeros_like(ls) for name in names}
        direct = np.zeros((len(self.train), len(GT_LABELS)))
        folds, fit_logs = [], []
        splitter = StratifiedGroupKFold(n_splits=self.config["cv_folds"], shuffle=True, random_state=self.config["seed"])
        for fold, (tr, va) in enumerate(splitter.split(self.train, self.y, self.groups)):
            if set(self.groups[tr]) & set(self.groups[va]) or set(self.y[tr]) != set(GT_LABELS):
                raise ValueError("CV group overlap or training class absent")
            model = direct_classifier([self.train[i] for i in tr], self.y[tr], self.groups[tr])
            pr = model.predict_proba([metadata_text(self.train[i]) for i in va])
            for j, label in enumerate(model.classes_):
                direct[va, GT_LABELS.index(label)] = pr[:, j]
            scores["lexical"][va] = ls[va]
            if has_dense:
                w, history = fit_adapter(x[tr], p, [self.targets[i] for i in tr], self.groups[tr], self.pids,
                    seed=self.config["seed"] + fold, epochs=self.config["adapter_epochs"], device="cuda:0")
                ads = adapted_vectors(x[va], w) @ p.T
                scores["dense"][va] = ds[va]
                scores["hybrid"][va] = 0.7 * ds[va] + 0.3 * ls[va]
                scores["adapter"][va] = ads
                scores["adapter_hybrid"][va] = 0.7 * ads + 0.3 * ls[va]
                fit_logs.append({"fold": fold, **history})
            folds.append({"fold": fold, "train_ids": [self.train[i]["record_id"] for i in tr],
                          "validation_ids": [self.train[i]["record_id"] for i in va],
                          "train_classes": dict(Counter(self.y[tr])), "validation_classes": dict(Counter(self.y[va]))})
            print(f"CV fold {fold+1} complete", flush=True)
        results = {}
        for name, s in scores.items():
            predictions = self.engine.batch(self.train, s)
            results[name] = {"raw": metric(self.y, [r["raw_decision"] for r in predictions]),
                             "applicability_gated": metric(self.y, [r["decision_label"] for r in predictions]),
                             "weak_target_agreement": weak_retrieval(s, self.targets, self.pids)}
            write_jsonl(self.out / f"train_cv/{name}_predictions.jsonl", predictions)
        results["direct_classifier_diagnostic"] = metric(self.y, [GT_LABELS[i] for i in direct.argmax(1)])
        results["always_dispose"] = metric(self.y, ["폐기"] * len(self.y))
        chosen = max(names, key=lambda n: (results[n]["applicability_gated"]["macro_f1"],
            results[n]["applicability_gated"]["accuracy"], -results[n]["applicability_gated"]["dangerous_disposal_count"], -names.index(n)))
        write_json(self.out / "train_cv/results.json", results)
        write_json(self.out / "train_cv/folds.json", folds)
        write_json(self.out / "train_cv/adapter_training.json", fit_logs)
        np.save(self.out / "train_cv/direct_probabilities.npy", direct)
        write_json(self.out / "model/selection.json", {"selected": chosen, "criterion": self.config["selection"],
            "available_candidates": names, "selected_before_validation_and_test": True})

    def fit_final(self):
        chosen = json.loads((self.out / "model/selection.json").read_text())["selected"]
        direct = direct_classifier(self.train, self.y, self.groups)
        adapter = None
        if (self.out / "model/train_vectors.npy").exists():
            adapter, history = fit_adapter(np.load(self.out / "model/train_vectors.npy"),
                np.load(self.out / "model/policy_vectors.npy"), self.targets, self.groups, self.pids,
                epochs=self.config["adapter_epochs"], seed=self.config["seed"], device="cuda:0")
            np.save(self.out / "model/adapter.npy", adapter)
            write_json(self.out / "model/adapter_training.json", history)
        bundle = {"selected": chosen, "direct_classifier": direct, "lexical": LexicalRetriever(self.policies),
            "adapter": adapter, "policies": self.policies, "rules": self.rules, "config": self.config,
            "encoder": json.loads((self.out / "encoder.json").read_text()) if (self.out / "encoder.json").exists() else None,
            "policy_vectors": np.load(self.out / "model/policy_vectors.npy") if (self.out / "model/policy_vectors.npy").exists() else None}
        joblib.dump(bundle, self.out / "model/base.joblib")

    def predict_split(self, split, bundle):
        rows = self.inputs(split)
        name = bundle["selected"]
        ls = bundle["lexical"].score(rows)
        scores = ls
        if name != "lexical":
            x = np.load(self.out / f"model/{split}_vectors.npy")
            if "adapter" in name:
                x = adapted_vectors(x, bundle["adapter"])
            scores = x @ bundle["policy_vectors"].T
            if "hybrid" in name:
                scores = 0.7 * scores + 0.3 * ls
        predictions = self.engine.batch(rows, scores)
        clf = bundle["direct_classifier"]
        direct_probs = clf.predict_proba([metadata_text(r) for r in rows])
        risk = 1 - direct_probs[:, list(clf.classes_).index("폐기")]
        direct = clf.classes_[direct_probs.argmax(1)].tolist()
        return rows, predictions, risk, direct

    def references(self, split, rows):
        if split == "test" and not (self.out / "model/frozen.json").exists():
            raise ValueError("Test references require frozen model and operating point")
        refs = {r["record_id"]: r for r in read_rows(self.split / f"evaluation_private/{split}_decision_reference.jsonl")}
        if set(refs) != {r["record_id"] for r in rows}:
            raise ValueError("Reference ID mismatch")
        return [refs[r["record_id"]] for r in rows]

    def calibrate(self):
        bundle = joblib.load(self.out / "model/base.joblib")
        rows, predictions, risk, direct = self.predict_split("validation", bundle)
        refs = self.references("validation", rows)
        y = np.array([r["decision_gt"] for r in refs])
        target = (y != "폐기").astype(int)
        groups = self.groups_for(rows)
        risk_model, oof_risk, risk_folds = crossfit_calibration(logits(risk), target, y, groups, self.config["seed"])
        correctness = np.array([int(p["raw_decision"] == gt) for p, gt in zip(predictions, y)])
        score = np.array([p["score"] for p in predictions])
        correct_model, oof_correct, correct_folds = crossfit_calibration(score, correctness, y, groups, self.config["seed"])
        curve = []
        for threshold in self.config["risk_thresholds"]:
            m = metric(y, apply_risk(predictions, oof_risk, threshold))
            curve.append({"threshold": threshold, **{k: m[k] for k in ("accuracy", "macro_f1", "coverage", "dangerous_disposal_count", "dangerous_disposal_rate", "disposal_precision", "selective_accuracy")}})
        best = min(curve, key=lambda m: (m["dangerous_disposal_count"], -m["coverage"], m["threshold"]))
        bundle.update(risk_calibrator=risk_model, correctness_calibrator=correct_model,
            risk_threshold=best["threshold"], calibration_version="validation-crossfit-v1-provisional")
        joblib.dump(bundle, self.out / "model/bundle.joblib")
        write_json(self.out / "validation/results.json", {"direct_diagnostic": metric(y, direct),
            "policy_raw": metric(y, [p["raw_decision"] for p in predictions]),
            "applicability_gated": metric(y, [p["decision_label"] for p in predictions]),
            "selected_crossfit_operating_point": best, "risk_curve": curve,
            "risk_uncalibrated": calibration_diagnostics(target, risk),
            "risk_crossfit_calibrated": calibration_diagnostics(target, oof_risk),
            "raw_decision_correctness_crossfit": calibration_diagnostics(correctness, oof_correct),
            "risk_folds": risk_folds, "correctness_folds": correct_folds,
            "selection_optimism": "Threshold chosen on these validation OOF predictions; final held-out test is required",
            "probability_status": "Provisional; sparse non-disposal classes and no independently verified evidence"})
        write_jsonl(self.out / "validation/predictions.jsonl", [{**p, "risk_crossfit": float(r),
            "correctness_crossfit": float(c)} for p, r, c in zip(predictions, oof_risk, oof_correct)])
        write_csv(self.out / "validation/risk_coverage.csv", curve)
        freeze = {"model_sha256": sha256(self.out / "model/bundle.joblib"), "selected": bundle["selected"],
            "risk_threshold": best["threshold"], "config": self.config,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "code_sha256": {str(p.relative_to(self.root)): sha256(p) for p in (self.root / "capstone").glob("*.py")},
            "test_label_access_for_selection": False}
        write_json(self.out / "model/frozen.json", freeze)

    def test(self):
        freeze = json.loads((self.out / "model/frozen.json").read_text())
        if freeze["model_sha256"] != sha256(self.out / "model/bundle.joblib"):
            raise ValueError("Frozen model changed")
        for name, expected in freeze["code_sha256"].items():
            if sha256(self.root / name) != expected:
                raise ValueError(f"Code changed after model freeze: {name}")
        bundle = joblib.load(self.out / "model/bundle.joblib")
        rows, predictions, risk, direct = self.predict_split("test", bundle)
        # Persist label-free predictions before opening references.
        calibrated = bundle["risk_calibrator"].predict(logits(risk))
        correctness = bundle["correctness_calibrator"].predict([p["score"] for p in predictions])
        operational = apply_risk(predictions, calibrated, bundle["risk_threshold"])
        by_id = {p["policy_id"]: p for p in self.policies}
        outputs = [output_record(r, {**p, "evaluation_year": self.config["evaluation_year"]}, by_id[p["policy_id"]],
            float(risk_p), float(correct_p), bundle["risk_threshold"], self.out.name, bundle["calibration_version"])
            for r,p,risk_p,correct_p in zip(rows,predictions,calibrated,correctness)]
        write_jsonl(self.out / "predictions/test_outputs.jsonl", outputs)
        write_jsonl(self.out / "test/predictions_before_reference.jsonl", [{**p, "operational_decision": op,
            "direct_diagnostic": d, "risk_calibrated": float(r)} for p,op,d,r in zip(predictions,operational,direct,calibrated)])
        refs = self.references("test", rows)
        y = [r["decision_gt"] for r in refs]
        variants = {"policy_raw": [p["raw_decision"] for p in predictions],
            "policy_applicability_gated": [p["decision_label"] for p in predictions],
            "policy_with_risk_gate": operational, "direct_classifier_diagnostic": direct,
            "always_dispose": ["폐기"] * len(y)}
        all_metrics = {k: metric(y,v) for k,v in variants.items()}
        common = [i for i,r in enumerate(refs) if all(r["human_reviews"][stage]["decision"] is not None for stage in ("department", "specialist"))]
        common_metrics = {k: metric([y[i] for i in common], [v[i] for i in common]) for k,v in variants.items()}
        for stage in ("department", "specialist"):
            common_metrics[stage] = metric([y[i] for i in common], [refs[i]["human_reviews"][stage]["decision"] for i in common])
        for stage in ("department", "specialist"):
            valid = [i for i,r in enumerate(refs) if r["human_reviews"][stage]["decision"] is not None]
            all_metrics[f"{stage}_available"] = metric([y[i] for i in valid], [refs[i]["human_reviews"][stage]["decision"] for i in valid])
        success = {}
        for model in ("policy_applicability_gated", "policy_with_risk_gate", "direct_classifier_diagnostic"):
            m = common_metrics[model]
            success[model] = {"beats_both_accuracy_and_macro_f1": all(m["accuracy"] > common_metrics[h]["accuracy"] and m["macro_f1"] > common_metrics[h]["macro_f1"] for h in ("department", "specialist")),
                "fewer_dangerous_errors_than_both": all(m["dangerous_disposal_count"] < common_metrics[h]["dangerous_disposal_count"] for h in ("department", "specialist"))}
        intervals = {k: cluster_intervals(y, variants[k], self.groups_for(rows), self.config["seed"],
            self.config["bootstrap_repeats"]) for k in ("policy_with_risk_gate", "direct_classifier_diagnostic")}
        paired_predictions = {k: [variants[k][i] for i in common] for k in ("policy_with_risk_gate", "direct_classifier_diagnostic")}
        paired_predictions.update({h: [refs[i]["human_reviews"][h]["decision"] for i in common] for h in ("department", "specialist")})
        paired = paired_intervals([y[i] for i in common],paired_predictions,self.groups_for(rows)[common],
                                   self.config["seed"],self.config["bootstrap_repeats"])
        result = {"all_test": all_metrics, "common_human_test": common_metrics,
            "common_record_ids": [rows[i]["record_id"] for i in common], "success_criteria": success,
            "intervals": intervals, "paired_model_minus_human_intervals_95": paired, "class_counts": dict(Counter(y)),
            "class_family_counts": {label: len({self.groups_for(rows)[i] for i,gt in enumerate(y) if gt == label}) for label in GT_LABELS},
            "risk_calibration": calibration_diagnostics(np.array(y) != "폐기", calibrated),
            "raw_decision_correctness_calibration": calibration_diagnostics([p["raw_decision"] == gt for p,gt in zip(predictions,y)], correctness),
            "independent_policy_accuracy": None, "independent_policy_accuracy_reason": "No independent expert policy GT",
            "recommendation_is_disposal_authorization": False}
        write_json(self.out / "test/results.json", result)
        error_rows = []
        for r, ref, pred, op in zip(rows, refs, predictions, operational):
            error_rows.append({"record_id": r["record_id"], **r["metadata"], "decision_gt": ref["decision_gt"],
                "raw_decision": pred["raw_decision"], "operational_decision": op, "policy_id": pred["policy_id"],
                "dangerous_error": ref["decision_gt"] != "폐기" and op == "폐기", "review_reasons": pred["review_reasons"],
                "interpretation": "Post-freeze error analysis; do not tune this model against these rows"})
        write_csv(self.out / "test/error_analysis.csv", error_rows)
        write_csv(self.out / "test/comparison.csv", [{"scope": scope, "model": k,
            **{f:m[f] for f in ("n", "accuracy", "macro_f1", "dangerous_disposal_count", "dangerous_disposal_rate", "disposal_precision", "coverage")}}
            for scope, values in (("all_available",all_metrics),("common_human_test",common_metrics)) for k,m in values.items()])

    def report(self):
        from .inference import export_outputs
        import jsonschema
        outputs = read_rows(self.out / "predictions/test_outputs.jsonl")
        schema = json.loads((self.root / "schemas/model_output_v2.schema.json").read_text())
        validator = jsonschema.Draft202012Validator(schema)
        by_id = {p["policy_id"]:p for p in self.policies}
        for row in outputs:
            validator.validate(row)
            for e in row["evidence"]:
                p = by_id[e["policy_id"]]
                if e["source_quote"] != p["original_cells"]["4"] or e["retention_quote"] != p["original_cells"]["3"] or e["source"] != p["source"]:
                    raise ValueError("Output citation differs from policy source")
        write_json(self.out / "predictions/validation.json",{"count":len(outputs),"schema_valid":True,"citations_exact":True})
        export_outputs(self.out / "predictions/test_outputs", outputs)
        results = json.loads((self.out / "test/results.json").read_text())
        selection = json.loads((self.out / "model/selection.json").read_text())
        frozen = json.loads((self.out / "model/frozen.json").read_text())
        lines = ["# 정책 기반 기록물 평가 — 첫 모델 실험", "", f"선택 모델: `{selection['selected']}`. GPU 물리 번호 0. 평가연도 2026.", "",
            "Train 3,003 / validation 648 / test 643. 심의회 GT 불변. 모델 입력은 메타데이터 6개뿐이다.", "",
            "## 동일 기록에서 사람과 비교", "", "| 모델 | n | Accuracy | Macro-F1 | 비폐기→폐기 | 추천 처리율 |",
            "|---|---:|---:|---:|---:|---:|"]
        for name,m in results["common_human_test"].items():
            lines.append(f"| {name} | {m['n']} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['dangerous_disposal_count']} / {m['true_non_disposal_count']} | {m['coverage']:.4f} |")
        lines += ["", "raw는 적용 조건 검토 전 진단이다. applicability_gated는 조건 미확인 시 기권한다. risk_gate는 추가 비폐기 위험 제어를 적용한다.",
            "기권은 전체 분모에 남기고 정답 클래스의 미탐으로 계산했다. 처리과 미기재 행은 공통 비교에서만 제외했다.", "",
            "## 목표 달성 여부", "", "```json", json.dumps(results["success_criteria"],ensure_ascii=False,indent=2), "```", "",
            "직접 Decision 분류기는 진단용이며 정책 기반 최종 모델이 아니다. 위험 오류 감소만으로 전체 목표 달성으로 보지 않는다.", "",
            "## 학습과 평가 계약", "", "- BGE-M3 encoder는 고정하고 약지도 양성 정책으로 residual query adapter를 학습했다. 전체 encoder 미세조정은 수행하지 않았다.",
            "- Train family-group 3-fold 결과로 정책 모델을 선택했다. 약지도 일치도는 전문가 근거 정확도가 아니다.",
            "- Validation family-group 교차 적합으로 보정을 진단하고 운영점을 선택한 뒤 모델·코드 해시를 동결했다.",
            f"- 선택한 비폐기 위험 임계값: {frozen['risk_threshold']}. 동결 이후 test를 평가했으며 test 기반 수정은 하지 않았다.",
            "- 이전 단계의 held-out 근거 자동 진단 통계와 일부 원본 표시 이력이 존재한다. 완전히 새 외부 평가셋은 아니다.", "",
            "## 신뢰도와 한계", "", "확률은 잠정 보정값이며 전문가 검증이나 폐기 허가를 뜻하지 않는다. 근거 정답 확률은 null이다.",
            "재책정 30년·보류에는 양립하는 정책 학습 타깃이 없으며, 제공 준칙만으로 모든 결정을 설명할 수 없다.",
            "Test 보류는 3건뿐이다. 0건의 위험 오류가 관측되어도 실제 위험 0%를 입증하지 않는다.",
            "독립 정책 정확도는 검수 정답이 없어 측정하지 않았다. 원문 인용·ID·계산의 구조적 검증과 구분한다.", "",
            "## 파일", "", "- `train_cv/results.json`: 선택 전 내부 비교와 약지도 일치도", "- `validation/results.json`: 보정 진단과 위험-처리율 운영점",
            "- `test/results.json`: 전체/공통 지표, 클래스별 지표, family bootstrap 구간", "- `test/error_analysis.csv`: 동결 후 오류 분석",
            "- `predictions/test_outputs.xlsx`: Decision·정책 근거·신뢰도·검토 여부", "- `model/bundle.joblib`: 로컬 추론 모델", "- `status.json`: 단계별 완료/실패·재개 상태", "",
            "## 다음 연구", "", "기관별 재책정 근거와 보류 절차를 확보하고 기존 blind workbook으로 독립 정책 검수를 진행한다. 이후 변경 모델의 독립 성능에는 새 평가 자료가 필요하다."]
        (self.out / "report.md").write_text("\n".join(lines)+"\n")
        self.plots(results)
        paths = [p for p in self.out.rglob("*") if p.is_file() and p.name not in {"outputs_manifest.json", "runner.log", "status.json", ".run.lock"} and "logs" not in p.parts]
        write_json(self.out / "outputs_manifest.json", {str(p.relative_to(self.out)): sha256(p) for p in paths})

    def plots(self, results):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        v = json.loads((self.out / "validation/results.json").read_text())
        fig, axes = plt.subplots(1,2,figsize=(10,4))
        curve = v["risk_curve"]
        axes[0].plot([p["coverage"] for p in curve],[p["dangerous_disposal_rate"] for p in curve],"o-")
        axes[0].set(xlabel="Recommendation coverage",ylabel="Non-disposal -> disposal rate",title="Validation operating points")
        for name,key in (("Validation cross-fit", "risk_crossfit_calibrated"),):
            b=v[key]["bins"]
            axes[1].plot([r["mean_probability"] for r in b],[r["observed_rate"] for r in b],"o-",label=name)
        b=results["risk_calibration"]["bins"]
        axes[1].plot([r["mean_probability"] for r in b],[r["observed_rate"] for r in b],"o-",label="Frozen test")
        axes[1].plot([0,1],[0,1],"--",color="grey")
        axes[1].set(xlabel="Predicted non-disposal probability",ylabel="Observed non-disposal rate",title="Provisional calibration")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(self.out / "metrics/risk_and_calibration.png",dpi=160)
        plt.close(fig)

    def run(self):
        with (self.out / ".run.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (self.out / "manifest.json").exists():
                previous = json.loads((self.out / "manifest.json").read_text())
                if previous["config"] != self.config:
                    raise ValueError("Resume configuration changed; use a new run directory")
                for path, expected in {**previous["input_files"], **previous["code_sha256"]}.items():
                    if sha256(self.root / path) != expected:
                        raise ValueError(f"Resume input/code changed: {path}; use a new run directory")
            self.stage("prepare", self.prepare)
            try:
                self.stage("embeddings", self.embeddings)
            except Exception:
                # Preserve a lexical CPU path; failed embedding artifacts are never consumed.
                for p in (self.out / "model").glob("*_vectors.npy"):
                    p.unlink()
                print("Dense encoder unavailable; continuing lexical baseline. See status.json",flush=True)
            self.stage("cross_validate", self.cross_validate)
            self.stage("fit_final", self.fit_final)
            self.stage("calibrate_and_freeze", self.calibrate)
            self.stage("test", self.test)
            self.stage("report", self.report)


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--out", type=Path, default=root / "artifacts/experiments/research_v1")
    parser.add_argument("--config", type=Path, default=root / "config/experiments_v1.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["gpu"]:
        parser.error("Set CUDA_VISIBLE_DEVICES=0 before starting this experiment")
    Experiment(root,args.out,config).run()


if __name__ == "__main__":
    # Pickle classes under their importable module, never under __main__.
    from capstone.experiments import main as module_main
    module_main()
