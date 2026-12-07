# Vendored from projects/disclosure/disclosure_v11/topic_rules.py (sha256 19dd55115220824d699cb9e48faf976623b3d94d5bb182bc5ffbf10c1b0b978c).
# Only change: rule/inventory paths point to data/disclosure (hand-written rules, kept in git).
"""Source-linked metadata topic checks, independent of decisions and labels.

``topic_supported`` means a predeclared compound set of metadata cues matched.
It never means that record contents, privacy harm, an exception, or a legal
ground have been verified. Explicit exception/procedural cues can block a fine
candidate while leaving topic support intact. No decision is made here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Mapping


EVIDENCE = Path(__file__).resolve().parents[3] / "data/disclosure"
DEFAULT_INVENTORY = EVIDENCE / "criteria_inventory.json"
DEFAULT_RULES = EVIDENCE / "topic_rules_v11_1.json"
SOURCE_SHA256 = "ad01dad963f9855bf2156607b37f01c8bfeb5ee00aef6d6fb442283aeb6b4649"
SCHEMA_VERSION = "disclosure.topic_rules.v11.1"
ASSESSMENT_VERSION = "disclosure.topic_assessment.v11.1"
INPUT_FIELDS = ("title", "folder_title")
CRITERION_IDS = tuple(f"JBNU-9-1-6-{i}" for i in range(1, 6))


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class TopicRuleEngine:
    """Evaluate all five rules using only title and folder_title.

    ``evaluate(metadata)`` returns a list in source order; ``assess`` returns one
    rule. Pass a flat metadata mapping, never an entire record. All nonallowlist
    fields are ignored, including department, scores, decisions and annotations.
    Policy and rule integrity checks happen on construction, before any query.
    """

    def __init__(self, inventory_path=DEFAULT_INVENTORY, rules_path=DEFAULT_RULES):
        self.inventory_path = Path(inventory_path).resolve()
        self.rules_path = Path(rules_path).resolve()
        inventory_raw = self.inventory_path.read_bytes()
        rules_raw = self.rules_path.read_bytes()
        self.inventory = json.loads(inventory_raw)
        self.spec = json.loads(rules_raw)
        self.inventory_sha256 = _digest(inventory_raw)
        self.rules_sha256 = _digest(rules_raw)
        if self.spec.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported topic rule schema")
        if self.spec.get("source_document_sha256") != SOURCE_SHA256:
            raise ValueError("Wrong HWP source in topic rules")
        if self.inventory.get("source_document_sha256") != SOURCE_SHA256:
            raise ValueError("Wrong HWP inventory")
        if self.spec.get("inventory_sha256") != self.inventory_sha256:
            raise ValueError("Topic rules were authored against a different inventory")
        if self.spec.get("positive_input_fields") != list(INPUT_FIELDS):
            raise ValueError("Positive evidence input allowlist changed")
        if [r["criterion_id"] for r in self.spec["rules"]] != list(CRITERION_IDS):
            raise ValueError("Expected exactly the five predeclared code-6 rules")
        self._paragraphs = {p["paragraph_id"]: p for p in self.inventory["paragraphs"]}
        self._criteria = {c["criterion_id"]: c for c in self.inventory["criteria"]}
        self._clauses = {c["clause_id"]: c for c in self.inventory["clauses"]}
        self._compiled = {}
        self._validate_source_quotes(self.spec)
        for rule in self.spec["rules"]:
            if rule["source_criterion_quote"]["exact_quote"] != self._criteria[rule["criterion_id"]]["exact_quote"]:
                raise ValueError("Criterion source quote mismatch")
            if rule["body_conditions_status"] != "unknown":
                raise ValueError("Body conditions must remain unknown")
            groups = {g["group_id"]: g for g in rule["cue_groups"]}
            if len(groups) != len(rule["cue_groups"]):
                raise ValueError("Duplicate cue group")
            for role in rule["required_roles"]:
                if not role["any_of_groups"] or any(g not in groups for g in role["any_of_groups"]):
                    raise ValueError("Unknown or empty required role")
            for group in rule["cue_groups"]:
                for cue in group["cues"]:
                    key = (rule["criterion_id"], group["group_id"], cue["cue_id"])
                    if key in self._compiled:
                        raise ValueError("Duplicate cue ID")
                    pattern = re.compile(cue["pattern"])
                    if pattern.search("") is not None:
                        raise ValueError("Empty-string cue patterns are forbidden")
                    self._compiled[key] = pattern
            for block in rule["blocking_rules"]:
                for key in ("when_group",):
                    if block[key] not in groups:
                        raise ValueError("Unknown blocking group")
                if any(g not in groups for g in block.get("unless_any_groups", [])):
                    raise ValueError("Unknown blocking exception group")

    def _validate_source_quotes(self, node):
        if isinstance(node, list):
            for child in node:
                self._validate_source_quotes(child)
        elif isinstance(node, dict):
            if {"exact_quote", "source_spans", "quote_sha256"} <= node.keys():
                pieces = []
                for span in node["source_spans"]:
                    p = self._paragraphs[span["paragraph_id"]]
                    if not 0 <= span["start"] < span["end"] <= len(p["text"]):
                        raise ValueError("Invalid source quote span")
                    if span["global_start"] != p["global_start"] + span["start"]:
                        raise ValueError("Source quote global start mismatch")
                    if span["global_end"] != p["global_start"] + span["end"]:
                        raise ValueError("Source quote global end mismatch")
                    for field in ("source_section", "record_offset", "payload_offset", "paragraph_index"):
                        if span[field] != p[field]:
                            raise ValueError(f"Source locator mismatch: {field}")
                    pieces.append(p["text"][span["start"]:span["end"]])
                if "\n".join(pieces) != node["exact_quote"]:
                    raise ValueError("Rule source quote is not exact")
                if _digest(node["exact_quote"].encode("utf-8")) != node["quote_sha256"]:
                    raise ValueError("Rule source quote hash mismatch")
            for child in node.values():
                self._validate_source_quotes(child)

    @staticmethod
    def _metadata(metadata: Mapping):
        if not isinstance(metadata, Mapping):
            raise TypeError("Expected a flat metadata mapping")
        if "metadata" in metadata:
            raise ValueError("Pass record['metadata'], not the whole record")
        selected = {}
        for field in INPUT_FIELDS:
            value = metadata.get(field, "")
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise TypeError(f"Metadata {field} must be a string or None")
            selected[field] = value
        return selected

    def evaluate(self, metadata: Mapping) -> list[dict]:
        selected = self._metadata(metadata)
        return [self._assess(selected, rule) for rule in self.spec["rules"]]

    def assess(self, metadata: Mapping, criterion_id: str) -> dict:
        selected = self._metadata(metadata)
        for rule in self.spec["rules"]:
            if rule["criterion_id"] == criterion_id:
                return self._assess(selected, rule)
        raise ValueError("Only JBNU-9-1-6-1 through JBNU-9-1-6-5 are supported")

    def _assess(self, metadata, rule):
        group_matches, cue_groups = {}, {g["group_id"]: g for g in rule["cue_groups"]}
        for group in rule["cue_groups"]:
            matches = []
            for cue in group["cues"]:
                pattern = self._compiled[(rule["criterion_id"], group["group_id"], cue["cue_id"])]
                for field in INPUT_FIELDS:
                    for match in pattern.finditer(metadata[field]):
                        matches.append({
                            "field": field, "start": match.start(), "end": match.end(),
                            "text": match.group(), "role": group["role"],
                            "group_id": group["group_id"], "cue_id": cue["cue_id"],
                            "alias_source_concept": cue["alias_source_concept"],
                            "source_quote": cue["source_reference"]["exact_quote"],
                            "source_reference": cue["source_reference"],
                            "mapping_kind": cue["mapping_kind"],
                            "author_interpretation": cue["author_interpretation"],
                        })
            # Source order then metadata order, independent of score or Decision.
            group_matches[group["group_id"]] = sorted(matches, key=lambda x:
                (INPUT_FIELDS.index(x["field"]), x["start"], x["end"], x["cue_id"]))
        roles = []
        for required in rule["required_roles"]:
            present = [g for g in required["any_of_groups"] if group_matches[g]]
            roles.append({"role": required["role"], "satisfied": bool(present),
                          "any_of_groups": required["any_of_groups"], "matched_groups": present,
                          "source_basis": required["source_basis"],
                          "author_interpretation": required["author_interpretation"]})
        missing_roles = [r["role"] for r in roles if not r["satisfied"]]
        block_reasons = []
        for blocking in rule["blocking_rules"]:
            if not group_matches[blocking["when_group"]]:
                continue
            if any(group_matches[g] for g in blocking.get("unless_any_groups", [])):
                continue
            block_reasons.append({
                "block_id": blocking["block_id"], "when_group": blocking["when_group"],
                "reason": blocking["reason"], "scope": "detailed_candidate_only",
                "legal_condition_or_exception_fulfillment": "unknown",
                "author_interpretation": blocking["author_interpretation"],
            })
        positive = [m for g, matches in group_matches.items()
                    if cue_groups[g]["kind"] == "positive" for m in matches]
        negative = [m for g, matches in group_matches.items()
                    if cue_groups[g]["kind"] == "negative" for m in matches]
        exceptions = [m for g, matches in group_matches.items()
                      if cue_groups[g]["kind"] == "exception" for m in matches]
        weak = [m for g, matches in group_matches.items()
                if cue_groups[g]["kind"] == "weak" for m in matches]
        topic_supported, blocked = not missing_roles, bool(block_reasons)
        return {
            "schema_version": ASSESSMENT_VERSION, "criterion_id": rule["criterion_id"],
            "reason_code": 6, "topic_supported": topic_supported, "blocked": blocked,
            "eligible": topic_supported and not blocked,
            "topic_status": "supported" if topic_supported else "insufficient_metadata_context",
            "missing_roles": missing_roles, "role_assessments": roles,
            "positive_cues": positive, "negative_cues": negative, "exception_cues": exceptions,
            "weak_cues": weak, "block_reasons": block_reasons,
            "exception_check_required": bool(exceptions),
            "context_check_required": bool(negative) or blocked,
            "expert_exception_check_always_required": True,
            "exception_fulfillment": "unknown",
            "body_conditions_status": "unknown", "unknown_conditions": rule["unknown_conditions"],
            "applicability": "candidate_only_unverified", "legal_applicability": "unknown",
            "body_observed": False, "decision_effect": "none",
            "candidate_semantics": "metadata_supports_business_topic_not_body_information_presence",
            "department_used_as_positive_evidence": False,
            "input_fields_used": list(INPUT_FIELDS),
            "input_metadata_sha256": _digest(json.dumps(metadata, ensure_ascii=False, sort_keys=True,
                                                         separators=(",", ":")).encode("utf-8")),
            "source_document_sha256": SOURCE_SHA256,
            "inventory_sha256": self.inventory_sha256, "rules_sha256": self.rules_sha256,
            "source_links": rule["source_links"],
            "source_criterion_quote": rule["source_criterion_quote"],
            "source_clause_quote": rule["source_clause_quote"],
            "source_explicit_exceptions": rule["source_explicit_exceptions"],
            "temporal_requirement": rule["temporal_requirement"],
            "author_interpretation": rule["author_interpretation"],
        }


def evaluate(metadata: Mapping, inventory_path=DEFAULT_INVENTORY, rules_path=DEFAULT_RULES):
    """Convenience API; reuse TopicRuleEngine for repeated case evaluation."""
    return TopicRuleEngine(inventory_path, rules_path).evaluate(metadata)
