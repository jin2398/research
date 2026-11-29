"""Objective catalog-attribute diagnostics; not human satisfaction judgments."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict

from src.evaluation.search_metrics import evaluate_rankings

FIELDS = {"category": "category_small", "color": "color", "pattern": "pattern"}


class CatalogLabels:
    def __init__(self, products: list[dict], families: dict[str, str]) -> None:
        self.ids = {row["product_id"] for row in products}
        if not self.ids.issubset(families):
            raise ValueError("Product family mapping is incomplete")
        self.families = families
        self.by_attribute = {key: defaultdict(set) for key in FIELDS}
        self.by_family = defaultdict(set)
        for row in products:
            pid = row["product_id"]
            self.by_family[families[pid]].add(pid)
            for key, field in FIELDS.items():
                self.by_attribute[key][str(row[field]).casefold()].add(pid)

    def excluded_ids(self, case: dict) -> set[str]:
        return self.by_family[case["source_product_code"]] if case.get("exclude_source_family") else set()

    def relevant_ids(self, case: dict) -> set[str] | None:
        # Never turn an unverifiable requirement into a positive/negative label.
        if case.get("unscorable_requirements"):
            return None
        conditions = case.get("conditions", {})
        if not conditions.get("category") or set(conditions) - {*FIELDS, "not_color"}:
            raise ValueError("Explicit category and supported conditions are required")
        relevant = self.ids.copy()
        for key in FIELDS:
            if value := conditions.get(key):
                relevant &= self.by_attribute[key].get(value.casefold(), set())
        for color in conditions.get("not_color", []):
            relevant -= self.by_attribute["color"].get(color.casefold(), set())
        return relevant - self.excluded_ids(case)


def summarize(cases: list[dict], rankings: dict[str, dict[str, list[str]]],
              labels: CatalogLabels) -> dict:
    groups = defaultdict(list)
    intent_groups = defaultdict(list)
    per_query, skipped = [], []
    for case in cases:
        qid = case["query_id"]
        relevant = labels.relevant_ids(case)
        if relevant is None:
            skipped.append({"query_id": qid, "requirements": case["unscorable_requirements"]})
            continue
        if qid not in rankings or not rankings[qid]:
            raise ValueError(f"Retrieval missing for {qid}; cannot finalize a partial run")
        for method, ranked in rankings[qid].items():
            if len(set(ranked)) != len(ranked) or not set(ranked).issubset(labels.ids):
                raise ValueError("Duplicate or unknown product in retrieved results")
            if set(ranked) & labels.excluded_ids(case):
                raise ValueError("Source product family appears in evaluation results")
            metric = asdict(evaluate_rankings([(ranked, relevant)]))
            row = {"query_id": qid, "intent_id": case["intent_id"], "split": case["split"],
                   "mode": case["mode"], "variant": case["variant"], "method": method,
                   "relevant_catalog_items": len(relevant), "ranked_product_ids": ranked,
                   "metrics": metric}
            per_query.append(row)
            for grouping, value in (("mode", case["mode"]), ("variant", case["variant"])):
                groups[case["split"], grouping, value, method].append((ranked, relevant))
            intent_groups[case["split"], case["mode"], method, case["intent_id"]].append(metric)
    aggregated = []
    for (split, grouping, value, method), rows in sorted(groups.items()):
        aggregated.append({"split": split, "grouping": grouping, "group": value,
                           "method": method, "metrics": asdict(evaluate_rankings(rows))})
    balanced = defaultdict(list)
    for (split, mode, method, intent), rows in intent_groups.items():
        balanced[split, mode, method].append({key: sum(r[key] for r in rows) / len(rows)
                                             for key in ("mrr", "ndcg_at_10", "recall_at_10")})
    intent_macro = [{"split": split, "mode": mode, "method": method, "independent_intent_groups": len(rows),
                     **{key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}}
                    for (split, mode, method), rows in sorted(balanced.items())]
    return {"state": "completed_attribute_diagnostic", "manual_review_required": False,
            "label_source": "explicit task specification matched against catalog category/color/pattern",
            "groups": aggregated, "intent_macro": intent_macro, "per_query": per_query,
            "unscorable_cases": skipped,
            "limitations": ["Catalog attribute consistency is not style, fit, or customer satisfaction.",
                            "Queries are synthetic templates, not real customer logs.",
                            "Paraphrases of one intent are correlated; report intent groups as well as query counts.",
                            "Existing catalog images do not establish performance on user-taken photos.",
                            "Zero-relevant catalog cases remain in averages at zero and are counted separately.",
                            "Settings are frozen from v1; no v2 test tuning or API parameter changes."]}
