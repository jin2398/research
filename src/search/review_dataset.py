"""Validation and honest pooled metrics for the human-reviewed v2 pilot."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from hashlib import file_digest, sha256
from pathlib import Path


def read_cases(path: Path) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    ids, groups, texts, families = set(), {}, {}, {}
    for case in cases:
        qid, split = case["query_id"], case["split"]
        if qid in ids or split not in {"valid", "test"} or case["mode"] not in {"text", "image", "hybrid"}:
            raise ValueError("Duplicate query ID or invalid split/mode")
        ids.add(qid)
        for key, mapping in ((case["intent_id"], groups),
                             (" ".join(case["query_text"].casefold().split()), texts),
                             (case.get("source_product_code", ""), families)):
            if key and mapping.setdefault(key, split) != split:
                raise ValueError("An intent, exact query text, or source product family crosses splits")
        if case["mode"] in {"text", "hybrid"} and not case["query_text"].strip():
            raise ValueError("Text/hybrid request needs text")
    return cases


def query_hash(case: dict) -> str:
    return sha256(json.dumps(case, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_grades(path: Path, catalog_ids: set[str], query_ids: set[str]) -> dict[tuple[str, str], dict[str, int]]:
    grades: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if not row.get("grade", "").strip():
                continue
            qid, pid = row["query_id"], row["product_id"]
            reviewer = row["reviewer_id"].strip()
            if qid not in query_ids or pid not in catalog_ids or not reviewer or row["grade"] not in {"0", "1", "2", "3"}:
                raise ValueError("Unknown query/product, reviewer missing, or invalid grade")
            if reviewer in grades[qid, pid]:
                raise ValueError("Duplicate reviewer judgment for a query/product pair")
            grades[qid, pid][reviewer] = int(row["grade"])
    return grades


def pooled_metrics(rankings: dict[str, list[str]], judgments: dict[str, int], k: int = 10) -> dict:
    """Unknowns are errors, never implicit negatives; ideal DCG uses judged pool."""
    if any(pid not in judgments for ranked in rankings.values() for pid in ranked[:k]):
        raise ValueError("Unjudged top-k results; complete human review before scoring")
    positives = {pid for pid, grade in judgments.items() if grade >= 2}
    ideal = sum((2 ** grade - 1) / math.log2(i + 2)
                for i, grade in enumerate(sorted(judgments.values(), reverse=True)[:k]))
    result = {}
    for method, ranked in rankings.items():
        ranked = ranked[:k]
        if len(set(ranked)) != len(ranked):
            raise ValueError("Duplicate product in a ranking")
        rr = next((1 / (i + 1) for i, pid in enumerate(ranked) if pid in positives), 0)
        dcg = sum((2 ** judgments[pid] - 1) / math.log2(i + 2) for i, pid in enumerate(ranked))
        result[method] = {"mrr_at_10_grade_ge_2": rr, "pooled_graded_ndcg_at_10": dcg / ideal if ideal else None}
    return result


def evaluation_report(folder: Path, split: str = "test", min_reviewers: int = 1) -> dict:
    if min_reviewers not in (1, 2):
        raise ValueError("min_reviewers must be 1 or 2")
    queries_path = folder / "queries.jsonl"
    cases = read_cases(queries_path)
    run = json.loads((folder / "candidate_runs.json").read_text(encoding="utf-8"))
    if sha256(queries_path.read_bytes()).hexdigest() != run["queries_sha256"]:
        raise ValueError("Query definitions changed after retrieval; rebuild the candidate pool")
    for source, digest in run.get("ranker_source_sha256", {}).items():
        if sha256(Path(source).read_bytes()).hexdigest() != digest:
            raise ValueError("Search code changed after retrieval; create a new version and candidate pool")
    if run.get("source_photo_sha256"):
        from .clip_faiss import SearchConfig
        config = SearchConfig.from_yaml(Path(run["config_path"]))
        for image, digest in run["source_photo_sha256"].items():
            if file_hash(config.image_root / image) != digest:
                raise ValueError("An input photo changed after retrieval; create a new version")
        if file_hash(config.artifacts_dir / "products.index") != run["index_sha256"]:
            raise ValueError("Index changed after retrieval; create a new version")
    grades = load_grades(folder / "judgments.csv", set(run["catalog_ids"]), {c["query_id"] for c in cases})
    with (folder / "query_approvals.csv").open(encoding="utf-8-sig", newline="") as handle:
        approvals = {(row["query_id"], row["query_sha256"]) for row in csv.DictReader(handle)
                     if row["reviewer_id"].strip()}
    output, pending = {}, []
    for case in cases:
        if case["split"] != split:
            continue
        qid = case["query_id"]
        ranked = run["rankings"].get(qid, {})
        pool = run["pools"].get(qid, [])
        if not ranked or (qid, query_hash(case)) not in approvals:
            pending.append({"query_id": qid, "reason": "Query needs human approval or image/retrieval is missing"})
            continue
        agreed = {}
        for pid in pool:
            votes = grades.get((qid, pid), {})
            if len(votes) < min_reviewers or len(set(votes.values())) != 1:
                break
            agreed[pid] = next(iter(votes.values()))
        if len(agreed) != len(pool):
            pending.append({"query_id": qid, "reason": f"Need {min_reviewers} reviewer(s) with consistent judgments per pooled result"})
            continue
        output[qid] = pooled_metrics(ranked, agreed)
    complete = bool(output) and not pending
    means = {}
    if complete:
        methods = {name for result in output.values() for name in result}
        for method in sorted(methods):
            rows = [result[method] for result in output.values() if method in result]
            means[method] = {"queries": len(rows), "mrr_at_10_grade_ge_2": sum(r["mrr_at_10_grade_ge_2"] for r in rows) / len(rows),
                             "queries_with_zero_ideal_dcg_in_pool": sum(r["pooled_graded_ndcg_at_10"] is None for r in rows),
                             "pooled_graded_ndcg_at_10": sum(r["pooled_graded_ndcg_at_10"] or 0 for r in rows) / len(rows)}
    return {"dataset_version": "v2-pilot-optional-manual", "split": split,
            "state": ("single_reviewer_pilot" if min_reviewers == 1 else "reviewed_pilot") if complete else "optional_review_incomplete",
            "required_reviewers": min_reviewers,
            "pending": pending, "reviewed_queries": len(output), "metrics": means,
            "per_query": output if complete else {},
            "limitations": ["AI-drafted query intents require human approval; images are catalog images.",
                            "Source product families are excluded for image/hybrid queries.",
                            "Ideal DCG uses the judged candidate pool, not all catalog-relevant items.",
                            "No-positive pooled queries contribute zero to aggregate NDCG; pool emptiness is not catalog absence.",
                            "Do not compare this graded pooled metric directly with v1 binary attribute NDCG.",
                            "This is a small development pilot, not an independent final benchmark."]}
