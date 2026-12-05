"""NDCG@50 ceiling on the simulator log: how far can any re-ranking go?

Same protocol as evaluate_retrieval_ranking (time-sorted 8/1/1 split, context =
train+valid, truth = items viewed/carted/purchased in the test period, k = 50).

Reported:
  repeat_share            share of test items the user already touched in context
  recent_history          recommend the user's 50 most recent distinct items
  oracle_category_popular cheats: knows the categories the user browses in the test
                          period and recommends the most popular items of each.
                          Not achievable by a model; an informal upper reference.

CLI:
    python -m src.evaluation.ndcg_ceiling --config config/retrieval_ranking.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .metrics import hit_rate_at_k, ndcg_at_k


def run(config_path: Path, k: int = 50) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data, col = cfg["data"], cfg["columns"]
    uid, pid, etype, item = col["user_id"], col["product_id"], col["event_type"], col["item_id"]

    events = pd.read_csv(data["events_path"], dtype=str, usecols=[uid, pid, etype, col["timestamp"]])
    events = events.sort_values(col["timestamp"], kind="stable").reset_index(drop=True)
    cut = int(len(events) * (cfg["split"]["train"] + cfg["split"]["valid"]))
    catalog = set(pd.read_csv(data["catalog_path"], dtype=str, usecols=[item])[item])

    def clicks(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[frame[etype].isin(cfg["click_events"]) & frame[pid].isin(catalog)]

    context, test = clicks(events.iloc[:cut]), clicks(events.iloc[cut:])
    category = (pd.read_csv(data["products_path"], dtype=str, usecols=[item, "category_small"],
                            encoding="utf-8-sig").set_index(item)["category_small"])
    context = context.assign(cat=context[pid].map(category))
    test = test.assign(cat=test[pid].map(category))

    truth = test.groupby(uid)[pid].apply(set)
    recent = context.groupby(uid)[pid].apply(lambda s: list(dict.fromkeys(s[::-1])))
    popular_by_cat = {c: g[pid].value_counts().index[:k].tolist() for c, g in context.groupby("cat")}
    test_cats = test.groupby(uid)["cat"].apply(lambda s: s.value_counts().index.tolist())

    def oracle(user: str) -> list[str]:
        out: list[str] = []
        for c in test_cats[user]:
            out += popular_by_cat.get(c, [])
            if len(out) >= k:
                break
        return out

    lists = {"recent_history": {u: recent.get(u, []) for u in truth.index},
             "oracle_category_popular": {u: oracle(u) for u in truth.index}}
    seen = {u: set(recent.get(u, [])) for u in truth.index}
    report: dict[str, Any] = {
        "protocol": {"config": str(config_path), "users": int(len(truth)), "k": k,
                     "avg_truth_items": round(float(truth.map(len).mean()), 2)},
        "repeat_share": round(float(np.mean([len(t & seen[u]) / len(t) for u, t in truth.items()])), 4),
        "users_with_repeat": round(float(np.mean([bool(t & seen[u]) for u, t in truth.items()])), 4),
    }
    for name, recs in lists.items():
        report[name] = {
            "hit_rate_at_50": round(float(np.mean([hit_rate_at_k(recs[u], t, k) for u, t in truth.items()])), 4),
            "ndcg_at_50": round(float(np.mean([ndcg_at_k(recs[u], t, k) for u, t in truth.items()])), 4),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/retrieval_ranking.yaml"))
    parser.add_argument("--out", type=Path, default=Path("docs/ndcg_ceiling.json"))
    args = parser.parse_args()
    report = run(args.config)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
