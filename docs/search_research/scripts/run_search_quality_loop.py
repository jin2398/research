"""Run and resume a finite search-quality sweep without modifying serving."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

DEFAULT_STATE = Path("data/search_eval/image_search_quality_loop_20261129")
HOLDOUT_ROOT = DEFAULT_STATE.with_name("image_search_quality_holdouts_20261129")
TARGETS = {"ndcg_at_10": .50, "mrr": .55}


@contextmanager
def exclusive(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f"A quality run already owns {folder}") from error
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"A quality run already owns {folder}") from error
        yield
        # Closing the handle releases the OS lock, including after interruption.


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def fingerprint(sweep):
    from scripts import experiment_fashion_clip_attribute_rerank as attributes
    from scripts import experiment_fashion_clip_rerank as fashion
    from scripts import search_quality_sweep as operations
    from src.search.review_dataset import file_hash

    config = sweep.config
    paths = [Path(__file__), Path(operations.__file__), Path(fashion.__file__), Path(attributes.__file__),
             Path("scripts/experiment_fashion_clip_semantic_rerank.py"), Path("scripts/experiment_fashion_clip_group_retrieval.py"),
             Path("src/search/image_shortlist_ranking.py"),
             operations.CONFIG_PATH, attributes.MODEL, attributes.RESULT,
             fashion.MODEL_DIR / "model.safetensors", fashion.MODEL_DIR / "preprocessor_config.json",
             fashion.MODEL_DIR / "config.json", config.artifacts_dir / "products.index",
             config.artifacts_dir / "products.jsonl", config.products_csv,
             config.artifacts_dir / "image_shortlist_ranking.json"]
    for name, folder in operations.SETS:
        if name != "earlier300":
            paths.extend((folder / "freeze.json", folder / "test/image_inputs.json"))
    result = {str(path): file_hash(path) for path in paths}
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


def qualifies(candidate, reference):
    return (all(candidate[key] >= target for key, target in TARGETS.items())
            and candidate["hit_at_10"] >= reference["hit_at_10"] - 1e-12)


def holdout_path(state_folder, signature):
    attempt = str(state_folder.resolve()) + "\n" + signature
    return HOLDOUT_ROOT / ("autowide" + hashlib.sha256(attempt.encode()).hexdigest()[:16])


def best_trial(stages, *, required=False):
    trials = []
    for stage in stages.values():
        before = stage["baseline"]["metrics"]
        for trial in stage["trials"]:
            after = trial["result"]["metrics"]
            if not required or qualifies(after, before):
                trials.append(trial)
    return max(trials, default=None, key=lambda row: (row["result"]["metrics"]["ndcg_at_10"],
                                                       row["result"]["metrics"]["mrr"],
                                                       row["result"]["metrics"]["hit_at_10"]))


def summary(state):
    best = best_trial(state["stages"])
    return {"status": state["status"], "targets": TARGETS,
            "widths_completed": list(state["stages"]), "widths_planned": state["widths"],
            "trials_completed": sum(len(stage["trials"]) for stage in state["stages"].values()),
            "best_development": {"policy": best["policy"], "metrics": best["result"]["metrics"],
                                 "new_hits": best["result"]["new_hits"]} if best else None,
            "independent": state.get("validation")}


def run(folder, stage_limit):
    from scripts.search_quality_sweep import WIDTHS, Sweep, run_width, verify

    path = folder / "state.json"
    with exclusive(folder):
        state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        sweep = Sweep(folder)
        signature = fingerprint(sweep)
        if state is not None and (state["fingerprint"] != signature or state["widths"] != list(WIDTHS)):
            raise ValueError("The experiment inputs changed. Use a separate --state-dir to start a new run.")
        if state is None:
            state = {"fingerprint": signature, "widths": list(WIDTHS), "status": "running", "stages": {}}
            save(path, state)
        if state["status"] in ("targets_met", "holdout_failed", "plan_exhausted"):
            print(json.dumps(summary(state), indent=2), flush=True)
            return

        pending = [width for width in WIDTHS if str(width) not in state["stages"]]
        next_widths = pending[:stage_limit] if stage_limit is not None else pending
        print("Completed widths", list(state["stages"]), "next widths", next_widths, flush=True)
        if next_widths:
            folds = sweep.development()
            for width in next_widths:
                compared = run_width(folds, sweep.ids, width)
                state["stages"][str(width)] = compared
                state["status"] = "running"
                save(path, state)
                print(f"Saved width {width or 'all'} with {len(compared['trials'])} trials", flush=True)

        if len(state["stages"]) < len(WIDTHS):
            state["status"] = "checkpointed"
        else:
            if "locked_policy" not in state:
                candidate = best_trial(state["stages"], required=True)
                if candidate is None:
                    state["status"] = "plan_exhausted"
                else:
                    state["locked_policy"] = candidate["policy"]
                    state["status"] = "validating"
                    save(path, state)
            if "locked_policy" in state:
                holdout = holdout_path(folder, signature)
                state["holdout_dir"] = holdout.as_posix()
                save(path, state)
                with exclusive(HOLDOUT_ROOT):
                    earlier = [query for query in HOLDOUT_ROOT.glob("*/test/queries.jsonl") if query.parent.parent != holdout]
                    sweep.reserve_holdout(holdout, sorted(earlier))
                outcome = verify(sweep.fresh(holdout), sweep.ids, state["locked_policy"])
                state["validation"] = outcome
                measured = outcome["selected"]["metrics"]
                state["status"] = "targets_met" if qualifies(measured, outcome["baseline"]) else "holdout_failed"
        save(path, state)
        print(json.dumps(summary(state), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "status"), nargs="?", default="run")
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--max-new-stages", type=int)
    args = parser.parse_args()
    if args.max_new_stages is not None and args.max_new_stages < 1:
        parser.error("--max-new-stages must be positive")
    if args.action == "status":
        path = args.state_dir / "state.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        print(json.dumps(summary(state) if state else {"status": "not_started"}, indent=2))
    else:
        run(args.state_dir, args.max_new_stages)


if __name__ == "__main__":
    main()
