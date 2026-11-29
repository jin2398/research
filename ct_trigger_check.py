"""가짜 학습 명령으로 CT 제어 흐름을 검사합니다."""
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ct_config import load_ct_paths
from ct_monitor import monitor_once


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_logs(path, count):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["event_id"])
        writer.writerows((f"TEST-{i}",) for i in range(count))


WORKER = '''import csv
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parent
assert Path(os.environ["CT_LOGS_PATH"]).resolve() == root / "logs.csv"

with (root / "logs.csv").open(newline="", encoding="utf-8") as handle:
    count = sum(1 for _ in csv.reader(handle)) - 1

assert int(os.environ["CT_LOG_COUNT"]) == count == 10100

with (root / "calls.txt").open("a", encoding="utf-8") as handle:
    handle.write(os.environ["CT_RUN_ID"] + "\\n")

output = Path(os.environ["CT_OUTPUT_DIR"])

(output / "fake_model.txt").write_text(
    "TEST ONLY - NOT A MODEL",
    encoding="utf-8",
)
(output / "fake_metrics.json").write_text(
    json.dumps({"hit_rate_at_50": 0.31, "test_only": True}),
    encoding="utf-8",
)
Path(os.environ["CT_RESULT_PATH"]).write_text(
    json.dumps({
        "run_id": os.environ["CT_RUN_ID"],
        "model_files": ["fake_model.txt"],
        "metrics_file": "fake_metrics.json",
        "test_only": True,
    }),
    encoding="utf-8",
)
'''


def main():
    paths = load_ct_paths()
    protected = [paths["state_path"], paths["metrics_path"]]
    before = {path: digest(path) for path in protected}

    with TemporaryDirectory(prefix="ct trigger check ") as directory:
        root = Path(directory).resolve()
        logs = root / "logs.csv"
        metrics = root / "metrics.json"
        state = root / "state.json"

        worker = root / "fake_worker.py"
        worker.write_text(WORKER, encoding="utf-8")
        metrics.write_text(
            '{"hit_rate_at_50": 0.27}',
            encoding="utf-8",
        )
        metrics_before = metrics.read_bytes()

        argv = [sys.executable, str(worker)]
        command = (
            subprocess.list2cmdline(argv)
            if os.name == "nt"
            else shlex.join(argv)
        )

        def check(**kwargs):
            return monitor_once(
                logs,
                metrics,
                state,
                train_command=command,
                training_timeout_sec=30,
                **kwargs,
            )

        # 기존 100건을 테스트 기준점으로 등록합니다.
        write_logs(logs, 100)
        initial = check(initialize_baseline=True)
        assert not initial["trained"]
        assert initial["last_trained_log_count"] == 100
        assert not (root / "calls.txt").exists()

        # 신규 9,999건에서는 명령이 실행되면 안 됩니다.
        write_logs(logs, 10099)
        waiting = check()
        assert waiting["new_logs_since_training"] == 9999
        assert not waiting["training_due"]
        assert not waiting["trained"]
        assert not (root / "calls.txt").exists()
        print("PASS: no worker call below 10000 new rows")

        # 신규 10,000건에서 가짜 학습 명령을 실행합니다.
        write_logs(logs, 10100)
        completed = check()
        assert completed["trained"], completed.get("training_error")
        assert completed["model_version"] == "v1.1"
        assert completed["last_trained_log_count"] == 10100
        assert completed["new_logs_since_training"] == 0
        assert not completed["training_due"]
        assert completed["last_training_hit_rate"] == 0.31
        assert completed["training_error"] is None

        saved = json.loads(state.read_text(encoding="utf-8"))
        assert saved["model_version"] == "v1.1"
        assert saved["last_trained_log_count"] == 10100
        assert (
            saved["last_training_run_id"]
            == completed["last_training_run_id"]
        )
        assert any(
            event["event"] == "training_completed"
            for event in saved["history"]
        )
        print("PASS: fake result validated and CT state saved")

        # 로그가 늘지 않았으므로 다시 실행되면 안 됩니다.
        repeated = check()
        assert not repeated["trained"]
        assert not repeated["training_due"]
        assert repeated["model_version"] == "v1.1"

        calls = (
            (root / "calls.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        assert calls == [completed["last_training_run_id"]]
        assert metrics.read_bytes() == metrics_before
        print("PASS: unchanged logs did not trigger a second worker call")

    for path, previous in before.items():
        assert digest(path) == previous, f"Real file changed: {path}"

    print("PASS: real CT state and dashboard metrics preserved")
    print("FAKE WORKER INTEGRATION CHECK PASSED")


if __name__ == "__main__":
    main()