"""시뮬레이터 로그를 별도의 CT 통합 로그에 병합합니다."""
import csv
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

ROOT = Path(__file__).resolve().parent
REQUIRED = {
    "event_id", "timestamp", "user_id",
    "session_id", "event_type", "product_id",
}


def fingerprint(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def read_rows(path, columns=None):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader, None)

        if not header or len(set(header)) != len(header) or "" in header:
            raise ValueError(f"Invalid CSV header: {path}")

        if not REQUIRED.issubset(header):
            raise ValueError(f"Missing required columns: {path}")

        if columns is not None and set(header) != set(columns):
            raise ValueError(f"CSV columns do not match: {path}")

        order = [header.index(name) for name in (columns or header)]
        yield columns or header

        for row in reader:
            if len(row) != len(header):
                raise ValueError(
                    f"Malformed CSV row at line {reader.line_num}: {path}"
                )

            for name in (
                "event_id", "timestamp", "user_id",
                "session_id", "event_type",
            ):
                if not row[header.index(name)].strip():
                    raise ValueError(
                        f"Empty {name} at line {reader.line_num}: {path}"
                    )

            event_type = row[header.index("event_type")]
            product_id = row[header.index("product_id")]
            if event_type != "search" and not product_id.strip():
                raise ValueError(
                    f"Empty product_id at line {reader.line_num}: {path}"
                )

            yield [row[index] for index in order]


def row_digest(row):
    text = json.dumps(row, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).digest()


def merge_logs(source, target):
    source = Path(source).resolve()
    target = Path(target).resolve()
    original = (ROOT / "data/behavior_logs.csv").resolve()

    if source == target or target == original:
        raise ValueError(
            "Source and target must differ; the original log is protected"
        )

    if not source.is_file() or not target.is_file():
        raise FileNotFoundError(
            "Source and initialized CT log must both exist"
        )

    with FileLock(str(target) + ".ingest.lock", timeout=0):
        source_before = fingerprint(source)
        target_before = fingerprint(target)

        with TemporaryDirectory(
            prefix=".ct_ingest_", dir=target.parent
        ) as directory:
            candidate = Path(directory) / "merged.csv"
            database = Path(directory) / "seen.sqlite"
            added = skipped = existing = 0

            with closing(sqlite3.connect(database)) as db:
                db.execute(
                    "CREATE TABLE events "
                    "(id TEXT PRIMARY KEY, digest BLOB NOT NULL) "
                    "WITHOUT ROWID"
                )

                with candidate.open(
                    "w", encoding="utf-8", newline=""
                ) as output:
                    writer = csv.writer(output)

                    with closing(read_rows(target)) as rows:
                        columns = next(rows)
                        id_index = columns.index("event_id")
                        writer.writerow(columns)

                        for row in rows:
                            event_id = row[id_index]
                            digest = row_digest(row)

                            try:
                                db.execute(
                                    "INSERT INTO events VALUES (?, ?)",
                                    (event_id, digest),
                                )
                            except sqlite3.IntegrityError as exc:
                                raise ValueError(
                                    "Duplicate ID in existing CT log: "
                                    f"{event_id}"
                                ) from exc

                            writer.writerow(row)
                            existing += 1

                    with closing(read_rows(source, columns)) as rows:
                        next(rows)

                        for row in rows:
                            event_id = row[id_index]
                            digest = row_digest(row)
                            found = db.execute(
                                "SELECT digest FROM events WHERE id = ?",
                                (event_id,),
                            ).fetchone()

                            if found is not None:
                                if found[0] != digest:
                                    raise ValueError(
                                        f"Conflicting event_id: {event_id}"
                                    )
                                skipped += 1
                                continue

                            db.execute(
                                "INSERT INTO events VALUES (?, ?)",
                                (event_id, digest),
                            )
                            writer.writerow(row)
                            added += 1

                db.commit()

            if (
                fingerprint(source) != source_before
                or fingerprint(target) != target_before
            ):
                raise RuntimeError(
                    "Input changed during ingestion; CT log preserved. "
                    "Retry after the writer stops."
                )

            if added:
                candidate.replace(target)

        return {
            "incoming_rows": added + skipped,
            "added": added,
            "skipped": skipped,
            "total": existing + added,
            "output": str(target),
        }


if __name__ == "__main__":
    result = merge_logs(
        ROOT / "data/simulated_logs.csv",
        ROOT / "data/ct_training_logs.csv",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))