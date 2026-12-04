"""추천 순서를 유지하면서 화면용 상품 정보를 연결합니다."""
import csv
import math
from pathlib import Path

import yaml


def _read_selected(path, id_column, wanted, required):
    selected = {}

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = ({id_column} | set(required)) - fields

        if missing:
            raise ValueError(
                f"Missing columns in {path}: {sorted(missing)}"
            )

        for row in reader:
            product_id = (row.get(id_column) or "").strip()

            if product_id not in wanted:
                continue

            if None in row or any(
                value is None for value in row.values()
            ):
                raise ValueError(
                    f"Malformed product row: {product_id} in {path}"
                )

            if product_id in selected:
                raise ValueError(
                    f"Duplicate product ID: {product_id} in {path}"
                )

            selected[product_id] = row

    return selected


def _price(value):
    try:
        number = float(
            str(value or "").replace(",", "").strip()
        )
    except (ValueError, TypeError, OverflowError):
        return None

    return number if math.isfinite(number) and number >= 0 else None


def enrich_recommendations(recommendations, root):
    if not isinstance(recommendations, list):
        raise ValueError("recommendations must be a list")

    wanted = set()

    for item in recommendations:
        if not isinstance(item, dict):
            raise ValueError("Each recommendation must be an object")

        product_id = item.get("product_id")

        if not isinstance(product_id, str) or not product_id.strip():
            raise ValueError("product_id must be a non-empty string")

        wanted.add(product_id.strip())

    if not wanted:
        return []

    root = Path(root).resolve()
    config = yaml.safe_load(
        (root / "config/retrieval_ranking.yaml").read_text(
            encoding="utf-8-sig"
        )
    )
    id_column = config["columns"]["item_id"]

    features = _read_selected(
        root / config["data"]["catalog_path"],
        id_column,
        wanted,
        {"price"},
    )
    details = _read_selected(
        root / config["data"]["products_path"],
        id_column,
        wanted,
        {"product_name", "category_small"},
    )

    enriched = []

    for item in recommendations:
        product_id = item["product_id"].strip()
        feature = features.get(product_id, {})
        detail = details.get(product_id, {})

        enriched.append({
            **item,
            "name": (
                (detail.get("product_name") or "").strip()
                or product_id
            ),
            "price": _price(feature.get("price")),
            "price_source": feature.get("price_source") or "unknown",
            "category": detail.get("category_small") or "unknown",
            "image_filename": detail.get("image_filename") or "",
            "metadata_missing": not (feature and detail),
        })

    return enriched