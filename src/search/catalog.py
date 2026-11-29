"""Join the product metadata, synthetic prices, and local image files.

The simulator's product features cover only its eligible adult products.  The
search catalog uses the intersection of all three inputs so every indexed
product has an image and the required API price field.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CatalogItem:
    product_id: str
    name: str
    price: int
    image_path: Path
    category_small: str
    color: str
    pattern: str
    description: str

    @property
    def search_text(self) -> str:
        return " ".join(
            part for part in (
                self.name,
                self.category_small,
                self.color,
                self.pattern,
                self.description,
            ) if part
        )


@dataclass(frozen=True, slots=True)
class CatalogStats:
    product_rows: int
    feature_rows: int
    missing_features: int
    missing_images: int
    included: int


def image_path_for(image_root: Path, image_filename: str) -> Path:
    """H&M images are stored under the first three filename characters."""
    filename = Path(image_filename).name
    if len(filename) < 4 or filename != image_filename:
        raise ValueError(f"Invalid image filename: {image_filename!r}")
    return image_root / filename[:3] / filename


def load_catalog(
    products_csv: Path,
    features_csv: Path,
    image_root: Path,
    *,
    limit: int | None = None,
) -> tuple[list[CatalogItem], CatalogStats]:
    """Load only products with a price and an existing local image.

    ``limit`` is for a reproducible smoke run; it selects the first usable
    products in the source CSV order.  Full runs leave it unset.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")

    features: dict[str, int] = {}
    feature_rows = 0
    with features_csv.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            feature_rows += 1
            product_id = row["article_id"]
            if product_id in features:
                raise ValueError(f"Duplicate feature ID: {product_id}")
            features[product_id] = int(row["price"])

    products: list[CatalogItem] = []
    product_rows = missing_features = missing_images = 0
    seen_ids: set[str] = set()
    with products_csv.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            product_rows += 1
            product_id = row["article_id"]
            if product_id in seen_ids:
                raise ValueError(f"Duplicate product ID: {product_id}")
            seen_ids.add(product_id)
            price = features.get(product_id)
            if price is None:
                missing_features += 1
                continue
            path = image_path_for(image_root, row["image_filename"])
            if not path.is_file():
                missing_images += 1
                continue
            if limit is None or len(products) < limit:
                products.append(CatalogItem(
                    product_id=product_id,
                    name=row["product_name"],
                    price=price,
                    image_path=path,
                    category_small=row["category_small"],
                    color=row["color"],
                    pattern=row["graphical_appearance"],
                    description=row["detail_desc"],
                ))

    return products, CatalogStats(
        product_rows=product_rows,
        feature_rows=feature_rows,
        missing_features=missing_features,
        missing_images=missing_images,
        included=len(products),
    )
