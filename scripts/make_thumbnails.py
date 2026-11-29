"""시연용 상품 썸네일 만들기: 원본 상품 사진을 작게 줄여 data/product_images/ 에 저장한다.

원본 H&M 사진 폴더는 수십 GB라 그대로 공유하기 어렵다. 검색·추천 화면의 카드에는
작은 사진이면 충분하므로, 서비스에 쓰는 상품(검색 인덱스 + 추천 카탈로그)만 골라
긴 변 256px JPEG로 줄인다. 약 7만 장, 1~1.5GB 정도가 된다.

출력 구조는 API(src/serving/search_bridge.py product_image)가 찾는 구조와 같다.
    data/product_images/010/0108775015.jpg

사용 예 (원본 사진을 가진 PC에서):
    python scripts/make_thumbnails.py --src "D:\\research_image\\images"
    python scripts/make_thumbnails.py --src ~/hm/images --size 256 --quality 80 --workers 8

만든 폴더(data/product_images)를 압축해 공유하고, 받는 쪽은 같은 위치에 풀면 된다.
Docker는 data/ 를 볼륨으로 연결하므로 재빌드 없이 새로고침만 하면 사진이 나온다.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ID_SOURCES = (
    ROOT / "artifacts/search/clip_hnsw_full/products.jsonl",   # 검색 인덱스 상품
    ROOT / "data/product_features.csv",                        # 추천 카탈로그 상품
)
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def load_product_ids(sources: tuple[Path, ...]) -> list[str]:
    """검색 인덱스(jsonl의 product_id)와 추천 카탈로그(csv의 article_id)의 상품 ID 합집합."""
    ids: set[str] = set()
    for path in sources:
        if not path.is_file():
            print(f"[thumbnails] 상품 목록 없음, 건너뜀: {path}", file=sys.stderr)
            continue
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as f:
                ids.update(json.loads(line)["product_id"] for line in f if line.strip())
        else:
            with path.open(encoding="utf-8-sig", newline="") as f:
                ids.update(row["article_id"] for row in csv.DictReader(f))
    return sorted(ids)


def find_source(src: Path, product_id: str) -> Path | None:
    """원본 사진 위치: src/010/0108775015.jpg (H&M 구조) 또는 src/0108775015.jpg."""
    for folder in (src / product_id[:3], src):
        for ext in EXTENSIONS:
            path = folder / f"{product_id}{ext}"
            if path.is_file():
                return path
    return None


def make_one(args: tuple[str, str, str, int, int]) -> tuple[str, int]:
    """썸네일 1장 생성. 반환: (상태, 바이트 수). 상태 = made | skipped | missing | error."""
    product_id, src, out, size, quality = args
    target = Path(out) / product_id[:3] / f"{product_id}.jpg"
    if target.is_file():
        return "skipped", target.stat().st_size
    source = find_source(Path(src), product_id)
    if source is None:
        return "missing", 0
    try:
        with Image.open(source) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((size, size))
            target.parent.mkdir(parents=True, exist_ok=True)
            im.save(target, "JPEG", quality=quality, optimize=True)
        return "made", target.stat().st_size
    except (OSError, ValueError) as exc:
        print(f"[thumbnails] 실패 {source}: {exc}", file=sys.stderr)
        return "error", 0


def main() -> int:
    parser = argparse.ArgumentParser(description="시연용 상품 썸네일 생성")
    parser.add_argument("--src", required=True, type=Path, help="원본 상품 사진 폴더 (예: .../images)")
    parser.add_argument("--out", type=Path, default=ROOT / "data/product_images", help="출력 폴더")
    parser.add_argument("--size", type=int, default=256, help="긴 변 픽셀 (기본 256)")
    parser.add_argument("--quality", type=int, default=80, help="JPEG 품질 1~95 (기본 80)")
    parser.add_argument("--workers", type=int, default=4, help="동시 처리 수 (기본 4)")
    parser.add_argument("--limit", type=int, default=0, help="앞에서 N개만 (시험용, 0 = 전체)")
    args = parser.parse_args()

    src = args.src.expanduser()
    if not src.is_dir():
        print(f"원본 폴더가 없습니다: {src}", file=sys.stderr)
        return 1
    ids = load_product_ids(DEFAULT_ID_SOURCES)
    if args.limit:
        ids = ids[: args.limit]
    print(f"[thumbnails] 상품 {len(ids):,}개 → {args.out} (긴 변 {args.size}px, 품질 {args.quality})")

    counts = {"made": 0, "skipped": 0, "missing": 0, "error": 0}
    total_bytes = 0
    jobs = [(pid, str(src), str(args.out), args.size, args.quality) for pid in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (status, nbytes) in enumerate(pool.map(make_one, jobs, chunksize=64), 1):
            counts[status] += 1
            total_bytes += nbytes
            if i % 5000 == 0:
                print(f"[thumbnails] {i:,}/{len(ids):,} 처리 · {total_bytes / 1e9:.2f} GB", flush=True)

    print(f"[thumbnails] 완료: 생성 {counts['made']:,} · 이미 있음 {counts['skipped']:,} · "
          f"원본 없음 {counts['missing']:,} · 실패 {counts['error']:,} · 합계 {total_bytes / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
