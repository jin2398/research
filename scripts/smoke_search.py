"""Verify all three search modes on a running team API."""

import argparse
import json
import mimetypes
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


MODES = {
    "text": "attribute_fusion_local",
    "image": "clip_image_shortlist_rerank",
    "hybrid": "clip_hybrid_explicit_conditions",
}


def request_json(url, body=None, content_type=None):
    headers = {"Content-Type": content_type} if content_type else {}
    request = Request(url, data=body, headers=headers)
    try:
        with urlopen(request, timeout=240) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {url}: {detail}") from exc


def multipart(image, fields):
    boundary = uuid4().hex
    chunks = []
    for name, value in fields.items():
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n'
            f"\r\n{value}\r\n".encode("utf-8")
        )
    mime = mimetypes.guess_type(image.name)[0] or "application/octet-stream"
    chunks.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="query{image.suffix.lower()}"\r\nContent-Type: {mime}\r\n\r\n'.encode("ascii")
    )
    chunks.extend((image.read_bytes(), f"\r\n--{boundary}--\r\n".encode("ascii")))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def verify(mode, response, top_k):
    if response.get("search_type") != mode or response.get("method") != MODES[mode]:
        raise RuntimeError(f"{mode}: unexpected mode or ranking method: {response}")
    results = response["results"]
    if response["total_count"] != len(results) or not 1 <= len(results) <= top_k:
        raise RuntimeError(f"{mode}: invalid result count")
    if not isinstance(response.get("latency_ms"), (int, float)) or response["latency_ms"] < 0:
        raise RuntimeError(f"{mode}: invalid latency_ms")
    for item in results:
        if not {"product_id", "name", "score", "price"} <= item.keys():
            raise RuntimeError(f"{mode}: missing item fields: {item}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"image file not found: {args.image}")

    endpoint = args.base_url.rstrip("/") + "/api/search"
    status = request_json(endpoint + "/status")
    if not status.get("index_ready") or status.get("indexed_products") != 70_521:
        raise RuntimeError(f"Expected the 70,521-product search index: {status}")
    print("index: 70,521 products")

    query, top_k = "검정 후드티", 3
    for mode in MODES:
        fields = {"mode": mode, "top_k": top_k}
        if mode != "image":
            fields["query_text"] = query
        if mode == "text":
            body = json.dumps(fields).encode("utf-8")
            content_type = "application/json"
        else:
            body, content_type = multipart(args.image, fields)
        started = time.perf_counter()
        response = request_json(endpoint, body, content_type)
        verify(mode, response, top_k)
        elapsed = (time.perf_counter() - started) * 1000
        print(f"{mode}: HTTP 200, {response['method']}, "
              f"{response['total_count']} results, {elapsed:.1f} ms (single request)")


if __name__ == "__main__":
    main()
