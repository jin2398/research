"""RE:SEARCH local API bridge for the team-provided CLIP HNSW index.

Launch from the project root: python -m uvicorn src.serving.search_bridge:app --port 8000
No index is rebuilt and no fabricated recommendation values are supplied.
"""
from __future__ import annotations
import asyncio
import json
import os
import re
import threading
from contextlib import asynccontextmanager
from time import perf_counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.search.uploads import SearchUploadPhoto

ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = ROOT / 'artifacts' / 'search' / 'clip_hnsw_full'
REQUIRED_INDEX_FILES = ('manifest.json', 'products.jsonl', 'products.index')
MODEL_CONFIG = ROOT / 'config' / 'search_full.yaml'
MAX_IMAGE_BYTES = 10 * 1024 * 1024

@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.getenv("PRELOAD_MODELS", "0") == "1":
        prepare_search()
    yield


app = FastAPI(title='RE:SEARCH 검색 브리지', version='1.0', lifespan=lifespan)
# localhost-only development API, supports opaque-origin Streamlit iframes.
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['GET','POST'], allow_headers=['*'])
_lock = threading.RLock()
_engine: Any = None
_bm25: Any = None
_attribute_matcher: Any = None
_catalog: Any = None
_text_runtime: Any = None
_lookup: dict[str, Any] | None = None
_frozen_image_runtime: Any = None


class TextSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    top_k: int = Field(default=20, ge=1, le=50)
    mode: str = Field(default='text')


def index_status() -> dict[str, Any]:
    missing = [name for name in REQUIRED_INDEX_FILES if not (INDEX_DIR / name).is_file()]
    manifest = None
    try:
        if (INDEX_DIR / 'manifest.json').is_file():
            manifest = json.loads((INDEX_DIR / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        missing.append('manifest.json (형식 오류)')
    files_present = not missing
    if files_present and manifest:
        if manifest.get('model_name') != 'openai/clip-vit-base-patch32':
            missing.append('모델 이름 불일치')
        if manifest.get('dimension') != 512:
            missing.append('임베딩 차원 불일치')
    if not MODEL_CONFIG.is_file():
        missing.append('config/search_full.yaml')
    for src in ('clip_faiss.py','query_text.py','text_fusion.py'):
        if not (ROOT / 'src' / 'search' / src).is_file():
            missing.append('src/search/' + src)
    return {'index_ready': not missing,
            'model_loaded': _engine is not None,
            'indexed_products': manifest.get('indexed_products') if manifest else None,
            'missing': sorted(set(missing)),
            'note': ('모델은 첫 검색 때 로드됩니다. 최초 실행 시 모델 가중치 다운로드가 필요할 수 있습니다.'
                     if not missing else '두 ZIP의 파일을 README_SEARCH_SETUP.md 안내 경로로 넣어주세요.')}


@app.get('/api/search/status')
def status() -> dict[str, Any]:
    return index_status()


def _get_engine() -> Any:
    global _engine
    if _engine is not None: return _engine
    with _lock:
        if _engine is not None: return _engine
        missing = index_status()['missing']
        if missing: raise HTTPException(503, '검색 파일 누락/설정 오류: '+', '.join(missing))
        try:
            from src.search.clip_faiss import ClipFaissSearch, SearchConfig
            cfg = SearchConfig.from_yaml(MODEL_CONFIG)
            # User-supplied index was built with exactly this checkpoint.
            if (offline := os.getenv('SEARCH_OFFLINE_ONLY')) is not None:
                cfg = replace(cfg, model_local_files_only=offline == '1')
            if cfg.model_name != 'openai/clip-vit-base-patch32':
                raise ValueError('인덱스는 openai/clip-vit-base-patch32 모델과만 호환됩니다.')
            _engine = ClipFaissSearch(cfg, enable_color_rerank=os.getenv("SEARCH_IMAGE_COLOR_RERANK", "1") == "1")
        except Exception as exc:
            # No silent demo fallback when real index search fails.
            raise HTTPException(503, f'CLIP 검색 모델을 로드할 수 없습니다: {exc}') from exc
        return _engine


def _ensure_rankers(engine: Any) -> tuple[Any, Any, Any]:
    global _bm25, _attribute_matcher, _catalog, _text_runtime
    with _lock:
        if _text_runtime is None or _text_runtime.engine is not engine:
            from src.search.runtime import TextSearchRuntime
            _text_runtime = TextSearchRuntime(engine)
            _bm25 = _text_runtime.bm25
            _catalog = _text_runtime.catalog
            _attribute_matcher = _text_runtime.attributes
    return _bm25, _attribute_matcher, _catalog


def _to_product(row: dict[str, Any], score: float | None = None) -> dict[str, Any]:
    pid = str(row['product_id'])
    origin = os.getenv('SEARCH_PUBLIC_ORIGIN', 'http://127.0.0.1:8000').rstrip('/')
    return {'product_id': pid, 'id': pid, 'name': str(row.get('name') or pid),
            'price': row.get('price'), 'category': row.get('category_small') or '기타',
            'category_small': row.get('category_small') or '',
            'color': row.get('color') or '', 'pattern': row.get('pattern') or '',
            'score': round(float(score),5) if score is not None else None,
            'image_url': f'{origin}/api/search/images/{pid}',
            'badge': 'CLIP 검색', 'rating': None}


def _get_frozen_image_runtime(engine):
    global _frozen_image_runtime
    with _lock:
        if _frozen_image_runtime is None or _frozen_image_runtime.engine is not engine:
            from src.search.frozen_image_runtime import FrozenImageRuntime
            _frozen_image_runtime = FrozenImageRuntime(engine)
    return _frozen_image_runtime


def execute_search(query: str = '', image: Path | Image.Image | SearchUploadPhoto | None = None,
                   top_k: int = 20) -> dict[str, Any]:
    global _lookup
    engine = _get_engine()
    started = perf_counter()
    if _lookup is None:
        with _lock:
            if _lookup is None:
                _lookup = {str(item['product_id']): item for item in engine.products}
    by_id = _lookup
    query = query.strip()
    if not query and image is None: raise HTTPException(422, '검색어 또는 이미지가 필요합니다.')
    try:
        diagnostics = {}
        # Offline evaluation and serving call the same metadata-based ranker.
        if query and image is None:
            _ensure_rankers(engine)
            ordered = _text_runtime.rank(query, top_k=top_k)
            products = [_to_product(by_id[pid], score) for pid, score in ordered if pid in by_id]
            method = 'attribute_fusion_local'
        elif query and image is not None:
            _ensure_rankers(engine)
            ordered = _text_runtime.rank_hybrid(query, image, top_k)
            products = [_to_product(by_id[pid], score) for pid, score in ordered]
            method = 'clip_hybrid_explicit_conditions'
        elif os.getenv('SEARCH_IMAGE_RANKER') == 'frozen_reference':
            from src.search.frozen_image_runtime import METHOD
            trace_candidates = os.getenv('SEARCH_FROZEN_TRACE_POOL') == '1'
            ranked, stages, work = _get_frozen_image_runtime(engine).search(image, top_k, trace_candidates=trace_candidates)
            products = [_to_product(by_id[pid], score) for pid, score in ranked]
            method = METHOD
            pool = work.pop('candidate_pool', None)
            diagnostics = {'ranking_stages_ms': stages, 'ranking_work': work}
            if pool is not None:
                diagnostics['ranking_candidate_pool'] = pool
        else:
            raw = engine.search(query_text=query or None,
                                query_image_path=image,top_k=top_k)
            products = [_to_product(by_id[str(item['product_id'])], item['score'])
                        for item in raw['results'] if str(item['product_id']) in by_id]
            method = raw.get('image_ranking_method') or (
                'clip_image_color_rerank' if raw.get('image_color_reranked') else 'clip_image')
        return {'search_type': 'hybrid' if query and image else ('image' if image else 'text'),
                'method': method,'total_count':len(products),
                'indexed_products': len(engine.products), 'results':products,
                'latency_ms':round((perf_counter() - started) * 1000, 3),
                'notice':'실제 인덱스 검색 결과입니다. 상품 이미지는 별도 이미지 폴더가 필요합니다.'} | diagnostics
    except HTTPException: raise
    except FileNotFoundError as exc:
        missing = Path(exc.filename).name if exc.filename else '알 수 없는 파일'
        raise HTTPException(503, f'검색 모델 또는 상품 사진 파일이 없습니다: {missing}') from exc
    except Exception as exc:
        raise HTTPException(500, f'검색 처리 중 오류: {exc}') from exc


def prepare_search():
    engine = _get_engine()
    _ensure_rankers(engine)
    execute_search(query="warm up", top_k=10)
    with Image.new("RGB", (256, 256), (32, 48, 64)) as probe:
        execute_search(image=probe, top_k=10)
        execute_search(query="black", image=probe, top_k=10)
    return engine


async def run_uploaded_search(request: Request, query, payload, top_k, decode):
    state = request.app.state
    if not hasattr(state, "search_workers"):
        workers = int(os.getenv("SEARCH_REQUEST_WORKERS", "1"))
        if workers < 1:
            raise ValueError("SEARCH_REQUEST_WORKERS must be positive")
        state.search_workers = asyncio.Semaphore(workers)

    def run():
        cache = getattr(state, "search_upload_cache", None)
        key = None
        staging_image = not query and os.getenv('SEARCH_IMAGE_RANKER') == 'frozen_reference'
        if payload and cache is not None and len(payload) <= MAX_IMAGE_BYTES and not staging_image:
            key, image = cache.prepare(payload, decode, needs_color=not query)
        else:
            image = decode(payload) if payload else None
        try:
            result = execute_search(query=query, image=image, top_k=top_k)
            if key is not None:
                cache.store(key, image)
            return result
        finally:
            if image is not None:
                image.close()

    async with state.search_workers:
        return await run_in_threadpool(run)


@app.post('/api/search')
async def search(request: Request) -> dict[str, Any]:
    content_type=request.headers.get('content-type','').lower()
    if 'multipart/form-data' in content_type or 'application/x-www-form-urlencoded' in content_type:
        form=await request.form()
        mode=str(form.get('mode') or 'image')
        q=str(form.get('query') or '').strip()
        try: top_k=int(form.get('top_k') or 20)
        except ValueError: raise HTTPException(422,'top_k는 정수여야 합니다.')
        if not 1<=top_k<=50:raise HTTPException(422,'top_k는 1~50 사이여야 합니다.')
        file=form.get('file')
        if not file or not hasattr(file, 'read'):
            raise HTTPException(422,'이미지 검색에는 file 필드가 필요합니다.')
        if mode == 'hybrid' and not q:raise HTTPException(422,'하이브리드 모드에는 검색어도 필요합니다.')
        payload=await file.read(MAX_IMAGE_BYTES+1)
        if len(payload)>MAX_IMAGE_BYTES:raise HTTPException(413,'이미지는 10MB 이하여야 합니다.')
        from src.search.uploads import decode_image_upload
        try:
            return await run_uploaded_search(request, q if mode == 'hybrid' else '', payload, top_k,
                                             lambda data: decode_image_upload(data, MAX_IMAGE_BYTES))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    try:
        body=TextSearchRequest.model_validate(await request.json())
    except Exception as exc:
        raise HTTPException(422, '검색 JSON은 query, mode, top_k 형식을 사용해야 합니다.') from exc
    if body.mode != 'text':raise HTTPException(422,'이미지 검색은 multipart/form-data로 요청하세요.')
    return await run_uploaded_search(request, body.query, None, body.top_k, None)


@app.get('/api/search/images/{product_id}')
def product_image(product_id: str) -> Any:
    if not re.fullmatch(r'[0-9A-Za-z_-]{1,40}',product_id):
        raise HTTPException(400,'올바르지 않은 상품 ID')
    from src.search.clip_faiss import SearchConfig

    root = SearchConfig.from_yaml(MODEL_CONFIG).image_root
    if not root.is_absolute():
        root = ROOT / root
    if not root.is_dir() and not os.getenv('SEARCH_IMAGE_ROOT'):
        root = ROOT / 'data' / 'product_images'
    for ext in ('.jpg','.jpeg','.png','.webp'):
        filename = product_id + ext
        for folder in (root, root / product_id[:3]):
            path = folder / filename
            if path.is_file():
                return FileResponse(path)
    return FileResponse(ROOT/'src'/'dashboard'/'assets'/'no_image.jpg',media_type='image/jpeg')
