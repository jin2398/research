"""Optional HTTP integration: team API schema must be confirmed before production use."""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit

import requests


def get_api_base() -> str:
    base = os.getenv('CODISAY_API_BASE_URL', 'http://127.0.0.1:8000').strip().rstrip('/')
    parts = urlsplit(base)
    return base if parts.scheme in ('http', 'https') and parts.netloc else ''


def get_public_api_base() -> str:
    base = os.getenv('CODISAY_PUBLIC_API_BASE_URL', 'http://127.0.0.1:8000').strip().rstrip('/')
    parts = urlsplit(base)
    if parts.scheme not in ('http', 'https') or not parts.netloc:
        raise ValueError('CODISAY_PUBLIC_API_BASE_URL must be an HTTP(S) URL')
    return base


def record_product_click(user_id: str, product_id: str, event_id: str, session_id: str) -> dict:
    try:
        response = requests.post(get_api_base() + '/api/events', json={
            'user_id': user_id, 'product_id': product_id, 'event_type': 'click',
            'event_id': event_id, 'session_id': session_id, 'source': 'ui',
        }, timeout=(3.05, 35))
        if response.status_code != 200:
            raise ValueError('클릭 반영을 완료하지 못했습니다. 같은 버튼으로 재시도하세요. ' + response.text[:500])
        return response.json()
    except requests.RequestException as exc:
        raise ValueError('연결 실패: 같은 버튼으로 재시도하면 중복 로그를 방지합니다.') from exc


def parse_results(data: Any) -> list[dict]:
    if isinstance(data, dict):
        data = next((data[key] for key in ('results', 'products', 'recommendations', 'items')
                     if isinstance(data.get(key), list)), None)
    if not isinstance(data, list):
        raise ValueError('API 응답에 results/products/recommendations/items 배열이 없습니다.')
    products=[]
    for obj in data[:100]:
        if not isinstance(obj, dict):
            continue
        identifier = str(obj.get('product_id', obj.get('id', ''))).strip()
        if not identifier:
            continue
        raw_price = obj.get('price')
        try: price = int(float(raw_price)) if raw_price is not None else None
        except (ValueError, TypeError): price = None
        products.append({'id':identifier, 'name':str(obj.get('name') or obj.get('title') or identifier),
                         'price':price, 'category':str(obj.get('category') or '기타'),
                         'style':str(obj.get('style') or ''), 'color':str(obj.get('color') or ''),
                         'image':None, 'badge':'API', 'rating':None,
                         'reason':str(obj.get('reason') or ''), 'tags':[]})
    return products


def search_api(query: str, mode: str = 'text', top_k: int = 20) -> list[dict]:
    base = get_api_base()
    if not base:
        raise ValueError('CODISAY_API_BASE_URL이 설정되지 않았습니다.')
    # Image multipart API contract is not available in the uploaded patch.
    if mode != 'text':
        raise ValueError('이미지·하이브리드 검색 API의 업로드 규격은 팀원과 확인 후 연결해야 합니다.')
    try:
        response = requests.post(f'{base}/api/search', json={'query_text':query,'top_k':top_k},timeout=8)
        response.raise_for_status()
        return parse_results(response.json())
    except (requests.RequestException, ValueError) as exc:
        raise ValueError(f'검색 API 요청 실패: {exc}') from exc


def recommendation_response(user_id: str, k: int = 20) -> dict:
    """대시보드에서 사용할 추천 API 전체 응답을 반환합니다."""
    import math

    user_id = user_id.strip()

    if not 1 <= len(user_id) <= 64:
        raise ValueError("user_id must contain 1 to 64 characters")

    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("k must be an integer from 1 to 100")

    base = get_api_base()
    if not base:
        raise ValueError("CODISAY_API_BASE_URL is not configured")

    try:
        response = requests.get(
            f"{base}/api/recommend",
            params={"user_id": user_id, "top_n": k},
            timeout=(3.05, 120),
        )
        response.raise_for_status()
        payload = response.json()

        if not isinstance(payload, dict):
            raise ValueError("Recommendation response must be an object")

        if payload.get("user_id") != user_id:
            raise ValueError("Response user_id does not match the request")

        items = payload.get("recommendations")
        if not isinstance(items, list):
            raise ValueError(
                "Response is missing the recommendations list"
            )

        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Each recommendation must be an object")

            product_id = item.get("product_id")
            if not isinstance(product_id, str) or not product_id.strip():
                raise ValueError("product_id must be a non-empty string")

            if not isinstance(item.get("is_exploration"), bool):
                raise ValueError("is_exploration must be boolean")

            if (
                not isinstance(item.get("reason"), str)
                or not item["reason"].strip()
            ):
                raise ValueError("Recommendation reason is missing")

            score = item.get("score")
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("Recommendation score must be finite")

        return payload

    except (requests.RequestException, ValueError) as exc:
        raise ValueError(f"Recommendation API failed: {exc}") from exc


def recommend_api(user_id: str, k: int = 20) -> list[dict]:
    """기존 상품 목록 형식을 사용하는 화면과의 호환성을 유지합니다."""
    return parse_results(recommendation_response(user_id, k))
