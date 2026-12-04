"""Render real recommendation responses with the storefront's visual style."""
from datetime import datetime
from html import escape
from pathlib import Path
from urllib.parse import quote, urlsplit

import streamlit as st
import yaml

from src.dashboard.api_adapter import get_public_api_base, recommendation_response, record_product_click
from uuid import uuid4
from src.dashboard.recommendation_catalog import enrich_recommendations

ROOT = Path(__file__).resolve().parents[2]
RESULT_KEY = "recommendation_view_result"
ERROR_KEY = "recommendation_view_error"
REASONS = {
    "ranking": "추천 순위 기반",
    "popular": "인기 상품 기반",
    "mab_exploration": "새로운 상품 탐색",
    "new_arrival": "신상품 노출",
    "trending": "최근 인기 급상승",
    "session_interest": "최근 관심사 기반",
    "diversity_fill": "다양한 카테고리 추천",
}

STYLE = """
<style>
:root { color-scheme: light; }
[data-testid="stAppViewContainer"], [data-testid="stHeader"] {
  background: #f8f6f4; color: #302b28;
}
[data-testid="stAppViewBlockContainer"] {
  max-width: 1320px; padding: 2rem 2rem 3rem;
}
.st-key-recommendation_page { color:#302b28; }
.st-key-recommendation_page h1,
.st-key-recommendation_page h2,
.st-key-recommendation_page h3 { color:#302b28; }
.st-key-recommendation_page [data-testid="stForm"] {
  background:#fff; border:1px solid #e7dfd8; border-radius:16px;
  padding:22px 24px;
}
.st-key-recommendation_page [data-testid="stTextInput"] input,
.st-key-recommendation_page [data-testid="stNumberInput"] input {
  color:#302b28; background:#fbfaf8; min-height:44px;
}
.st-key-recommendation_page [data-testid="stTextInput"] [data-baseweb="input"],
.st-key-recommendation_page [data-testid="stNumberInput"] [data-baseweb="input"] {
  border-color:#ded4cb; border-radius:9px; background:#fbfaf8;
}
.st-key-recommendation_page [data-testid="stWidgetLabel"] p {
  color:#51453c; font-size:14px;
}
.st-key-recommendation_page [data-testid="stFormSubmitButton"] button {
  background:#352e2b; color:#fff; border-color:#352e2b;
  min-height:46px; border-radius:9px; padding:10px 25px;
}
.st-key-recommendation_page [data-testid="stButton"] button {
  background:#fff; color:#51453c; border-color:#ded4cb; border-radius:9px;
}
.st-key-recommendation_page button:focus-visible {
  outline:3px solid #9b7d65; outline-offset:3px;
}
.st-key-recommendation_page [data-testid="stAlert"] { border-radius:10px; }
.st-key-recommendation_page [data-testid="stExpander"] {
  background:#fff; border:1px solid #e7dfd8; border-radius:12px;
}
.rec-hero, .rec-summary, .rec-results-heading, .rec-grid, .rec-empty {
  font-family:Arial,'Noto Sans KR','Apple SD Gothic Neo',sans-serif;
  color:#302b28; box-sizing:border-box; width:100%;
}
.rec-hero { background:linear-gradient(110deg,#eee5de,#f5f0eb);
  border:1px solid #e7dfd8; border-radius:16px; padding:26px 30px; margin:5px 0 8px; }
.rec-eyebrow { font-size:11px; font-weight:700; letter-spacing:1.6px; color:#806e60; }
.rec-hero h1 { font-size:32px; font-weight:800; letter-spacing:-1.2px; line-height:1.35; margin:12px 0 10px; padding:0; }
.rec-hero p { font-size:14px; color:#75685d; line-height:1.7; margin:0; }
.rec-summary { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
  gap:10px; font-size:13px; padding:8px 0; }
.rec-summary strong { font-size:15px; overflow-wrap:anywhere; }
.rec-summary time { color:#817366; font-size:12px; overflow-wrap:anywhere; }
.rec-user-type { border:1px solid #e1d6cb; border-radius:20px; padding:5px 10px;
  margin-left:8px; font-size:11px; display:inline-block; color:#76634f; }
.rec-results-heading { display:flex; flex-wrap:wrap; justify-content:space-between;
  align-items:baseline; gap:8px; padding:14px 0 4px; }
.rec-results-heading h2 { font-size:22px; font-weight:750; margin:0; padding:0; }
.rec-results-heading span { font-size:12px; color:#817366; }
.rec-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:18px; padding-bottom:12px; }
.rec-card { background:#fff; border:1px solid #e7dfd8; border-radius:13px; overflow:hidden;
  display:flex; flex-direction:column; min-width:0; }
.rec-photo { margin:9px 9px 0; border-radius:9px; overflow:hidden; position:relative; background:#eeeae6; }
.rec-photo img { display:block; width:100%; aspect-ratio:4/5; object-fit:cover; color:#766b63; font-size:12px; }
.rec-rank { position:absolute; top:9px; left:9px; display:grid; place-items:center;
  min-width:29px; height:29px; padding:0 7px; border-radius:50%; background:#fff; color:#53483e; font-size:12px; font-weight:700; }
.rec-card-body { padding:15px; display:flex; flex-direction:column; flex:1; }
.rec-category { font-size:11px; color:#85786e; margin:0 0 5px; overflow-wrap:anywhere; }
.rec-card h3 { font-size:15px; font-weight:700; line-height:1.5; margin:0 0 12px; padding:0;
  overflow-wrap:anywhere; min-height:45px; }
.rec-price { font-size:18px; font-weight:800; line-height:1.4; margin:0; }
.rec-price-note { font-size:11px; color:#85786e; margin:3px 0 16px; }
.rec-card-foot { margin-top:auto; padding-top:12px; border-top:1px solid #f0ebe5; }
.rec-reason { display:inline-block; background:#f0e9e1; color:#78634c; border-radius:20px;
  padding:5px 9px; font-size:11px; line-height:1.5; }
.rec-reason.explore { background:#ece7f5; color:#78628f; }
.rec-detail { font-size:11px; color:#85786e; line-height:1.6; margin:7px 0 0; overflow-wrap:anywhere; }
.rec-missing { font-size:12px; background:#fff7e8; color:#866129; padding:8px; border-radius:6px; margin-top:9px; }
.rec-empty { background:#fff; border:1px dashed #d8cabe; border-radius:14px; text-align:center; padding:44px 20px; }
.rec-empty h2 { font-size:20px; margin:0 0 10px; padding:0; }
.rec-empty p { font-size:14px; color:#817366; line-height:1.7; margin:0; }
@media(max-width:1100px) { .rec-grid { grid-template-columns:repeat(3,minmax(0,1fr)); } }
@media(max-width:800px) { .rec-grid { grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }
  [data-testid="stAppViewBlockContainer"] { padding:1.5rem 1rem 2rem; }
  .rec-hero { padding:22px; } .rec-hero h1 { font-size:27px; }
}
@media(max-width:480px) { .rec-grid { grid-template-columns:1fr; }
  .rec-card { max-width:360px; width:100%; margin:auto; }
  .rec-hero { padding:20px; } .rec-hero h1 { font-size:26px; }
  .st-key-recommendation_page [data-testid="stForm"] { padding:16px; }
  .rec-summary { align-items:flex-start; flex-direction:column; }
  .rec-results-heading h2 { font-size:20px; }
}
</style>
"""

def _text(value):
    return escape(str(value if value is not None else ""), quote=True)


def _product_grid(products, api_base, start=0):
    """Display the received order; never recalculate scores or recommendations."""
    if urlsplit(api_base).scheme not in ("http", "https"):
        raise ValueError("Recommendation image API must use HTTP or HTTPS")
    cards = []
    for index, product in enumerate(products, start):
        product_id = str(product["product_id"])
        image_url = (
            f"{api_base.rstrip('/')}/api/search/images/"
            f"{quote(product_id, safe='')}"
        )
        price = product["price"]
        price_text = "가격 미제공" if price is None else f"₩ {price:,.0f}"
        price_note = "" if price is None else (
            "시뮬레이션 가격" if product["price_source"] == "synthetic" else "참고 가격"
        )
        reason = REASONS.get(product["reason"], product["reason"])
        explore = product["is_exploration"]
        detail = '<p class="rec-detail">탐색 슬롯으로 선정된 상품입니다.</p>' if explore else ""
        missing = '<p class="rec-missing">일부 상품 정보를 찾지 못했습니다.</p>' if product["metadata_missing"] else ""
        cards.append(f"""<article class="rec-card" aria-label="{index + 1}번째 추천 상품">
<div class="rec-photo"><img src="{_text(image_url)}" alt="{_text(product['name'])}" loading="lazy"/>
<span class="rec-rank" aria-hidden="true">{index + 1}</span></div>
<div class="rec-card-body"><p class="rec-category">{_text(product['category'])}</p>
<h3>{_text(product['name'])}</h3><p class="rec-price">{_text(price_text)}</p>
<p class="rec-price-note">{price_note}</p><div class="rec-card-foot">
<span class="rec-reason{' explore' if explore else ''}">{_text(reason)}</span>{detail}
<p class="rec-detail">상품 ID · {_text(product_id)}</p>{missing}</div></div></article>""")
    return '<div class="rec-grid">' + "".join(cards) + '</div>'


def _render_results():
    error = st.session_state.get(ERROR_KEY)
    if error:
        st.error("추천을 불러오지 못했습니다. 입력값과 서버 상태를 확인한 뒤 위의 ‘추천 불러오기’를 다시 눌러 주세요.")
        with st.expander("오류 상세"):
            st.code(error, language="text")
        return

    saved = st.session_state.get(RESULT_KEY)
    if saved is None:
        st.html('<div class="rec-empty"><h2>나에게 맞는 상품을 찾아보세요</h2>'
                '<p>사용자 ID를 입력하고 추천 불러오기를 눌러 주세요.<br>'
                '첫 조회는 모델 준비로 시간이 걸릴 수 있어요.</p></div>')
        return

    payload = saved["payload"]
    products = saved["products"]
    cold_start = payload.get("cold_start")
    user_type = "신규 사용자" if cold_start is True else (
        "기존 사용자" if cold_start is False else "사용자 유형 미제공"
    )
    st.html(f'<div class="rec-summary"><div><strong>{_text(payload["user_id"])}</strong>'
            f'<span class="rec-user-type">{user_type}</span></div>'
            f'<time datetime="{_text(saved["checked_at"])}">조회 시각 · {_text(saved["checked_at"])}</time></div>')
    feature_store = payload.get("feature_store")
    if feature_store == "ok":
        st.success("이번 요청의 실시간 세션 저장소 연결이 정상입니다.")
    elif feature_store == "unavailable":
        st.warning("실시간 세션 저장소 연결에 실패했습니다. API가 반환한 대체 경로의 추천을 표시합니다.")
    else:
        st.info("이번 응답에는 실시간 세션 저장소 연결 상태가 제공되지 않았습니다.")
    if cold_start is True:
        st.info("신규 사용자용 추천 결과입니다.")

    st.html(f'<div class="rec-results-heading"><h2>추천 상품 {len(products)}개</h2>'
            '<span>추천 순서대로 모았어요</span></div>')
    if products:
        st.html('<style>.rec-grid:has(> .rec-card:only-child){grid-template-columns:1fr}</style>')
        session_id = st.session_state.setdefault('recommendation_event_session', 'WEB' + uuid4().hex)
        for offset in range(0, len(products), 3):
            columns = st.columns(3)
            for index, product in enumerate(products[offset:offset + 3], offset):
                with columns[index % 3]:
                    st.html(_product_grid([product], saved['api_base'], start=index))
                    key = 'interest_' + payload['user_id'] + '_' + product['product_id'] + '_' + str(index)
                    if st.button('이 상품에 관심 있어요', key=key, use_container_width=True):
                        pending = st.session_state.setdefault(key + '_pending', 'WEB' + uuid4().hex)
                        try:
                            record_product_click(payload['user_id'], product['product_id'], pending, session_id)
                        except ValueError as exc:
                            st.warning(str(exc))
                        else:
                            st.session_state.pop(key + '_pending', None)
                            st.success('관심 상품을 기록했어요. 추천 불러오기를 누르면 반영된 세션으로 조회합니다.')
        st.caption("상품 이미지가 준비되지 않은 경우 대체 이미지가 표시됩니다. 시뮬레이션 가격은 실제 판매 가격이 아닙니다.")
    else:
        st.info("API가 정상 응답했지만 추천 상품이 없습니다.")
    with st.expander("추천 응답 상세"):
        st.caption("점수는 구매 확률이 아닙니다. 처리 시간은 이번 한 요청의 값입니다.")
        st.json(payload)  

def render_recommendations():
    st.html(STYLE)
    with st.container(key="recommendation_page"):
        if st.button("← 쇼핑 화면으로", key="recommendation_back"):
            st.query_params.clear()
            st.rerun()
        st.html('<div class="rec-hero"><div class="rec-eyebrow">RE:SEARCH · PERSONAL PICKS</div>'
                '<h1>나를 위한 스타일 발견</h1><p>개인화 추천 · 사용자별 추천 상품과 추천 이유를 확인하세요.</p></div>')
        with st.form("recommendation_form"):
            left, right = st.columns([4, 1])
            with left:
                user_id = st.text_input("사용자 ID", value=str(st.query_params.get('user_id', ''))[:64], placeholder="예: U01825", max_chars=64,
                                        help="기존 사용자 ID 또는 신규 사용자용 테스트 ID를 입력하세요.")
            with right:
                count = st.number_input("추천 개수", min_value=1, max_value=20, value=3, step=1)
            submitted = st.form_submit_button("추천 불러오기")
        result_slot = st.empty()
        if submitted:
            st.session_state.pop(RESULT_KEY, None)
            st.session_state.pop(ERROR_KEY, None)
            result_slot.empty()
            try:
                with st.spinner("추천을 불러오는 중입니다. 첫 요청은 시간이 걸릴 수 있습니다."):
                    payload = recommendation_response(user_id, k=int(count))
                    products = enrich_recommendations(payload["recommendations"], ROOT)
                st.session_state[RESULT_KEY] = {
                    "payload": payload,
                    "products": products,
                    "api_base": get_public_api_base(),
                    "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                }
            except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as exc:
                st.session_state[ERROR_KEY] = str(exc)
        with result_slot.container():
            _render_results()
