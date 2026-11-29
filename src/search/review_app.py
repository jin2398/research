"""Local review UI: streamlit run src/search/review_app.py"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.search.clip_faiss import SearchConfig
from src.search.review_dataset import query_hash, read_cases

FOLDER = ROOT / "data/search_eval/v2"


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(path: Path, data: list[dict], fields: list[str]) -> None:
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=fields)
    writer.writeheader()
    writer.writerows(data)
    temporary = path.with_suffix(".csv.tmp")
    temporary.write_text(text.getvalue(), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    st.set_page_config(page_title="검색 v2 자동평가", layout="wide")
    view = st.radio("평가 화면", ["자동평가 결과", "수동검토 (선택)"], horizontal=True)
    if view == "자동평가 결과":
        render_auto()
        return
    st.title("검색 v2 · 사람의 관련성 판정")
    st.caption("선택 기능입니다. 아래 기록은 자동평가의 정답이나 실제 검색 순위에 반영되지 않습니다.")
    if not (FOLDER / "candidate_runs.json").is_file():
        st.info("먼저 python -m scripts.prepare_search_v2를 실행하세요.")
        return
    cases = read_cases(FOLDER / "queries.jsonl")
    run = json.loads((FOLDER / "candidate_runs.json").read_text(encoding="utf-8"))
    catalog = json.loads((FOLDER / "catalog.json").read_text(encoding="utf-8"))
    config = SearchConfig.from_yaml(ROOT / "config/search_full.yaml")
    image_root = config.image_root if config.image_root.is_absolute() else ROOT / config.image_root
    reviewer = st.text_input("검토자 이름 또는 ID (1인 기록 가능)").strip()
    selected = st.selectbox("검토할 요청", range(len(cases)), format_func=lambda i:
                            f"{cases[i]['query_id']} · {cases[i]['mode']} · {cases[i]['query_text'] or '사진과 비슷한 상품'}")
    case = cases[selected]
    qid = case["query_id"]
    if case.get("image_filename"):
        st.image(str(image_root / case["image_filename"]), width=200, caption="검색 입력 사진: 같은 제품군은 후보에서 제외됨")
    st.subheader(case["query_text"] or "사진과 비슷한 상품을 찾아주세요")
    st.write("3: 핵심 요청에 매우 잘 맞음 · 2: 관련 있고 사용할 만함 · 1: 일부만 관련 · 0: 무관")
    st.caption("색상 일치만으로 정답을 확정하지 마세요. 요청 전체와 사진·설명을 함께 보고 판단하세요. 판단할 수 없으면 미판정으로 남기세요.")
    approvals = rows(FOLDER / "query_approvals.csv")
    if st.button("이 요청의 의도가 명확하고 평가 가능함을 확인", disabled=not reviewer):
        record = {"query_id": qid, "reviewer_id": reviewer, "query_sha256": query_hash(case)}
        approvals = [r for r in approvals if (r["query_id"], r["reviewer_id"]) != (qid, reviewer)] + [record]
        save(FOLDER / "query_approvals.csv", approvals, list(record))
        st.success("요청 확인을 저장했습니다. 요청을 수정해야 한다면 데이터 파일을 새 버전으로 만든 뒤 후보를 재생성하세요.")
    judgments = rows(FOLDER / "judgments.csv")
    existing = {r["product_id"]: r["grade"] for r in judgments if r["query_id"] == qid and r["reviewer_id"] == reviewer}
    options = ["미판정", "0", "1", "2", "3"]
    with st.form("grades"):
        selected_grades = {}
        columns = st.columns(3)
        for i, pid in enumerate(run["pools"][qid]):
            product = catalog[pid]
            with columns[i % 3]:
                image = image_root / pid[:3] / (pid + ".jpg")
                if image.is_file():
                    st.image(str(image), width=180)
                st.write(product["name"])
                st.caption(f"{pid} · {product['category_small']} · {product['color']} · {product['pattern']}")
                selected_grades[pid] = st.radio("관련성", options,
                    index=options.index(existing.get(pid, "미판정")), horizontal=True,
                    key=f"{reviewer}:{qid}:{pid}")
        if st.form_submit_button("내 판정 저장", disabled=not reviewer):
            records = [r for r in judgments if (r["query_id"], r["reviewer_id"]) != (qid, reviewer)]
            records += [{"query_id": qid, "product_id": pid, "reviewer_id": reviewer, "grade": grade}
                        for pid, grade in selected_grades.items() if grade != "미판정"]
            save(FOLDER / "judgments.csv", records, ["query_id", "product_id", "reviewer_id", "grade"])
            st.success("선택 검토 기록을 저장했습니다. 자동평가 결과에는 영향을 주지 않습니다.")
    st.caption("수동검토는 필수 절차가 아닙니다. 기본 평가 명령은 python -m scripts.prepare_search_v2 --evaluate 입니다.")


def render_auto() -> None:
    st.title("검색 v2 · 자동 속성 평가")
    st.info("사람의 판정 없이 카탈로그의 카테고리·색상·무늬 조건으로 채점합니다. 스타일·핏·분위기 만족도를 측정한 점수는 아닙니다.")
    candidates = [ROOT / "docs/search_v2_auto_latest.json", *sorted(
        (ROOT / "data/search_eval").glob("*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True),
        ROOT / "docs/search_v2_auto.json"]
    available = sorted([p for p in candidates if p.is_file()], key=lambda p: p.stat().st_mtime, reverse=True)
    if not available:
        st.write("자동 평가 실행 중이거나 결과가 아직 없습니다.")
        st.code("python -m scripts.prepare_search_v2 --evaluate")
        if st.button("결과 다시 읽기"):
            st.rerun()
        return
    path = st.selectbox("평가 보고서", available, format_func=lambda p: str(p.relative_to(ROOT)))
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("experimental_model_adopted") is False:
        st.warning("속성 보완 모델은 MRR이 떨어져 적용하지 않았습니다. clip_image_serving은 현재 방식, candidates300은 실험 비교용 기준선입니다.")
    st.caption(f"데이터: {report['dataset_version']} · 검색: {report['runtime_version']} · 이미지 실행기: {report.get('image_backend', 'torch')}")
    st.caption(f"{report['query_cases']}개 진단 요청 · {report['independent_intent_groups']}개 의도 그룹 · 원본 상품 사진 {report['catalog_photo_sources']}장")
    splits = sorted({r["split"] for r in report["groups"]}, key=lambda x: x != "test")
    split = st.selectbox("데이터 구분", splits)
    grouping = st.selectbox("결과 구분", ["mode", "variant"])
    table = [{"구분": row["group"], "검색 방식": row["method"],
              "요청 수": row["metrics"]["queries"], "정답 없는 요청": row["metrics"]["queries_without_relevant_catalog_items"],
              "MRR@10": round(row["metrics"]["mrr"], 4),
              "NDCG@10": round(row["metrics"]["ndcg_at_10"], 4),
              "Recall@10": round(row["metrics"]["recall_at_10"], 4)}
             for row in report["groups"] if row["split"] == split and row["grouping"] == grouping]
    st.dataframe(table, hide_index=True)
    if report.get("evaluation_scope") == "image":
        st.caption("사진마다 다른 제품군을 사용하고, 속성 모델 학습·검증·테스트도 제품군으로 분리했습니다. 기존 행동 로그의 시간 분할과는 별도입니다.")
    else:
        st.caption("같은 의도를 여러 문장으로 바꾼 요청은 서로 독립적이지 않습니다. 요청 수와 의도 그룹 수를 함께 보고하세요.")
    with st.expander("평가하지 않은 부분과 결과의 범위"):
        st.write("기존 자유 문장 초안의 오버핏·길이·출근룩·코디 어울림 등은 자동 점수에서 제외했습니다. 새 진단 요청은 확인 가능한 속성만 명시합니다.")
        st.write("이미지·하이브리드는 같은 제품군을 제외했습니다. 기존 상품 사진만 사용하므로 실제 사용자 촬영 사진에서의 성능은 별도입니다.")
        st.json(report["limitations"])
    st.download_button("자동평가 결과 JSON 받기", path.read_bytes(), file_name=path.name, mime="application/json")


if __name__ == "__main__":
    main()
