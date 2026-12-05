"""행동 로그 시계열: 학습 로그(일별)와 시뮬레이터 실시간 로그(분별)를 대시보드에 그린다.

- 학습 로그: config/retrieval_ranking.yaml 의 data.events_path (시뮬레이터로 만든 100만 건, 2025-01~03)
- 실시간 로그: config/simulator.yaml 의 data.log_path (docker compose 의 simulator 가 계속 추가)

실시간 영역은 st.fragment(run_every=...) 로 몇 초마다 그 부분만 다시 그린다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[2]
EVENT_ORDER = ["search", "view", "cart", "purchase"]
LIVE_REFRESH_SECONDS = 5
LIVE_WINDOW_MINUTES = 30


def _config_path(config_file: str, key: str) -> Path:
    """config/<file>.yaml 의 data.<key> 경로 (프로젝트 루트 기준)."""
    with (ROOT / "config" / config_file).open(encoding="utf-8") as f:
        value = yaml.safe_load(f)["data"][key]
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def daily_event_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """timestamp, event_type 열 → 날짜 × 이벤트 유형별 건수 (없는 칸은 0)."""
    days = pd.to_datetime(frame["timestamp"]).dt.floor("D")
    table = frame.groupby([days, "event_type"]).size().unstack(fill_value=0)
    table.index.name = "날짜"
    return table.reindex(columns=[c for c in EVENT_ORDER if c in table.columns])


def minute_event_counts(frame: pd.DataFrame, window_minutes: int) -> pd.DataFrame:
    """가장 최근 이벤트 기준 window_minutes 분 동안의 분 × 이벤트 유형별 건수 (빈 분은 0)."""
    times = pd.to_datetime(frame["timestamp"])
    end = times.max().floor("min")
    start = end - pd.Timedelta(minutes=window_minutes - 1)
    recent = frame[times >= start]
    minutes = pd.to_datetime(recent["timestamp"]).dt.floor("min")
    table = recent.groupby([minutes, "event_type"]).size().unstack(fill_value=0)
    table = table.reindex(pd.date_range(start, end, freq="min"), fill_value=0)
    table.index.name = "시각(분)"
    return table.reindex(columns=[c for c in EVENT_ORDER if c in table.columns], fill_value=0)


@st.cache_data(show_spinner="학습 로그 100만 건 집계 중…")
def _load_training_daily(path: str, mtime: float) -> tuple[pd.DataFrame, int]:
    frame = pd.read_csv(path, usecols=["timestamp", "event_type"])
    return daily_event_counts(frame), len(frame)


def _render_training(path: Path) -> None:
    st.markdown("#### 학습 로그 · 일별 이벤트 수")
    if not path.is_file():
        st.info(f"학습 로그 파일이 없습니다: {path.relative_to(ROOT)}")
        return
    daily, total = _load_training_daily(str(path), path.stat().st_mtime)
    first, last = daily.index.min().date(), daily.index.max().date()
    st.caption(f"{total:,}건 · {first} ~ {last} ({len(daily)}일) · 시간순 8/1/1로 train/valid/test 분할")
    st.line_chart(daily)


@st.fragment(run_every=LIVE_REFRESH_SECONDS)
def _render_live(path: Path) -> None:
    st.markdown(f"#### 실시간 시뮬레이터 로그 · {LIVE_REFRESH_SECONDS}초마다 자동 갱신")
    if not path.is_file():
        st.info("실시간 로그가 아직 없습니다. docker compose up 으로 simulator 를 실행하면 쌓이기 시작합니다.")
        return
    frame = pd.read_csv(path)
    if frame.empty:
        st.info("시뮬레이터가 아직 로그를 쓰지 않았습니다.")
        return
    per_minute = minute_event_counts(frame, LIVE_WINDOW_MINUTES)
    last_minute = int(per_minute.iloc[-1].sum())
    a, b, c = st.columns(3)
    a.metric("누적 이벤트", f"{len(frame):,}건")
    b.metric("최근 1분", f"{last_minute:,}건")
    c.metric("가상 사용자", f"{frame['user_id'].nunique():,}명")
    st.line_chart(per_minute)
    st.caption(f"최근 {LIVE_WINDOW_MINUTES}분, 분 단위 이벤트 수. 가장 최근 이벤트 10건:")
    columns = ["timestamp", "user_id", "event_type", "product_id", "persona", "category_small"]
    st.dataframe(frame[[c for c in columns if c in frame.columns]].tail(10).iloc[::-1],
                 hide_index=True, width="stretch")


def render_log_timeseries() -> None:
    """대시보드 '세션 로그' 탭 아래에 붙는 시계열 영역."""
    st.divider()
    st.subheader("행동 로그 시계열")
    try:
        training_path = _config_path("retrieval_ranking.yaml", "events_path")
        live_path = _config_path("simulator.yaml", "log_path")
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        st.error(f"로그 경로 설정을 읽을 수 없습니다: {exc}")
        return
    _render_training(training_path)
    _render_live(live_path)
