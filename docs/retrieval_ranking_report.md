# Stage 1 Two-Tower + Stage 2 DeepFM 추천 모델 실험 리포트

기준일: 2026-12-04 (wide Two-Tower 적용 후 재측정) · 원자료: `docs/retrieval_ranking_eval.json` (지표·응답 시간·상한 분석·API 벤치마크), `artifacts/recommendation/retrieval_ranking/*_report.json`

> 2026-11-29 버전(Two-Tower v4, Recall@300 0.2315)의 리포트·평가 결과·모델은 레포 밖 `E:\codyssey\backup\retrieval_ranking_v1_20261204\`에 보관했다. 이번 변경 내용은 4-5절, 재현 확인 결과는 9절에 있다.

## 요약

| 지표 | 목표 | 결과 | 판정 | 베이스라인 대비 |
|---|---|---|---|---|
| Recall@300 (Two-Tower + FAISS HNSW) | ≥ 0.30 | **0.2775** | 미달 | 인기도 0.0758 대비 **+266%**, 이전 Two-Tower(v4) 0.2315 대비 +19.9% |
| 후보 300개 추출 p95 (User Tower + FAISS) | ≤ 100 ms | **2.88 ms** | 달성 | |
| Ranking AUC (DeepFM, CTR) | ≥ 0.70 | **0.7284** | 달성 | Two-Tower 점수 0.5587 대비 +30.4%, 인기도 0.6399 |
| HitRate@50 (Stage 1→2→3 전체) | ≥ 0.20 | **0.2972** | 달성 | 인기도 0.0995 대비 **+199%** |
| NDCG@50 (전체) | ≥ 0.08 | **0.0288** | 미달 | 인기도 0.0083 대비 +247% |
| Coverage (전체) | ≥ 0.20 | **0.2232** | 달성 | 인기도 0.0007 |
| 추천 API 전체 p95 (Stage 1+2+3, top 10) | ≤ 200 ms | **13.8 ms** | 달성 | |

- **이번 변경(4-5절):** Two-Tower에 wide 경로(사용자의 소분류·브랜드·버킷 비율 log × 상품 one-hot, 페르소나별 가중치)를 붙였다. 점수는 여전히 내적이라 상품 벡터를 오프라인에서 계산해 FAISS에 넣는 구조는 그대로다. Recall@300 0.2315 → 0.2775, 전체 HitRate@50 0.2763 → 0.2972, NDCG@50 0.0253 → 0.0288.
- **Coverage 유지(4-6절):** wide 후보는 사용자 취향에 더 집중돼 Coverage가 0.1982로 떨어졌다. Stage 2 후보에 넣는 최근 클릭 상품을 20 → 30개로 늘려 0.2232로 회복했다.
- **Recall@300 미달:** 0.30에는 0.0225 모자란다. 개선은 거의 전부 브랜드충성 페르소나(0.085 → 0.538)에서 나왔고, 나머지 페르소나는 같은 신호를 쓰는 규칙 점수보다 이미 높다(4-2절). 감점 완화·최근 이력 비율 추가·평가 시점 변경을 시도했지만 0.28 근처에서 멈췄다(4-5절).
- **AUC 0.7482 → 0.7284:** 후보가 좋아져 클릭할 상품과 아닌 상품을 가르기 어려워졌다(AUC는 각 모델이 낸 후보 안에서 잰다). Two-Tower 점수만 쓴 AUC가 0.6257 → 0.5587로 함께 내려간 것도 같은 이유다.

## 1. 파이프라인

```
사용자 이력(최근 30클릭) + 프로필(페르소나, 선호 카테고리, 장기 카테고리/브랜드/버킷 비율, 평균 가격)
        │  User Tower (PyTorch) → 64차원 단위벡터 + wide 147차원             ~2 ms
        ▼
FAISS HNSW (상품 70,831개 × 211차원, Item Tower로 오프라인 사전 계산) → 후보 300개
        + 최근 클릭 상품 중 후보에 없는 최대 30개 (재방문 신호)
        │  DeepFM (FM 1·2차 + DNN, CTR/CVR 두 헤드)                         ~2 ms
        ▼
Stage 2 출력 [(product_id, p_ctr)] ─→ Stage 3 Reranker                        ~7 ms
        ▼
recommendations[] + pipeline_latency + session_context
```

| 요구사항 | 구현 | 코드 |
|---|---|---|
| User Tower: 최근 행동 시퀀스 + 프로필 | 최근 30클릭의 상품 속성 임베딩 + 이벤트 유형(view/cart/purchase) 가중 평균(전체·최근 5개 두 가지), 페르소나·선호 카테고리 임베딩, 이력 길이, 장기 프로필 148차원. wide 경로: 프로필의 소분류·브랜드·버킷 비율 log × 페르소나별 가중치 | `two_tower.py` `UserTower` |
| Item Tower: 카테고리·속성·가격 | 대/중/소분류, 버킷, 브랜드, 상품군, 소재군, 색상, 신상/인기 플래그, 가격·할인·신선도·인기점수 구간 + 상품 ID 임베딩. wide 경로: 소분류·브랜드·버킷 one-hot | `two_tower.py` `ItemTower` |
| Item 임베딩 Offline 사전 계산 → FAISS | 학습 후 전 상품 벡터(211차원)를 `item_embeddings.npy`로 저장, 내적 기준 HNSW(M=32, efSearch=512) 인덱스 `items.index` | `two_tower.py` `write_index` |
| 후보 300개 100 ms 이내 | p95 2.88 ms (10회 워밍업 + 100회) | `evaluate_retrieval_ranking.py` |
| Ranking: User/Item/Cross/Context 피처 | 4-1절 표 | `deepfm.py` `FeatureBuilder` |
| CTR/CVR 예측 | 공유 임베딩 위에 CTR 헤드(클릭=view/cart/purchase), CVR 헤드(cart/purchase) | `deepfm.py` `DeepFM` |
| Negative Sampling | Two-Tower: 양성 1개당 랜덤 네거티브 4개(+배치 내 네거티브, logQ 보정) / Ranking: 노출(=후보) 후 비클릭 | `two_tower.train`, `deepfm.build_impressions` |
| 설정 분리 | 하이퍼파라미터·경로 전부 `config/retrieval_ranking.yaml` (wide 경로도 `two_tower.wide_fields`로 켜고 끔) | |

## 2. 평가 프로토콜

| 항목 | 값 |
|---|---|
| 데이터 | `data/behavior_logs.csv` 1,000,000행 (클릭 이벤트 888,780행), 사용자 10,000명, 카탈로그 `data/product_features.csv` 70,831개 |
| 분할 | 전체 행 시간순 train / valid / test = 8 / 1 / 1. `rerank.split_events`와 같은 규칙 (train ~ 2025-03-13 23:59:56, valid 03-14 ~ 03-22, test 03-23 ~ 03-31) |
| Two-Tower 학습 | train 구간. 사용자-상품 첫 상호작용 592,406개를 앵커로, 앵커 이후 20클릭 중 하나를 양성으로 매 배치 샘플링. wide 경로의 사용자 비율은 앵커 **이전** 클릭만으로 계산(누수 없음) |
| DeepFM 학습 | 문맥 = train 스냅샷, 노출 = 그 시점 Two-Tower 후보, 라벨 = valid 기간 클릭. 사용자 10%(796명)는 조기 종료용으로 분리. 누수 없음 |
| 평가 시점 | 문맥(이력·인기도) = train+valid, 정답 = test 기간에 view/cart/purchase한 상품 집합 (사용자당 평균 9.34개) |
| 평가 사용자 | test 기간 활동 사용자 8,054명 (`docs/stage3_report.md` 평가와 동일) |
| 시드 | random_seed = 42 (네거티브·타깃 샘플링, 가중치 초기화, 검증 사용자 샘플링). 분할은 시간 기준이라 무작위 요소 없음 |

### 지표 정의 (`src/evaluation/metrics.py`와 동일)

- **Recall@300** = |FAISS 상위 300 ∩ 정답| / |정답| → 사용자 평균
- **AUC** = 무작위 양성의 점수 > 무작위 음성의 점수일 확률 (Mann-Whitney U, 동점 0.5). test 노출(사용자별 후보 330개 이내, 2,554,720행) 기준
- **HitRate@50 / NDCG@50 / Coverage** = `docs/stage3_report.md` 2절과 같음. Coverage 분모 = 70,831

## 3. 결과

### 3-1. Stage 1 후보 생성 (test, 8,054명)

| 방법 | Recall@300 |
|---|---|
| 인기도 상위 300 (베이스라인) | 0.0758 |
| 이전 Two-Tower v4 + FAISS HNSW (2026-11-29) | 0.2315 |
| 규칙 점수 (이력 버킷 비율, 4-2절) | 0.2502 |
| Two-Tower v5 (wide) + 정확 검색(Flat) | 0.2775 |
| **Two-Tower v5 (wide) + FAISS HNSW** | **0.2775** (HNSW 손실 없음) |
| 랭킹 후보 풀 (HNSW 300 + 최근 클릭 ≤30) | 0.2817 |

페르소나별 Recall@300 (v4 → v5):

| 페르소나 | v4 | **v5 (wide)** | 규칙 점수(같은 문맥) |
|---|---|---|---|
| 브랜드충성 | 0.0854 | **0.5382** | 0.4556 |
| 가성비추구 | 0.3559 | 0.3576 | 0.3435 |
| 실용주의자 | 0.2926 | 0.2973 | 0.2703 |
| 트렌드세터 | 0.2093 | 0.2069 | 0.1866 |
| 신중탐색 | 0.1129 | 0.1155 | 0.1123 |
| 충동구매 | 0.1005 | 0.1031 | 0.0914 |

- 개선은 거의 전부 브랜드충성에서 나왔다. 이 페르소나는 클릭의 78%가 상위 1개 브랜드인데, v4는 이 개인 취향을 MLP 안에서 간접적으로만 배웠다. wide 경로가 학습한 가중치도 브랜드충성의 브랜드 항목만 크고(0.74, 온도 보정 후) 나머지는 0에 가깝다.
- v5는 모든 페르소나에서 같은 신호를 쓰는 규칙 점수보다 높다.

### 3-2. Stage 2 Ranking (test 노출 2,554,720행, CTR 0.66%)

| 점수 | AUC (CTR) |
|---|---|
| 인기도 | 0.6399 |
| Two-Tower 내적 | 0.5587 |
| **DeepFM** | **0.7284** |
| DeepFM, FAISS 후보만 (최근 클릭 추가분 제외) | 0.7214 |
| DeepFM CVR 헤드 (cart/purchase) | 0.6975 |

노출 집합이 v4 후보와 다르므로 v4의 AUC(0.7482)와 직접 비교하지 않는다. 같은 노출 안에서 DeepFM은 Two-Tower 점수보다 +30.4%, 인기도보다 +13.9% 높다.

### 3-3. 추천 목록 (k = 50)

| 전략 | HitRate@50 | NDCG@50 | Coverage | HitRate 개선율 (인기도 대비) |
|---|---|---|---|---|
| 인기도 (베이스라인) | 0.0995 | 0.0083 | 0.0007 | — |
| Two-Tower 단독 (Ranking 없이 후보만, 베이스라인) | 0.3008 | 0.0308 | 0.1209 | +202% |
| Two-Tower + DeepFM | **0.3033** | **0.0313** | 0.1821 | +205% |
| **Two-Tower + DeepFM + Stage 3 (최종)** | 0.2972 | 0.0288 | **0.2232** | +199% |

- 이전(v4) 최종: HitRate@50 0.2763 / NDCG@50 0.0253 / Coverage 0.2536.
- DeepFM은 Two-Tower 단독 대비 HitRate@50 +0.8%, NDCG@50 +1.6%, Coverage 0.12 → 0.18. v4 때(+14.1%)보다 개선 폭이 작은 것은 wide Two-Tower 순서 자체가 이미 좋아졌기 때문이다.
- Stage 3는 HitRate@50을 0.006 낮추고 Coverage를 0.18 → 0.22로 올린다. 규칙 검증: 같은 카테고리 최대 연속 2, 위반 0건, 목록당 탐색 슬롯 1.0, 신상품 1.0. Stage 3 설정(`config/rerank.yaml`)은 바꾸지 않았다.

## 4. 실험 과정

### 4-1. DeepFM 입력 피처 (sparse 27개 필드 + dense 8개)

| 구분 | 피처 |
|---|---|
| User | 페르소나, 선호 카테고리, 이력 길이 구간 |
| Item | Item Tower와 같은 14개 필드, 인기도(문맥 구간의 가중 이벤트 수) 구간 |
| Cross | 사용자 이력 중 해당 상품 소분류·브랜드·버킷 비율 구간, 상품 가격 / 사용자 평균 가격 비율 구간, 이미 본 상품 여부 |
| Context | Two-Tower 순위 구간, 직전 클릭과 소분류 일치 여부, 최근 5클릭 중 같은 소분류 비율, 마지막 활동 후 경과일 |
| Dense | Two-Tower 점수, log 인기도, 위 비율 3종, 세션 소분류 비율, log 가격 비율, log 이력 길이 |

### 4-2. Recall@300 상한 분석 (`evaluate_retrieval_ranking.ceiling`, 결과는 `docs/retrieval_ranking_eval.json`의 `ceiling`)

모든 상품을 `카테고리 가중치 × 페르소나별 속성(신상/인기/할인) 선호도 × (1 + 인기도)`로 점수 매겨 상위 300개를 뽑는다(브랜드충성은 브랜드 비율 추가). 카테고리 가중치만 바꾼다.

| 카테고리 가중치 | Recall@300 | 비고 |
|---|---|---|
| 사용자 이력의 소분류 비율 | 0.2395 | 규칙 |
| 사용자 이력의 버킷 비율 × 전체 P(소분류 \| 버킷) | 0.2502 | 규칙 (최고) |
| test 기간 버킷 비율(정답) × P(소분류 \| 버킷) | 0.2666 | 오라클, 모델 아님 |
| test 기간 소분류 비율(정답) | 0.4102 | 오라클, 모델 아님 |
| (참고) Two-Tower v4 / **v5 (wide)** | 0.2315 / **0.2775** | |

- **이전 리포트의 해석 수정:** 이전 버전은 "버킷 오라클 0.267을 넘기 어렵다"고 결론냈지만, v5가 0.2775로 이를 넘었다. 이 오라클은 손으로 정한 점수식(브랜드 비율 + 0.02 가산 등)의 상한일 뿐, 데이터의 상한이 아니었다. 실제로 v5와 규칙의 차이는 대부분 브랜드충성에서 난다(3-1절 표).
- 그래도 "다음 9일에 볼 소분류"를 맞히는 문제는 여전히 어렵다. 사용자 이력의 소분류 비율이 버킷 비율보다 나쁘고(0.2395 < 0.2502), 아래 4-5절의 평가 시점 실험에서 직전 세션 클릭을 실시간으로 반영해도 Recall이 오르지 않았다. 시뮬레이터가 선호 버킷 안에서 소분류를 세션마다 거의 무작위로 고르기 때문으로 본다.
- 0.0001 차이(0.2667 → 0.2666, 0.4103 → 0.4102)는 재측정 때 동점 상품 처리 순서가 달라진 것이다.
- 분석 중 확인한 시뮬레이터 특성: 트렌드세터 클릭의 88%가 신상품(카탈로그 20%), 실용주의자 80%가 인기 상품, 가성비추구는 할인 상위 구간에 3배·가격 하위 10%에 2.2배 집중, 브랜드충성은 상위 1개 브랜드에 78%. test 클릭 중 이전에 본 상품 재방문 3.2%, 선호 버킷 안 상품 78%.

### 4-3. Two-Tower 변경 이력 (valid Recall@300, valid 사용자 3,000명)

| 버전 | 변경 | valid | test |
|---|---|---|---|
| v1 | 최근 30클릭 평균 + 페르소나, 다음 클릭 예측, 배치 내 네거티브(보정 없음) | 0.1435 (2 epoch에서 중단) | — |
| v2 | + 장기 프로필 148차원, 배치 내 네거티브 logQ 보정 | 0.2341 | — |
| v3 | + 학습 타깃을 "다음 20클릭 중 하나"로 (평가가 다음 9일 전체이므로) | 0.2360 | 0.2306 |
| v4 | + 할인율 구간 버그 수정 (0%와 5~19% 할인이 같은 구간이던 문제) | 0.2386 | 0.2315 |
| **v5** | + wide 경로 (소분류·브랜드·버킷 비율 log × one-hot, 4-5절) | **0.2812** | **0.2775** |

- 배치 내 네거티브는 인기 상품일수록 자주 뽑혀 인기 상품 점수를 깎는다. 이 데이터는 상품 인기도가 test 클릭과 강하게 상관(train↔test 상품별 클릭 수 Pearson 0.85)하므로 logQ 보정이 중요했다.
- 4 epoch 중 valid 최고 epoch를 저장한다(v5는 4 epoch, v4는 1 epoch). epoch당 약 3~5분(CPU).

### 4-4. 최근 클릭 후보 추가 (Stage 2 후보 풀)

`docs/stage3_report.md` 7-1절의 제안(재방문 신호)을 반영했다. FAISS 상위 300개에 없는 사용자의 최근 클릭 상품을 최대 N개 추가해 DeepFM이 함께 점수를 매긴다. **Recall@300은 FAISS 300개만으로 보고한다.**

| Two-Tower | 최근 클릭 N | AUC | TT+DeepFM HitRate / NDCG / Coverage | 최종(+Stage 3) HitRate / NDCG / Coverage |
|---|---|---|---|---|
| v4 | 0 | 0.7420 | 0.2707 / 0.0255 / 0.0874 | 0.2599 / 0.0228 / 0.1710 (이전 Stage 3 설정) |
| v4 | 20 | 0.7482 | 0.2832 / 0.0275 / 0.2115 | 0.2763 / 0.0253 / 0.2536 |
| v5 | 20 | 0.7290 | 0.3039 / 0.0315 / 0.1560 | 0.2986 / 0.0296 / **0.1982** |
| **v5 (채택)** | **30** | 0.7284 | 0.3033 / 0.0313 / 0.1821 | 0.2972 / 0.0288 / **0.2232** |

Coverage가 오르는 이유: 최근 클릭 상품은 사용자마다 다르므로 목록이 개인화된다. 사용자 이력 창이 30클릭(`two_tower.history_length`)이라 N은 30을 넘어도 효과가 같다(40으로 시험해도 같은 후보).

### 4-5. wide Two-Tower (v5)

**구조.** 사용자 u, 상품 i의 점수 = 기존 내적 + Σ_f w_f(persona_u) · log(share_f(u, value_f(i)) + ε). f ∈ {소분류, 브랜드, 버킷}, share는 User Tower가 이미 받는 장기 프로필의 비율, w는 페르소나별로 학습하는 가중치(초기값 0.05, ε = 0.001). 사용자 벡터 뒤에 `w_f · log(share_f + ε)`(147차원)을, 상품 벡터 뒤에 같은 필드의 one-hot(147차원)을 붙이면 두 벡터의 내적이 정확히 이 점수가 된다. 그래서 상품 벡터는 여전히 오프라인에서 계산해 FAISS(내적 HNSW)에 넣는다. 벡터는 64 → 211차원, 인덱스 37MB → 79MB, 후보 생성 p95 2.37 → 2.88 ms.

**동기.** 손으로 만든 규칙 점수(0.2502)가 v4(0.2315)보다 높았다. 규칙은 "사용자 비율 × 상품 카테고리" 곱을 점수에 바로 쓰는데, 정규화된 64차원 MLP 출력은 이 곱을 잘 표현하지 못한다고 보고 같은 신호를 직접 넣었다.

**시도한 변형 (모두 test Recall@300, FAISS):**

| 변형 | valid | test | 결과 |
|---|---|---|---|
| **wide (소분류·브랜드·버킷), ε 0.001 — 채택** | 0.2812 | **0.2775** | |
| ε 0.05 (본 적 없는 카테고리 감점 완화) | 0.2818 | 0.2760 | 효과 없음 |
| + 최근 30클릭 안의 가격·할인·색상·소재군·중분류 비율 (`wide_history_fields`) | 0.2806 | 0.2765 | 효과 없음 |

**평가 시점을 바꿔 본 실험 (v4 모델, 참고용).** 실시간 서비스처럼 사용자의 이전 test 세션 클릭을 문맥에 넣고 다음 세션을 맞혀도 Recall@300 0.2323, 첫 test 세션만 정답으로 써도 0.2308로, 공식 정의(0.2315)와 같았다. 지표 정의는 바꾸지 않았다.

**확인한 다른 신호 (모두 Two-Tower보다 낮거나 같음):** 가격·할인·신상·인기 구간을 모두 넣은 규칙 점수 valid 약 0.25, 세션 공동 조회 item-CF valid 0.125, 시간 감쇠 인기도·최근 소분류 비율 가중은 효과 없음. 세션 시작 검색의 질의 상품은 항상 그 세션의 첫 클릭과 같아 미래 정보를 주지 않는다.

## 5. 응답 시간

측정: 워밍업 10회 후 100회, 단건, p95. Windows 11, Intel Core 10세대(Comet Lake) 12 논리 코어, CPU 전용, torch 스레드 4, Python 3.13.9, torch 2.15.0+cpu, faiss-cpu 1.15.1 (2026-12-04 측정).

| 구간 | p50 | p95 |
|---|---|---|
| 후보 생성 (User Tower + HNSW 300 + 최근 클릭) | 2.23 ms | 2.88 ms |
| Ranking (피처 생성 + DeepFM, 후보 ≤330) | 1.81 ms | 2.25 ms |
| Stage 3 재정렬 (top 10) | 5.93 ms | 6.83 ms |
| `RecommendationService.recommend` 전체 (`retrieval_ranking_eval.json`의 `api_bench`) | 11.8 ms | 13.8 ms |

HTTP·Redis 오버헤드는 포함하지 않았다(API 서버 구간). 서비스 기동(모델·인덱스·사용자 상태 로드) 약 8.9초. 같은 PC에서도 측정 시점의 부하에 따라 p95가 수 ms 달라진다(v4 측정: 후보 2.37 ms, 전체 15.0 ms).

## 6. 한계와 다음 단계

1. **Recall@300 0.2775 < 0.30.** 개선은 브랜드충성 한 페르소나에서 나왔고, 나머지 다섯 페르소나는 같은 신호의 규칙 점수보다 이미 높다. 이력만으로 다음 소분류를 맞히기 어렵다는 4-2절 분석은 그대로 유효하다. 더 올리려면 시뮬레이터가 사용자별로 꾸준한 소분류 선호를 갖도록 보정해야 할 것으로 보이며, 이는 시뮬레이터 담당과 팀 합의가 필요하다.
2. **NDCG@50 0.0288 < 0.08.** 정답이 사용자당 평균 9.3개인데 상위 50 안에는 평균 약 0.6개만 들어온다(Recall@50 0.063). 후보 품질이 크게 오르지 않는 한 순서 조정만으로는 어렵다.
3. **Coverage 여유가 작다(0.2232).** 최근 클릭 후보 30개로 목표를 넘겼지만 여유가 0.02다. Stage 3 설정은 v4 후보 기준으로 튜닝된 값이라, v5 후보로 다시 튜닝하면 HitRate와 Coverage를 함께 개선할 여지가 있다(Stage 3 담당 영역).
4. **DeepFM 재학습 편차.** 시드가 같아도 DeepFM은 CPU 연산 순서에 따라 결과가 조금 흔들린다(같은 설정 재학습 시 AUC ±0.001, HitRate@50 ±0.005 수준, 9절).
5. Two-Tower는 train만으로 학습했다(DeepFM 학습 데이터 누수 방지). 서비스용으로는 train+valid로 재학습할 수 있다.
6. 시뮬레이터 로그가 바뀌면 `encoders.json`을 지우고 1~3단계(8절)를 다시 실행해야 한다.

## 7. 산출물

| 파일 | 내용 |
|---|---|
| `config/retrieval_ranking.yaml` | 데이터 경로, 피처, Two-Tower(wide 포함) / FAISS / DeepFM / 평가 설정 |
| `src/recommendation/dataset.py` | 상품 인코딩, 시간 분할, 사용자 스냅샷(오프라인·온라인 공용) |
| `src/recommendation/two_tower.py` | Two-Tower 모델(wide 경로 포함)·학습·FAISS 인덱스·`CandidateGenerator` |
| `src/recommendation/deepfm.py` | DeepFM 모델·피처·학습·`Ranker` |
| `src/recommendation/pipeline.py` | `RecommendationService` (Stage 1→2→3, API 응답 규격) |
| `src/evaluation/evaluate_retrieval_ranking.py` | 이 리포트의 모든 지표와 4-2절 상한 분석, `data/recommendation_metrics.json` 작성(`--no-dashboard`로 끔) |
| `tests/test_retrieval_ranking.py` | 합성 데이터로 학습·검색·응답 필드·한 줄 재학습·wide 점수식 검증 (10개) |
| `artifacts/recommendation/retrieval_ranking/` | 학습된 모델, 상품 벡터, FAISS 인덱스, 사용자 상태, 학습 기록 (약 166MB) |

## 8. 재현 방법

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-recommendation.txt
python -m src.recommendation.two_tower train          # ~15분 (CPU) → two_tower.pt, items.index
python -m src.recommendation.deepfm train             # ~4분 → deepfm.pt
python -m src.recommendation.pipeline build-state     # 서비스용 사용자 상태 (전체 로그)
python -m src.evaluation.evaluate_retrieval_ranking --no-dashboard   # ~3분 → docs/retrieval_ranking_eval.json
python -m src.recommendation.pipeline bench --save    # API 응답 시간 → docs/retrieval_ranking_eval.json (api_bench)
python -m pytest tests/test_retrieval_ranking.py -q
# 위 학습~평가를 한 번에 (CT 재학습용): python -m src.recommendation.pipeline retrain
```

- 평가의 Stage 3 단계는 검색 파트의 CLIP 인덱스 `artifacts/search/clip_hnsw_full/products.index`가 필요하다. 없으면 `evaluation.run_stage3: false`로 Stage 1·2만 평가할 수 있다.
- `--no-dashboard`를 빼면 대시보드·CT가 읽는 `data/recommendation_metrics.json`도 갱신된다. 이번 측정값은 이 파일에 반영하지 않았다(공유 파일).
- Windows에서 같은 프로세스가 검색(torch)과 추천(faiss)을 함께 쓰면 `KMP_DUPLICATE_LIB_OK=TRUE`가 필요할 수 있다.

## 9. 재현 확인 (2026-12-04)

이전 리포트(2026-11-29) 수치를 같은 로그·설정·시드로 처음부터 다시 실행해 대조했다(Stage 3 제외, CLIP 인덱스가 없던 시점).

| 항목 | 리포트 | 재학습 | 저장된 모델 파일로 평가 |
|---|---|---|---|
| Two-Tower epoch별 loss / valid Recall | 5.1075 / 0.2386 … | 4 epoch 모두 동일 | — |
| Recall@300 (HNSW / Flat) | 0.2315 / 0.2317 | 동일 | 동일 |
| 페르소나별 Recall, 인기도 Recall, 상한 분석 규칙 | | 동일 | — |
| DeepFM AUC (CTR / CVR) | 0.7482 / 0.7157 | 0.7490 / 0.7167 | 0.7485 / 0.7161 |
| Two-Tower+DeepFM HitRate@50 | 0.2832 | 0.2782 | **0.2791** |
| Two-Tower+DeepFM Coverage | 0.2115 | 0.2079 | 0.2080 |

- Stage 1은 학습까지 완전히 재현된다.
- DeepFM은 재학습마다 조금 흔들린다(4항). 이전 리포트의 Two-Tower+DeepFM HitRate@50 0.2832는 저장돼 있던 모델 파일로도 재현되지 않았다(0.2791). 리포트 작성 뒤 DeepFM이 다시 학습된 것으로 보인다. 목표 달성 여부는 바뀌지 않는다.
- 리포트에 적힌 소요 시간 중 DeepFM 학습(~5분)과 평가(~5분)는 학습 기록상 각각 3.6분, 2.5분이었다.
- `docs/split_report.json`의 train 끝 시각(03-13 23:59:27)은 이 평가의 분할(23:59:56)과 다르다. 행 수·비율은 같으므로 다른 버전의 로그로 만든 보고서일 가능성이 있다(데이터 담당 확인 필요).
