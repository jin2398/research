# CT 실제 학습 연결 규격 초안

## 현재 상태

- CT의 로그 증가 감지, 성능 경고, 상태 저장을 검증했다.
- 모의 학습 명령의 성공·실패 처리를 검증했다.
- 실제 모델 학습·평가·서빙 반영은 아직 연결하지 않았다.
- 아래 학습 경로와 명령은 첨부된 retrieval_ranking.yaml 기준이다.
- 실제 연결 전에 모델 담당자와 실행 환경 및 데이터 규격을 확정한다.

## 데이터 연결

| 항목 | 현재 설정 |
|---|---|
| 시연 CT 감시 로그 | data/simulated_logs.csv |
| Stage 1·2 학습 로그 | data/behavior_logs.csv |
| 상품 특성 | data/product_features.csv |
| 상품 정보 | data/hm_products.csv |
| 평가 지표 | data/recommendation_metrics.json |
| 학습 산출물 폴더 | artifacts/recommendation/retrieval_ranking |

시연 CT의 로그를 실제 학습 입력으로 자동 간주하지 않는다.
실제 CT는 학습 대상에 포함되는 데이터의 증가를 감시하도록 연결한다.
기존 시연 상태 파일의 기준점을 실제 학습용으로 재사용하지 않는다.

## 설정 파일에 안내된 실행 순서

1. Stage 1 학습
   python -m src.recommendation.two_tower train --config config/retrieval_ranking.yaml

2. Stage 2 학습
   python -m src.recommendation.deepfm train --config config/retrieval_ranking.yaml

3. 평가
   python -m src.evaluation.evaluate_retrieval_ranking --config config/retrieval_ranking.yaml

위 명령의 실제 실행 가능 여부와 실행 환경은 아직 검증하지 않았다.
CT에서 호출할 최종 명령은 모델 담당자와 확정한다.

## 실제 연결 전 확정할 항목

- 재학습 대상: Stage 1, Stage 2 또는 전체 파이프라인
- 실행 환경: Python 버전, 의존성, GPU 필요 여부
- 신규 로그를 학습 데이터에 포함하는 방법
- 해당 실행에서 사용한 데이터 범위와 기준점
- 기존 서비스 모델을 덮어쓰지 않는 산출물 저장 위치
- 새 모델과 평가 결과가 같은 실행에서 생성됐는지 확인하는 방법
- 학습 제한 시간 및 실패 후 재시도 방식

## 완료 상태 구분

- 명령 성공: 프로세스 종료 코드가 0
- 학습·평가 완료: 이번 실행의 모델 산출물과 평가 결과 확인
- 서빙 반영 완료: API가 새 모델을 사용하는지 별도 확인

현재 CT는 종료 코드 0을 기준으로 버전을 갱신한다.
실제 연결 시에는 산출물 확인을 추가해야 한다.
성능 경고 해제는 새 평가 결과를 확인한 뒤 판단한다.