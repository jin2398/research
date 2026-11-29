# 로컬 검색·추천 대시보드 실행

프로젝트 위치: D:\research-main

## 1. API 실행

PowerShell에서 실행하고 창을 유지한다.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "D:\research-main\start_api.ps1"
```

`Application startup complete`가 표시되면 시작 완료.

## 2. 대시보드 실행

별도 PowerShell에서 실행하고 창을 유지한다.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "D:\research-main\start_dashboard.ps1"
```

출력된 `Local URL`을 브라우저에서 연다.
ExecutionPolicy Bypass는 해당 PowerShell 프로세스에만 적용된다.

## 3. 확인 사항

- 텍스트·이미지·하이브리드 검색은 실제 검색 API를 사용한다.
- 첫 검색은 모델 로딩 등으로 시간이 걸릴 수 있다.
- 개인화 추천 메뉴에서 사용자 ID를 입력해 추천을 조회한다.
- 실시간 세션 저장소 연결 실패 시 대체 경로 안내가 표시된다.
- 상품 원본 이미지가 없어 현재 대체 이미지를 표시한다.
- 홈 오른쪽 상품은 시연 예시다.
- 시뮬레이션 가격은 실제 판매 가격이 아니다.

## 4. 종료

API와 대시보드 창에서 각각 Ctrl+C를 누른다.

## 5. CT 로그 수집·상태 감시

별도 PowerShell에서 실행한다.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "D:\research-main\start_ct.ps1"
```

- simulated_logs.csv를 config/ct.json의 logs_path에 병합한다.
- 같은 event_id와 동일한 내용은 중복 추가하지 않는다.
- 수집 성공 후 CT 상태를 갱신한다.
- 각 회차 완료 후 60초 대기하고 반복한다.
- 기존 기준점을 재등록하지 않으며, 학습은 실행하지 않는다.
- Ctrl+C로 종료한다. PC 재시작 후에는 직접 다시 실행해야 한다.

검증 결과:
기존 통합 로그 1,000,200건에서 두 회차 모두 추가 0건,
중복 200건 제외, 신규 로그 200건과 CT 버전 v1.0 유지.