# 코디세이 검색 파트 병합 안내

이 묶음은 문석민 담당 검색 파트를 팀의 RESEARCH 3 기준 프로젝트에 반영하기 위한 파일입니다. 텍스트·이미지·하이브리드 검색과 운영 중인 이미지 재정렬 v9가 포함됩니다.

## 1. 병합하기

1. ZIP을 팀 프로젝트 밖에 풉니다.
2. 팀 프로젝트 루트에서 아래 명령으로 공용 서빙 코드에 패치를 적용할 수 있는지 확인합니다. 명령의 경로는 압축을 푼 곳에 맞게 바꿉니다.

~~~powershell
$searchBundle = 'C:\전달받은파일\검색병합'
$searchPatch = Join-Path $searchBundle 'merge\search_serving.patch'
git apply --check "$searchPatch"
~~~

3. 확인이 성공하면 아래 명령으로 패치를 적용합니다. 확인이 실패하면 팀의 현재 파일과 패치 내용을 비교해 검색 변경만 반영합니다.

~~~powershell
git apply "$searchPatch"
~~~

4. `project_files` 폴더를 열고 안에 있는 `src`, `artifacts`, `requirements-search.txt`를 프로젝트 루트에 같은 경로로 복사합니다. 최신 팀 브랜치에서 같은 검색 파일을 수정했다면 내용을 비교해 병합합니다.

패치가 건드리는 공용 파일은 `src/serving/api.py`의 검색 업로드 처리와 `src/serving/search_bridge.py`입니다. `project_files`에는 검색 코드, 검색 평가 지표 코드, v9 재정렬 파일이 들어 있습니다.

## 2. 실행 준비

- 기존 `config/search_full.yaml`과 `artifacts/search/clip_hnsw_full/`의 `manifest.json`, `products.index`, `products.jsonl`을 사용합니다. RESEARCH 3.zip의 인덱스에 상품 70,521개가 들어 있습니다. `merge/index_sha256.json`에는 사용한 세 파일의 SHA-256이 있습니다.
- 상품 결과에 사진을 표시하려면 팀원이 보유한 이미지 폴더를 `SEARCH_IMAGE_ROOT`로 지정합니다.
- 기존 팀 Python 환경을 사용합니다. 검색 점검용 환경을 새로 만들었다면 그 환경에서 아래 의존성을 설치합니다.

~~~powershell
python -m pip install -r requirements-search.txt fastapi uvicorn python-multipart redis
~~~

## 3. 검색 3종 점검

팀 프로젝트 루트에서 아래 명령을 실행합니다. 이미지 경로를 각자의 경로로 바꿉니다. `SEARCH_OFFLINE_ONLY=0`은 최초 실행 시 CLIP 모델 다운로드를 허용하는 설정입니다. 모델이 이미 캐시에 있고 오프라인에서 실행한다면 `1`을 사용합니다.

~~~powershell
$env:SEARCH_IMAGE_ROOT = 'D:\research_image\images'
$env:SEARCH_OFFLINE_ONLY = '0'
$env:SEARCH_IMAGE_BACKEND = 'torch'
$env:PRELOAD_MODELS = '0'
python -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
~~~

다른 터미널에서는 `$searchBundle`을 다시 지정하고 상품 사진 하나로 점검합니다.

~~~powershell
$searchBundle = 'C:\전달받은파일\검색병합'
python (Join-Path $searchBundle 'merge\smoke_search.py') --image 'D:\research_image\images\010\0108775015.jpg'
~~~

점검 스크립트는 인덱스 상태, `POST /api/search` 3종의 응답 필드, 이미지 검색의 v9 적용을 검사합니다. `PRELOAD_MODELS=0`은 검색만 점검할 때 사용합니다. 팀 전체 실행에는 팀 프로젝트의 실행 안내를 따릅니다.

## 실험 참고 자료

`research_reference`에는 검색 개선 기록, FashionCLIP 비교 결과, 자동 탐색 소스와 실행 기록을 담았습니다. 실험 재현에는 별도 평가 데이터, 캐시와 모델 파일이 필요합니다. 병합에는 위 1~3단계만 사용합니다.
