# AEVDES · 음성·영상 기반 공감 유형 분류

가상 인간 인터뷰에서 수집한 공감 반응을 음성·영상으로 분류하는 검증 연구입니다.  
RAVDESS 스타일의 감정인식 접근법을 출발점으로 삼아, 자유 응답 한국어 발화의 다중라벨 공감유형(03·04·05) 분류에 적용 가능한지 확인했습니다.

이 저장소는 모델 검증 단계에서 사용한 feature 기반 평가 파이프라인을 로컬에서 실행할 수 있게 정리한 것입니다. 초기 분석 대상은 29명·244개 발화이며, 전체 데이터 수집은 진행 중입니다.

## Pipeline

```mermaid
flowchart LR
    A[Audio] --> B[eGeMAPS]
    A --> C[ADV scores]
    V[Video] --> D[YuNet landmarks]
    D --> E[Local face geometry]
    B --> F[Weighted logistic regression]
    C --> F
    E --> F
    F --> G[Class-wise late fusion]
    G --> H[Empathy 03 / 04 / 05]
```

최종 AV 모델은 유형별로 다른 특징과 가중치를 사용합니다.  
03·05 유형은 eGeMAPS(음향) + 얼굴 기하 특징을 50:50으로, 04 유형은 ADV(감정 차원) 75% + 국소 기하 특징 25%로 결합합니다. 각 분기는 독립적으로 학습되며, 가중치는 개발 단계에서 선택했습니다.

| Label | Audio score | Video score |
|---|---|---|
| 03 | eGeMAPS · 0.50 | Local geometry · 0.50 |
| 04 | ADV · 0.75 | Local mean geometry · 0.25 |
| 05 | eGeMAPS · 0.50 | Local geometry · 0.50 |

## Evaluation protocol

- 참가자 단위로 TRAIN / VAL / TEST를 분리 (데이터 누수 방지)
- TRAIN에서 5-Fold GroupKFold로 OOF 예측 생성
- 각 fold 내부에서 정규화·임계값 선택
- 선택된 모델을 TRAIN 전체에 고정한 뒤, VAL·TEST는 재학습 없이 평가
- 학습 규모별 성능 변화(learning curve)도 동일 평가 그룹 기준으로 비교

## Initial study results

| Partition | Participants | Utterances | Macro F1 (tuned) | mAP |
|---|---:|---:|---:|---:|
| TRAIN OOF | 20 | 167 | 0.6438 | 0.6366 |
| VAL | 4 | 36 | not recorded here | 0.4767 |
| TEST | 5 | 41 | 0.5685 | 0.5808 |

OOF는 모델 개발용으로 반복 사용되어 독립적인 최종 성능이 아닙니다. 초기 목표는 Macro F1·mAP 각각 0.55 수준이었으나, 독립 TEST에서는 목표에 미달했습니다.  
TEST 기준선(모든 유형을 양성으로 예측)은 Macro F1 0.6432 / mAP 0.4984입니다. 순위 지표(mAP)는 기준선을 상회했으나, 라벨 판정(F1)은 기준선에 미달했습니다.  
수치는 v61 개발 로그와 v65/v73 독립 평가 기록에서 가져온 값입니다. 자세한 해석은 [evaluation notes](docs/evaluation.md)를 참고하세요.

## Quick start

Python 3.11 이상이면 feature 기반 워크플로를 실행할 수 있습니다. GPU나 원본 데이터 없이도 데모가 가능합니다.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python examples/make_demo.py --out demo
python -m aevdes.cli audit --manifest demo/manifest.csv
python -m aevdes.cli oof --manifest demo/manifest.csv --features demo/features --out runs/demo/oof.json
python -m aevdes.cli compare --manifest demo/manifest.csv --features demo/features --out runs/demo/compare.json
python -m aevdes.cli freeze --manifest demo/manifest.csv --features demo/features --out runs/demo/model.json
python -m aevdes.cli evaluate --manifest demo/manifest.csv --features demo/features --lock runs/demo/model.json --split VAL --out runs/demo/val.json
python -m aevdes.cli evaluate --manifest demo/manifest.csv --features demo/features --lock runs/demo/model.json --split TEST --out runs/demo/test.json
python -m pytest -q
```

데모는 합성 데이터로 파이프라인을 검증하는 용도이며, 나오는 수치는 연구적 의미가 없습니다. 실행 결과는 덮어쓰지 않으므로 새로운 디렉토리를 사용하세요.

## Using local research data

원본 데이터 형식과 특징 추출 방법은 [data.md](docs/data.md)를 참고하세요.  
미디어 추출은 FFmpeg, YuNet ONNX, EfficientFace 모델 등이 필요하며, 이 저장소에는 포함되어 있지 않습니다.

```bash
python -m aevdes.cli curve --manifest data/manifest.csv --features features --out runs/curve.json
```

## Data quality and model selection

연구 과정에서 여러 센서 신호를 수집했으나, 최종 분류기는 음성·영상만 사용합니다.  
추가된 QC 명령은 파일 수준 검사를 재현한 것으로, 원본 파일을 수정하거나 라벨을 자동 변경하지 않습니다.

```bash
python -m aevdes.qc av --manifest data/manifest.csv --media-root data/media --out qc_reports/av.json
python -m aevdes.qc physio --eeg data/eeg --bpm-gsr data/bpm_gsr --out qc_reports/physio.json
python -m aevdes.qc recover --source data/media/source.mp4 --start 12.0 --end 19.5 --out recovered/example
python -m aevdes.cli compare --manifest data/manifest.csv --features features --out runs/compare.json
```

자세한 내용은 [quality control](docs/quality_control.md)과 [evaluation](docs/evaluation.md)을 참고하세요. 리포트에는 식별 정보가 포함될 수 있으니 외부에 공유하지 마세요.

## Repository layout

```text
aevdes/
  data.py          # Manifest 검사, 특징 정렬, 캐시 변환
  features.py      # 음향 윈도우, 얼굴 기하, ADV 인코더
  extract.py       # 선택적 미디어 추출
  model.py         # 가중 분류기, fusion, 지표, JSON 추론
  experiment.py    # 그룹 평가, 모델 고정, learning curve
  cli.py           # 명령줄 인터페이스
  comparison.py    # 동일 fold 기준 후보 비교
  qc.py            # AV·센서 QC, 구간 복구
examples/
  make_demo.py     # 합성 데이터 생성
docs/
  data.md
  evaluation.md
  quality_control.md
tests/
  test_pipeline.py
  test_qc.py
  test_comparison.py
```

## Scope and release status

이 저장소는 과거 AV 특징·분류 실험(v51~v65)을 로컬에서 재현할 수 있게 정리한 것입니다. 원본 RAVDESS IA1 학습 실험을 완전히 재현한 것은 아니며, 원본 데이터·특징 캐시·모델 체크포인트는 포함되어 있지 않습니다.  
참가자 녹음, 전사, 라벨, 식별 정보 등은 제외되어 있으며, 연구 자산을 재배포하려면 별도 허가가 필요합니다. 라이선스는 기관 정책에 따라 결정하세요.
