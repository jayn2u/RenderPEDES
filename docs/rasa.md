# RaSa 비교 실험 실행

[English](rasa.en.md)

`uv sync --extra train --extra rasa`로 의존성을 설치하세요. [RaSa 원본 저장소](https://github.com/Flame-Chasers/RaSa)를 [RaSa 실험 설정](../configs/rasa.json)에 기록한 커밋으로 체크아웃하세요. 해당 버전의 의존성, [ALBEF 초기 가중치](https://storage.googleapis.com/sfr-pcl-data-research/ALBEF/ALBEF.pth), 지정한 SHA-256과 일치하는 BERT 토크나이저 및 모델 파일을 준비하세요.

```bash
uv run --extra train --extra rasa python scripts/rasa.py \
  --rasa /path/to/RaSa --albef /path/to/ALBEF.pth --bert /path/to/bert-base-uncased \
  --annotations data/mixed/diverse.json --image-root data/mixed/images \
  --data-root datasets/benchmarks --out runs/rasa --check
```

`--check`를 빼면 CUDA GPU 한 개에서 학습합니다. 학습에 사용하지 않은 합성 데이터에서 가장 높은 점수를 처음 기록한 에포크의 가중치를 고릅니다. 전체 후보를 임베딩으로 검색한 결과와 상위 128개 후보를 재정렬한 결과는 모두 `runs/rasa/results.json`에 기록합니다. 두 조건과 각 실사진 공식 테스트에 같은 가중치를 사용합니다.
