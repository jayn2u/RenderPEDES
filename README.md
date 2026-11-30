# RenderPEDES

[English](README.en.md)

RenderPEDES는 RandPerson의 기존 렌더링 이미지와 Z-Image-Turbo로 생성한 이미지를 결합한 자연어 인물 검색용 학습 데이터셋입니다. 논문에서는 합성 데이터로 모델을 학습하고 CUHK-PEDES, ICFG-PEDES, RSTPReid의 공식 테스트에서 Recall@1을 측정했습니다.

## 데이터셋 샘플

<img src="examples/generated-example.jpg" width="176" height="443" alt="빨간 집업 재킷과 회색 바지를 입고 갈색 가방을 든 합성 인물">

> This man is clad in a red zip-up jacket and gray straight pants, wears dark blue sneakers, has short light brown hair, and carries a brown bag.

위 인용문은 실제 학습에 사용한 영문 설명문입니다. 빨간 집업 재킷과 회색 바지를 입고 갈색 가방을 든 인물을 묘사합니다. Z-Image-Turbo로 만든 학습 이미지 한 장과 원문 설명문 두 개는 [샘플 어노테이션](examples/generated-example.json)에서 확인할 수 있습니다.

논문에 사용한 확산 생성 이미지와 설명문은 [Hugging Face 배포본](https://huggingface.co/datasets/jayn2u/RenderPEDES)에서 받을 수 있습니다.

실험을 재현하려는 연구자는 [RandPerson 공식 배포처](https://github.com/VideoObjectSearch/RandPerson#download-links)에서 원본 이미지를 직접 내려받으세요. 평가 데이터는 [CUHK-PEDES](https://arxiv.org/abs/1702.05729), [ICFG-PEDES](https://arxiv.org/abs/2107.12666), [RSTPReid](https://arxiv.org/abs/2109.05534) 각 배포처의 이용 조건에 따라 받으세요.

## 설치

이미지 생성과 모델 학습에는 Python 3.14, Linux, NVIDIA CUDA를 사용합니다. RandPerson 이미지의 설명문을 작성하려면 로컬에서 Ollama를 실행하세요.

```bash
uv sync --extra train --extra gen
ollama pull gemma4:26b
```

이미지 생성, 자세 추정, 인물 검출, 설명문 생성, CLIP에 사용하는 모델의 저장소와 버전은 [model_pins.json](src/renderpedes/gen/model_pins.json)에 있습니다. 각 명령을 실행하기 전에 해당 버전을 Hugging Face 캐시에 내려받으세요. 코드는 캐시에 저장된 파일의 버전을 확인합니다.

## 데이터 준비

저장소 루트에서 명령을 실행하세요. 공식 배포처에서 받은 RandPerson 이미지는 파일 이름을 유지해 `datasets/RandPerson/imgs`에 넣으세요.

```bash
uv run python caption_randperson.py
uv run python generate_images.py
```

첫 명령은 Ollama로 RandPerson 설명문을 작성합니다. 두 번째 명령은 확산 이미지 생성, 이미지 필터링, Qwen2.5-VL-7B 설명문 작성과 검사를 실행합니다. 두 데이터셋을 인물 ID 기준으로 각각 60:20:20으로 나눕니다. 이미지를 새로 생성하면 논문에서 사용한 입력과 달라질 수 있습니다.

새로 생성한 데이터는 `data/generated/READY_FOR_REVIEW`의 필터링 수량과 파일 해시를 확인하세요. 생성 데이터의 이용 범위를 확인했다면 `data/generated/TRAIN_APPROVED`에 `*_sha256` 항목과 `ready_sha256=<READY_FOR_REVIEW의 SHA-256>`을 기록하세요.

```bash
uv run python prepare_data.py
```

두 데이터셋의 인물 ID가 겹치지 않도록 합치고, 학습 설명문을 [20개 문장 틀](scripts/p10a_template_bank.json)로 다양화합니다. 기본 학습 입력은 `data/mixed/diverse.json`입니다.

## 학습 및 평가

평가 데이터는 `datasets/benchmarks` 아래에 두세요. 어노테이션 경로는 `CUHK-PEDES/reid_raw.json`, `ICFG-PEDES/ICFG-PEDES.json`, `RSTPReid/data_captions.json`입니다. 이미지는 각 데이터셋의 `imgs` 폴더에 넣으세요.

```bash
uv run python train.py
```

기본값은 표 2의 문체 다양화 조건입니다. 논문 설정에 있는 세 시드로 학습하고, 각 실행에서 합성 검증 Recall@1로 가중치를 고른 뒤 세 평가 데이터셋의 공식 테스트에서 평가합니다. 결과는 `runs/paper/table2/mixed-diverse`에 저장합니다.

다른 실험 조건은 [논문 실험 설정](configs/paper.json)에서 표와 행 이름을 확인하세요. 예를 들어 생성 이미지 단독 조건은 `uv run python train.py table2 generated-only`로 실행합니다. 표 전체를 채운 뒤에는 `uv run python scripts/paper.py summarize table2`로 평균 점수를 집계할 수 있습니다. RaSa의 별도 실행은 [RaSa 안내](docs/rasa.md)를 참고하세요.
