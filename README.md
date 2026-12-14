# Active Wake

실린더 후류에서 **다음에 읽을 위치와 속도 성분을 고르면 같은 관측 수로 미래를 더 정확히 예측할 수 있을까?** 이 질문을 검증하는 PyTorch 코드 초안입니다. 전체 유동장을 복원하지 않고 하류의 평균 횡방향 속도 하나를 예측합니다.

[독립 실행 노트북](notebooks/ActiveWake.ipynb) · [Colab 측정 결과](benchmarks/colab-cpu/summary.csv) · [평가 방법과 수식](METHOD.md)

## 첫 실험에서 확인한 점

기준 센서의 과거값 6개에 현재값 2개를 추가했을 때 **학습 구간에서 미리 고른 고정 배치**가 가장 정확했습니다. 목표 기반 정책은 무작위 정책보다 오차가 작았고 고정 배치보다 컸습니다. 아래 값은 Colab CPU에서 같은 시험 구간을 다섯 시드로 평가한 결과입니다. NRMSE는 작을수록 좋습니다.

| 선택 방식과 예측기 | 추가 관측 수 | 평균 NRMSE | 시드 간 표준편차 | 목표 0.10 달성 |
|---|---:|---:|---:|---:|
| 과거값만 사용하는 GRU | 0 | 0.2023 | 0.0109 | 0/5 |
| 월드 모델의 추가 관측 전 예측 | 0 | 0.1516 | 0.0334 | 0/5 |
| 고정 배치 + 월드 모델 | 2 | 0.0740 | 0.0204 | 5/5 |
| 고정 배치 + 릿지 회귀 | 2 | 0.0832 | 0.0130 | 5/5 |
| 무작위 + 월드 모델 | 2 | 0.1161 | 0.0187 | 1/5 |
| 관측값 불확실성 + 월드 모델 | 2 | 0.1004 | 0.0362 | 3/5 |
| 미래 목표 오차 감소 추정 + 월드 모델 | 2 | 0.0933 | 0.0234 | 3/5 |
| 목표 기반 + 적응형 중단 | 평균 2.37 | 0.0910 | 0.0171 | 4/5 |

마지막 행의 예산은 예측마다 달라집니다. 검증 구간에서 고정 배치의 예산까지 시드별로 정하면 평균 추가 2.00개, 시험 NRMSE 0.0836, 목표 달성 5/5입니다. 위 표의 일괄 2개 조건과 구분해야 합니다.

![추가 관측 개수에 따른 시험 오차와 선택 위치](benchmarks/colab-cpu/tradeoff.png)

**해석 범위**  한 시계열의 시험 창 29개는 서로 겹칩니다. 시드를 바꾸면 학습과 센서 잡음이 바뀌며 유동 조건은 그대로입니다. 활성 정책의 일반적 우위, 전역 최소 관측 수, 실제 CFD 실행시간 절감은 아직 확인하지 못했습니다.

## Mac에서 Colab CLI로 실행하기

GitHub와 Colab CLI 로그인이 된 Mac에서 다음 명령으로 실행합니다. 로컬 저장소가 있으면 그 폴더에서 세 번째 줄부터 시작하세요.

```bash
gh repo clone TaeYoon425/active-wake
cd active-wake
colab sessions
python3 scripts/colab_run.py --output runs/colab-01 -- --source cylinder --device cpu
python3 scripts/verify.py runs/colab-01
```

- [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 0.8.1로 검증했습니다. 인증이 필요하면 `colab sessions`가 표시한 절차를 로컬 터미널에서 마칩니다.
- 실행기는 새 CPU 세션에 현재 `wake/*.py`, `tests/*.py`, 의존성 목록, 실행 인자만 보냅니다. 커밋 전 변경도 반영됩니다. 비공개 저장소용 토큰이나 .git 폴더를 VM에 전송하지 않습니다. 공개 MAT 파일은 VM에서 직접 받습니다.
- VM에 기본 설치된 PyTorch, NumPy, SciPy, Matplotlib을 사용합니다. 테스트와 학습을 거쳐 결과 ZIP을 받고 이 실행에서 연 세션만 종료합니다. 중간에 터미널 자체를 강제 종료했다면 `colab sessions`에서 해당 이름을 확인하세요.
- `--output`은 새 결과 폴더를 지정합니다. `--` 뒤 인자는 실험에 전달합니다. 후속 GPU 실험을 원하면 `--output` 앞에 `--gpu T4`를 넣고 `--device auto`를 사용하세요. 이번에 검증한 환경은 CPU입니다.
- 예시로 한 시드만 실행하려면 아래 명령을 사용합니다.

```bash
python3 scripts/colab_run.py --output runs/one-seed -- --seeds 17 --steps 400
```

## 노트북에서 실행하기

[ActiveWake.ipynb](notebooks/ActiveWake.ipynb)를 다운로드한 뒤 [Colab](https://colab.research.google.com/)의 **파일 → 노트 업로드**에서 열고 **런타임 → 모두 실행**을 선택합니다. 소스와 테스트가 들어 있어 별도 저장소 인증은 필요 없습니다. 5단계에서 시드·프레임·예산·정책을 바꿔 선택 순서를 확인할 수 있습니다. 6단계에서 결과 ZIP을 저장하세요.

## 로컬에서 수정하고 검증하기

Python 3.12에서 확인했습니다. 분석용 그래프와 CPU 실험까지 로컬에서 실행할 수 있습니다. 첫 번째 명령의 Python 버전은 설치 환경에 맞춰 지정합니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m wake.run --source synthetic --steps 10 --members 2 --seeds 17 --out runs/smoke
python -m wake.run --source cylinder --device cpu --out runs/local-01
python scripts/verify.py runs/local-01 --replay
```

`synthetic`은 설치와 실행 경로를 확인하는 합성 파형입니다. `cylinder`는 실제 수치해석 파일을 가져오며 다운로드 실패 시 합성 데이터로 바꾸지 않습니다. 소스를 고친 뒤 `python scripts/build_notebook.py`를 실행하면 노트북도 갱신됩니다.

## 결과 파일 읽기

| 파일 | 용도 |
|---|---|
| `summary.csv`, `tradeoff.png` | 관측 예산별 시드 평균과 표준편차, 오차 곡선 |
| `validation.csv`, `test.csv` | 시드별 검증·시험 오차와 목표 달성 여부. `chosen_on_val`은 검증에서 선택된 예산 또는 중단 규칙을 가리킵니다. |
| `predictions.csv`, `sensors.csv` | 프레임별 정답·예측·관측 순서. 공백으로 구분된 행동 번호를 센서 좌표 및 성분에 대응시킵니다. |
| `manifest.json`, `training.csv` | 버전, 해시, 시간 분할, 학습 통계, 중단 임계값, 학습 손실과 소요 시간 |
| `model-시드.pt` | 앙상블·GRU 가중치, 릿지 계수, 정규화 및 정책 설정. 학습을 끝낸 뒤 저장합니다. |

[동봉한 Colab 결과](benchmarks/colab-cpu)는 `python3 scripts/verify.py benchmarks/colab-cpu`로 추가 설치 없이 점검할 수 있습니다. 가중치는 실행 결과에만 포함합니다. `--replay`는 해당 결과 폴더의 가중치를 불러와 예측과 행동 로그를 다시 대조합니다.

## 코드를 확장할 때

- `wake/data.py`에서 목표 영역과 후보 센서의 위치, 시간 분할을 정의합니다.
- `wake/model.py`에서 과거 입력을 처리하는 GRU, 집합 인코더, 관측값 예측기, 학습 손실을 변경합니다.
- `wake/policy.py`에 정책을 추가할 때는 `decide` 안에서 예측값과 이미 관측한 마스크만 사용합니다. 실제 값은 행동이 정해진 뒤 `Reader`를 통해 읽습니다.
- `wake/baselines.py`, `wake/experiment.py`, `wake/report.py`에서 기준선, 채점 절차, 시각화를 각각 관리합니다.
- `tests/test_protocol.py`는 시간 경계, 중복 관측, 마스크, 중단 이후 읽기, 미관측값 변조, 목표 기반 선택을 검사합니다.
