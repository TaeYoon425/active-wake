# Active Wake 0.2.0

**적게 관측해도 실린더 후류를 예측할 수 있을까? 유동이 매끄러워지면 실제 계산량도 줄일 수 있을까?** 두 질문을 별도의 실험으로 검증합니다.

| 모듈 | 작동 방식 | 검증 범위 |
|---|---|---|
| [위상 기반 능동 관측](wake/phase.py) | 과거값 6개로 가능한 와류 위상을 추정하고, 미래 예측이 다른 위상들을 구분할 위치와 속도 성분을 고릅니다. | 실린더 후류에서 5프레임 뒤 하류 평균 횡방향 속도 예측 |
| [2차원 CFD](wake/solver.py) | 와도장의 고주파 성분과 변화율을 관찰해 전체 푸리에 격자의 크기를 조절합니다. | 주기 경계의 비압축성 나비에–스토크스 방정식, 외력과 평균 유속 0 |

[Colab 노트북](notebooks/ActiveWake_v2.ipynb) · [설계와 수식](METHOD_V2.md) · [기존 GRU 실험](V1.md) · [실험 기록](benchmarks/v2) · [Apache-2.0](LICENSE)

## 실행하기

[독립 실행 노트북](notebooks/ActiveWake_v2.ipynb)을 내려받아 [Colab](https://colab.research.google.com/)의 **파일 → 노트 업로드 → 런타임 → 모두 실행**을 선택합니다. 소스가 들어 있어 GitHub 토큰은 필요 없습니다. `FULL=False`로 설정하면 후류 데이터 다운로드와 전체 성능 비교를 생략하고 선택한 유동을 계산합니다.

### Mac에서 Colab CLI 사용하기

```bash
gh repo clone TaeYoon425/active-wake
cd active-wake
colab sessions
python3 scripts/colab_run.py --v2 --output runs/colab-01 -- --repeats 3
```

[Colab CLI](https://github.com/googlecolab/google-colab-cli) 0.8.1로 검증했습니다. 새 CPU 세션에 파이썬 소스와 테스트, 설정을 전송하고 결과를 받아 해당 세션을 닫습니다. 미커밋 소스도 반영됩니다. GitHub 토큰과 원본 데이터는 전송하지 않습니다. `--v2`를 생략하면 기존 GRU 실험을 실행합니다. `--output`은 매번 새 폴더를 지정합니다.

### 로컬 패키지 설치와 시뮬레이션

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
active-wake --case shear --out runs/shear
active-wake --case shear --fixed 192 --out runs/shear-fixed
```

`merger`, `decay`, `shear`, `taylor`를 지원합니다. `--initial start.npy`로 평균이 0인 실수 와도장 `[N,N]`을 지정할 수도 있습니다. 각 방향은 0 이상 2π 미만이며 배열 축은 `[y,x]`입니다. 짝수 격자를 사용하세요. 시간 간격은 `--dt`, 점성계수는 `--viscosity`, 출력 주기는 `--save-every`로 조절합니다.

- `final.npz`에 격자 좌표 `x`, 속도 `u,v`, 와도 `vorticity`, 시간 `t`를 저장합니다. y축은 x축과 같은 좌표를 씁니다.
- `diagnostics.csv`에서 시각별 격자 크기, 평균 운동 에너지와 엔스트로피를 확인할 수 있습니다.
- `spectra.npz`에 각 스텝의 격자 크기와 출력 시점별 푸리에 계수를 저장합니다. `run.json`에는 실행시간, 계산점 수, 최대 CFL이 있습니다.

![전단층의 0, 2, 4 시점 와도](benchmarks/v2/shear.png)

각 패널은 별도의 색 범위를 사용합니다. 전단층 예시에서 격자는 192²에서 96²까지 줄었다가 미세구조가 생기면서 다시 192²로 커집니다.

### 전체 실험과 검증

```bash
python -m pip install -e '.[benchmark]'
python -m unittest discover -s tests -v
active-wake-bench --smoke --out runs/smoke
active-wake-bench --out runs/full --repeats 3
python scripts/audit_v2.py runs/full --replay
```

`--smoke`는 합성 파형과 Taylor–Green 와류를 사용하는 설치 점검용입니다. 전체 실험은 [공개 후류 데이터](https://github.com/maziarraissi/PINNs/blob/932f50a2d8ef4e80d1456bbae6887a73ff5166ef/main/Data/cylinder_nektar_wake.mat)를 받아 해시를 대조합니다. PyTorch는 기존 모델의 재학습과 전체 비교에 필요합니다. 단독 CFD와 저장한 위상 모델의 추론은 NumPy·SciPy로 동작합니다. 그림을 만들 때는 Matplotlib도 필요합니다.

## 측정 결과

### 미래 예측

시드 5개, 각 시드에 같은 29개 시험 창, 동일한 과거 기준 센서값 6개와 추가 관측 2개를 사용했습니다. 센서 잡음의 표준편차는 각 신호의 학습 표준편차의 10%로 가정했습니다. NRMSE는 시험 RMSE를 학습 목표 표준편차로 나눈 값입니다. 값이 작을수록 정확합니다.

| 방법 | 시험 NRMSE 평균 ± 시드 표준편차 | Colab 29개 창당 시간 |
|---|---:|---:|
| 기존 GRU 능동 선택 | 0.0933 ± 0.0234 | 13.43 ms |
| 기존 GRU 고정 배치 | 0.0740 ± 0.0204 | 13.40 ms |
| 릿지 회귀 고정 배치 | 0.0832 ± 0.0130 | 0.14 ms |
| 새 위상 모델과 기존 고정 위치 | 0.0400 ± 0.0045 | 2.07 ms |
| 새 위상 모델과 새 고정 위치 | 0.0300 ± 0.0074 | 2.03 ms |
| **새 위상 모델과 능동 선택** | **0.0268 ± 0.0022** | **5.89 ms** |

기존 고정 GRU 대비 평균 오차는 63.7%, 새 고정 위상 모델 대비 10.6% 감소했습니다. 새 고정 방식은 능동 방식보다 추론이 빠릅니다. 개별 시드에서는 두 방식의 정확도 순위가 뒤바뀝니다. 같은 유동에 별도로 3단계의 잡음과 30개 시드를 적용한 [추가 비교](benchmarks/v2/colab/noise.csv)에서 능동 선택이 90회 중 77회 앞섰습니다.

중단 규칙을 켜면 추가 관측을 평균 0.48개 사용했고 NRMSE는 0.0340이었습니다. 검증에서 정한 0.04 기준을 시험에서 5개 시드 중 4개가 만족했습니다. 이 실험은 예산을 고정한 위 표와 따로 해석합니다.

### 실제 계산 속도

12개의 고정 격자 중 속도장 최대 상대오차 0.1% 이하, 와도장 최대 상대오차 0.5% 이하를 동시에 만족한 가장 빠른 경우를 기준으로 삼았습니다. 각 환경에서 같은 계산기를 사용해 3회 중앙시간을 비교했습니다. 1보다 큰 배수가 속도 향상을 뜻합니다.

| 유동 | Colab 고정 → 적응형 | Colab 배수 | Mac 노트북 배수 | Colab 계산점 감소 |
|---|---:|---:|---:|---:|
| 와류 병합 | 0.590 → 0.610초 | 0.97× | 1.43× | 29.9% |
| 감쇠 유동 | 1.081 → 0.551초 | 1.96× | 1.90× | 57.7% |
| 전단층 말림 | 3.444 → 2.143초 | 1.61× | 1.32× | 10.8% |

첫 Colab 비교에서 와류 병합은 계산점이 줄었지만 시간은 약 3.3% 늘었습니다. 플랫폼별로 가장 빠른 고정 해상도가 달랐습니다. 더 촘촘한 320² 기준해로 실시한 [추가 수렴 검사](benchmarks/v2/convergence.csv)에서도 적응형 세 사례는 오차 기준을 통과했습니다.

![새 관측 알고리즘과 유체 계산기의 Colab 비교](benchmarks/v2/colab/comparison.png)

[Colab 원자료](benchmarks/v2/colab) · [Mac 노트북 원자료](benchmarks/v2/mac) · [고정 해상도별 오차](benchmarks/v2/colab/flow.csv)

### 실행 순서를 바꾼 후속 검사

첫 Colab 비교에서 선택된 격자 크기를 고정하고, 새 Colab CPU 세션에서 고정형과 적응형의 선후를 번갈아 바꿔 10쌍씩 측정했습니다. 각 쌍에서 고정 시간을 적응 시간으로 나눈 비율의 중앙값과 사분위 범위를 보고합니다. 새 환경에서 고정 격자 12종을 다시 최적화하지는 않았습니다.

| 유동 | 고정 격자 | 배수 중앙값 | 25–75% 구간 | 적응형이 빨랐던 횟수 |
|---|---:|---:|---:|---:|
| 와류 병합 | 84² | 1.39× | 1.33–1.45× | 10/10 |
| 감쇠 유동 | 128² | 2.03× | 1.97–2.16× | 10/10 |
| 전단층 말림 | 180² | 1.18× | 1.13–1.29× | 8/10 |

[짝별 실행시간](benchmarks/v2/paired/pairs.csv) · [추가 측정 요약](benchmarks/v2/paired/paired_summary.csv) · [실행 코드](scripts/paired.py)

와류 병합에서 첫 비교와 후속 검사의 속도 순위가 달랐습니다. 시간 수치는 실행 환경에 민감하며 모든 유동에서 일정한 가속을 보장하지 않습니다.

## 모델 연결과 재현

실험 폴더의 `phase.npz`를 불러오면 학습 데이터와 같은 위치의 실제 측정값을 넘길 수 있습니다. 아래는 원자료 위에서 해당 인터페이스를 시험하는 예시입니다.

```python
from wake.data import load
from wake.phase import WakePredictor

series = load("cylinder", "data")
model = WakePredictor.load("runs/full/phase.npz")
t = 177
history = series.history[None, t-6:t]
trace = model.predict(history, lambda rows, ids: series.probes[t, ids], budget=2)
print(model.layout[trace.actions[0]])    # x, y, 0=u 또는 1=v
print(t + model.lead, trace.at_stop())   # 원래 단위로 환산한 예측
```

사용자 측정으로 바꾸려면 `history`에 원래 단위의 과거 횡방향 속도를 넣고, `read(rows, ids)`가 요청된 행과 센서마다 스칼라 하나씩 반환하도록 구현합니다. 센서 위치, 시차, 주기 또는 유동 조건이 달라지면 다시 적합하고 검증해야 합니다.

```bash
python scripts/audit_v2.py benchmarks/v2/colab
python scripts/audit_v2.py benchmarks/v2/mac
python scripts/convergence.py --out runs/convergence.csv
python3 scripts/colab_run.py --paired --output runs/paired -- --pairs 10
python scripts/build_v2_notebook.py
```

`scripts/audit_v2.py`는 모듈 해시, 예측 로그, 오차, 측정 수와 시간 집계를 점검합니다. `--replay`는 모델 파일이 들어 있는 실행 결과 폴더에서 사용합니다. 코드 수정 뒤에는 노트북을 다시 생성하세요.

## 지원 범위와 라이선스

이 버전은 연구 프로토타입입니다. 센싱 실험은 하나의 지배적 주기가 있는 후류를 가정합니다. CFD의 해상도 변경 단위는 전체 영역입니다. 실린더 벽면 경계, 3차원 난류, 공간 국소 격자 세분화, 압력·양력·항력 계산은 지원하지 않습니다. 기존 시험 구간을 다시 사용했으므로 새 레이놀즈 수나 다른 초기조건에서 성능을 따로 검증해야 합니다.

프로젝트 코드는 [Apache License 2.0](LICENSE)으로 제공합니다. 저장소는 비공개 상태입니다. [외부 데이터와 의존성 안내](THIRD_PARTY.md)를 함께 확인하세요.
