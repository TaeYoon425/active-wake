"""Generate an inspectable, standalone notebook from the tested source files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "ActiveWake.ipynb"


def build():
    cells = []

    def add(kind, source, **meta):
        cell = dict(cell_type=kind, id=f"wake-{len(cells):02d}", metadata=meta,
                    source=source.strip("\n").splitlines(keepends=True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("markdown", """
# Active Wake · 적은 관측으로 실린더 후류 예측하기

과거 기준 센서값 6개를 읽고 현재 어느 위치에서 **u** 또는 **v**를 읽을지 선택합니다. 목표는 하류 220개 점의 5프레임 뒤 평균 횡방향 속도입니다.

Colab에서 **런타임 → 모두 실행**을 선택하세요. 기본값은 CPU로 수행한 5개 시드 실험입니다. 실험 코드가 노트북에 들어 있어 GitHub 토큰이나 Google Drive 연결이 필요 없습니다. [원본 파일](https://github.com/maziarraissi/PINNs/blob/932f50a2d8ef4e80d1456bbae6887a73ff5166ef/main/Data/cylinder_nektar_wake.mat)은 첫 실행에서 내려받고 해시를 확인합니다.

원본은 하나의 수치해석 시계열입니다. 시드별로 잡음과 학습 결과가 달라집니다. CFD 비용 절감이나 다른 유동에 대한 일반화는 이 실험의 측정 범위를 벗어납니다.
""")
    add("code", """
# @title 1. 실험 설정
SOURCE = "cylinder" # @param ["cylinder", "synthetic"]
STEPS = 400 # @param {type:"integer"}
SEEDS = [17, 37, 73, 101, 137] # @param {type:"raw"}
NOISE = 0.10 # @param {type:"number"}
EPSILON = 0.10 # @param {type:"number"}
DEVICE = "cpu" # @param ["cpu", "auto"]
import os, sys, tempfile, subprocess
from pathlib import Path
import torch, numpy, scipy, matplotlib
ROOT = Path(tempfile.mkdtemp(prefix="active-wake-"))
os.chdir(ROOT)
for folder in ("wake", "tests", "scripts"):
    Path(folder).mkdir()
print("작업 폴더", ROOT, " / PyTorch", torch.__version__)
""")
    add("markdown", """
## 2. 실험 코드
아래 셀은 새 임시 폴더에 파이썬 모듈을 씁니다. 각 셀을 펼쳐 소스를 확인할 수 있습니다. 수정한 모듈을 다시 쓰고 3단계부터 실행하면 새 결과 폴더가 생깁니다.
""", collapsed=True)
    sources = [*sorted((ROOT / "wake").glob("*.py")),
               *sorted((ROOT / "tests").glob("*.py")), ROOT / "scripts" / "verify.py"]
    for file in sources:
        name = file.relative_to(ROOT).as_posix()
        add("code", f"%%writefile {name}\n"+file.read_text(),
            cellView="form", jupyter={"source_hidden": True})
    add("markdown", """
## 3. 검증과 학습
시간축을 학습·검증·시험 순으로 분리합니다. 기준 센서의 과거값 외에 현재 최대 8개 값을 순차적으로 고릅니다. 모든 정책은 같은 모델을 공유하고 중단 기준은 검증 구간에서 정합니다.
""")
    add("code", """
def run(*args):
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True, cwd=ROOT)

run("-m", "unittest", "discover", "-s", "tests", "-v")
from uuid import uuid4
result = ROOT / ("run-" + uuid4().hex[:8])
run("-m", "wake.run", "--source", SOURCE, "--steps", STEPS, "--noise", NOISE,
    "--epsilon", EPSILON, "--device", DEVICE, "--seeds", *SEEDS, "--out", result)
run("scripts/verify.py", result, "--replay")
""")
    add("markdown", """
## 4. 관측 수와 오차
NRMSE는 시험 RMSE를 학습 구간 전체의 목표값 표준편차로 나눈 값입니다. 작을수록 좋습니다. 왼쪽 그래프의 청록색 띠는 시드 간 표준편차입니다. 점선과 주황색 마름모는 각각 목표 오차와 적응형 중단 결과입니다. 오른쪽 위에는 한 시드의 예측을, 아래에는 처음 선택한 센서의 빈도를 표시합니다.
""")
    add("code", """
import csv, json
from IPython.display import Image, display
def read_csv(name):
    with (result / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
summary = read_csv("summary.csv")
display(Image(filename=str(result / "tradeoff.png"), width=1050))
print("정책                평균 추가 관측    NRMSE   목표 달성 시드")
for r in summary:
    if r["budget"] in ("2", "stop"):
        print(f"{r['method']:16s} {float(r['extra']):10.2f}   {float(r['nrmse']):.4f}   "
              f"{r['seeds_meeting_target']}/{r['seeds']}")
""")
    add("markdown", """
## 5. 관측 순서 다시 보기
시드의 순번은 0부터 시작합니다. 프레임과 정책을 바꾸고 아래 셀만 다시 실행하세요. **adaptive**는 스스로 중단하므로 아래 예산 선택과 무관합니다. 표시되는 정답은 채점 후 저장한 값입니다.
""")
    add("code", """
# @title 예측 하나를 골라 관측 순서를 확인합니다
SEED_INDEX = 0 # @param {type:"integer"}
FRAME = 177 # @param {type:"slider", min:166, max:194, step:1}
METHOD = "goal" # @param ["fixed", "random", "uncertainty", "goal", "adaptive", "ridge"]
BUDGET = 2 # @param {type:"slider", min:0, max:8, step:1}
budget = "stop" if METHOD == "adaptive" else str(BUDGET)
sensors = read_csv("sensors.csv")
seed = SEEDS[SEED_INDEX]
row = next(r for r in read_csv("predictions.csv")
           if int(r["frame"]) == FRAME and int(r["seed"]) == seed
           and r["method"] == METHOD and r["budget"] == budget)
print(f"시드 {seed} · 기준 관측 6개 + 추가 관측 {row['extra']}개")
for j, a in enumerate(row["actions"].split(), 1):
    sensor = sensors[int(a)]
    print(f"{j}번째   x={float(sensor['x']):.2f}   y={float(sensor['y']):.2f}   "
          f"측정 성분 {sensor['component']}")
print(f"프레임 {row['target_frame']}의 평균 v   예측 {float(row['predicted']):.5f}   "
      f"정답 {float(row['actual']):.5f}")
""")
    add("markdown", """
## 6. 실험 결과 보관
세션이 끝나기 전에 ZIP을 저장하세요. CSV, 실행 설정, 그래프, 체크포인트가 포함됩니다. 원본 MAT 파일은 별도입니다.
""")
    add("code", """
import shutil
archive = shutil.make_archive(str(result), "zip", result)
try:
    from google.colab import files
except ImportError:
    print(archive)
else:
    files.download(archive)
""")
    return dict(cells=cells, nbformat=4, nbformat_minor=5, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "colab": {"name": "ActiveWake.ipynb", "provenance": []}})


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
