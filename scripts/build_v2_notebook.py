"""Bundle visible code cells from the repository without any account credentials."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"notebooks"/"ActiveWake_v2.ipynb"


def build():
    cells = []

    def add(kind, text, **metadata):
        cell = dict(cell_type=kind, metadata=metadata, id=f"v2-{len(cells):03}",
                    source=text.strip("\n").splitlines(True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("markdown", """
# Active Wake 0.2 · 위상 기반 센싱과 2차원 유체 시뮬레이션

**런타임 → 모두 실행**으로 시작합니다. CPU를 사용합니다. 3단계는 주기 경계의 유체 방정식을 풉니다. 4단계는 별도의 실린더 후류 시계열로 관측 정책을 평가하고, 3개 유동에서 계산 속도를 비교합니다. 두 실험의 유동과 평가 지표가 다릅니다.

소스는 이 노트북에 포함돼 있습니다. [프로젝트](https://github.com/TaeYoon425/active-wake) · [코드 라이선스 Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) · [외부 데이터](https://github.com/maziarraissi/PINNs/blob/932f50a2d8ef4e80d1456bbae6887a73ff5166ef/main/Data/cylinder_nektar_wake.mat)

전체 벤치마크에는 공개 데이터 다운로드가 필요합니다. 계산기만 실행하려면 아래 FULL을 끄세요. 실행할 때마다 별도 임시 폴더를 사용합니다.
""")
    add("code", """
# @title 1. 유동과 실행 범위
CASE = "shear" # @param ["shear", "merger", "decay", "taylor"]
FULL = True # @param {type:"boolean"}
REPEATS = 3 # @param {type:"integer"}
import os, sys, tempfile, subprocess, json, csv, shutil
from pathlib import Path
from uuid import uuid4
from IPython.display import display, Image
ROOT = Path(tempfile.mkdtemp(prefix="active-wake-v2-"))
os.chdir(ROOT)
for name in ("wake", "scripts", "tests"):
    Path(name).mkdir()
def run(*args):
    env = os.environ.copy()
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = "1"
    subprocess.run([sys.executable, "-u", *map(str, args)], cwd=ROOT, check=True, env=env)
print("실행 폴더", ROOT)
""")
    add("markdown", """
## 2. 실행 코드
각 모듈을 펼치면 코드를 확인하고 수정할 수 있습니다. 모듈을 고친 뒤에는 해당 셀과 이어지는 실험 셀을 다시 실행하세요.
""", collapsed=True)
    paths = [*sorted((ROOT/"wake").glob("*.py")), *sorted((ROOT/"tests").glob("*.py")),
             ROOT/"scripts"/"audit_v2.py"]
    for file in paths:
        add("code", "%%writefile "+file.relative_to(ROOT).as_posix()+"\n"+file.read_text(),
            jupyter={"source_hidden": True})
    add("markdown", """
## 3. 2차원 비압축성 나비에–스토크스 계산
고주파 대역에서 와도 변화가 감지되면 전체 격자의 해상도를 조절합니다. 경계는 두 방향 모두 주기적입니다. 와도 그림의 각 패널은 색 범위가 다르므로 크기를 비교할 때는 색상 막대를 확인하세요.
""")
    add("code", """
run("-m", "unittest", "discover", "-s", "tests")
bundle = ROOT / ("outputs-" + uuid4().hex[:6])
demo = bundle/"simulation"
run("-m", "wake.simulate", "--case", CASE, "--out", demo)
display(Image(filename=str(demo/"vorticity.png"), width=1050))
state = json.loads((demo/"run.json").read_text())
print("최대 CFL", round(state["max_cfl"], 4), "  계산 시간", round(state["seconds"], 3), "초")
""")
    add("markdown", """
## 4. 예측 정확도와 계산 속도 비교

왼쪽 그래프는 과거값 6개와 추가 관측 2개로 5프레임 뒤의 평균 횡방향 속도를 예측한 오차입니다. 같은 시험 구간에서 시드만 바뀝니다. 오른쪽은 세 유동에서 격자 크기가 변하는 과정과 실행시간 비율을 보여 줍니다.

속도 0.1%, 와도 0.5%의 최대 상대오차 조건을 동시에 통과한 고정 격자 중 가장 빠른 경우를 기준으로 사용합니다. 속도 배수가 1을 넘어야 적응형 계산이 더 빠릅니다. 실행 환경에 따라 결과가 달라질 수 있습니다.
""")
    add("code", """
if FULL:
    benchmark = bundle / ("comparison-" + uuid4().hex[:6])
    run("-m", "wake.benchmark", "--out", benchmark, "--repeats", REPEATS)
    run("scripts/audit_v2.py", benchmark, "--replay")
    display(Image(filename=str(benchmark/"comparison.png"), width=1100))
    with (benchmark/"summary.csv").open() as f:
        for row in csv.DictReader(f):
            print(f"{row['method']:18s} 평균 NRMSE {float(row['nrmse']):.4f}   추가 관측 {float(row['mean_extra']):.2f}개")
""")
    add("markdown", """
## 5. 적응형 격자와 관측 기록 확인
격자가 언제 커지고 줄었는지 확인합니다. 관측 순서는 시험 정답과 분리한 뒤 저장한 기록입니다. FRAME의 시점은 현재 계산기의 시간축과 독립적인 후류 데이터의 프레임 번호입니다.
""")
    add("code", """
# @title 조회할 시험 프레임
FRAME = 177 # @param {type:"slider", min:166, max:194, step:1}
import numpy as np
with np.load(demo/"spectra.npz") as f:
    sizes = f["sizes"]
    for j in np.r_[0, np.flatnonzero(np.diff(sizes))+1]:
        print(f"스텝 {j:3d}  격자 {sizes[j]} × {sizes[j]}")
if FULL:
    with (benchmark/"observations.csv").open() as f:
        chosen = next(r for r in csv.DictReader(f) if int(r["frame"])==FRAME
                      and r["method"]=="phase_active" and r["seed"]=="17")
    with np.load(benchmark/"phase.npz") as model:
        for a in chosen["actions"].split():
            x, y, component = model["layout"][int(a)]
            print(f"프레임 {FRAME}  x={x:.2f}, y={y:.2f}, 성분 {'uv'[int(component)]}")
        value = float(chosen["predicted_z"])*model["std"][-1]+model["mean"][-1]
        print(f"프레임 {FRAME+5}의 예측 평균 v  {value:.5f}")
""")
    add("markdown", """
## 6. 결과 저장
ZIP에는 수치해석 결과와 진단값, 그래프가 들어갑니다. 전체 비교를 실행하면 학습한 위상 모델과 관측 로그도 포함됩니다.
""")
    add("code", """
archive = shutil.make_archive(str(bundle), "zip", bundle)
try:
    from google.colab import files
except ImportError:
    print(archive)
else:
    files.download(archive)
""")
    return {"cells": cells, "nbformat":4, "nbformat_minor":5, "metadata":{
        "kernelspec":{"name":"python3", "display_name":"Python 3", "language":"python"},
        "language_info":{"name":"python"}, "colab":{"name":OUT.name, "provenance":[]}}}


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
