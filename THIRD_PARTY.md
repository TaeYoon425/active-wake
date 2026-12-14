# Code, data and attribution

The original software, tests and notebook code in this project are distributed under the [Apache License 2.0](LICENSE). The SPDX identifier is `Apache-2.0`.

## Cylinder calculation in v0.3

The simulator generates its flow fields locally. The optional validation script fetches the [FEATFLOW reference archive](https://wwwold.mathematik.tu-dortmund.de/~featflow/media/dfg_bench2new_2d/20141124_dfg_bench2_official.zip) from the [TU Dortmund DFG 2D-2 benchmark](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html). It checks SHA-256 `08db59605b2f60efc512d2bbc79628ea5d1cc720c0986938a16920884a0215be` and reads the level 6, dt4 force and point series in memory. The repository reports aggregate comparisons. The source archive remains with its publisher.

## Legacy replay experiments

The v0.1 and v0.2 sensing experiments download [cylinder_nektar_wake.mat](https://github.com/maziarraissi/PINNs/blob/932f50a2d8ef4e80d1456bbae6887a73ff5166ef/main/Data/cylinder_nektar_wake.mat) from [maziarraissi/PINNs](https://github.com/maziarraissi/PINNs). The file is pinned to a commit and verified with SHA-256 `99d9e1f9da7d2dff113ff2723373237b455e2de6c6747ac681846fe86fbba3d0`. The repository includes our benchmark logs, predictions and plots. The original MAT file and fitted model checkpoints stay outside Git.

Third-party data, measurements from external data, trained weights and dependencies retain their respective terms. Check the source providers' terms before redistributing data or model files.

[NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) · [Matplotlib](https://matplotlib.org/) · [PyTorch](https://pytorch.org/) · [Google Colab CLI](https://github.com/googlecolab/google-colab-cli)
