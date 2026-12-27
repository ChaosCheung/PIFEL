# PIFEL

**Privacy-Preserving Incentives with Verifiable Contribution Evaluation for Federated Learning Services**

This repository contains the local training code, experiment drivers and measurements for PIFEL. The [C++ training routine](src/model/linear_model.cpp) implements stochastic gradient descent for a two-layer neural network. The [training interface](src/trainer.cpp) sets the global weights and returns the update after one local epoch. The [evaluation code](experiments/benchlib.py) computes the cosine scores and divides the reward budget among eligible clients.

## Reproduce the reported results

Use Python 3.12 in a fresh environment. Run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python run.py check
python run.py report
```

After installation, both commands work offline with the [archived measurements](records/measurements.zip). The runner reads the archive directly and checks the SHA-256 digest of every file. The checks cover 90,000 individual payments, 12 round timings and 15 single-client measurements. Small tests also exercise the protocol operations on fresh inputs.

The report writes the figures to `results/report/figures/` and the tables to CSV files in `results/report/`. The file `values.json` contains the formatted table entries. Repeated runs use separate output directories. The [round timings](records/summary/times.csv) and [proof costs](records/summary/dimension_summary.csv) are also available as CSV files.

## Repeat the experiments

Compiling the local trainer requires a C++17 compiler. On 64-bit Windows, install Zig 0.15.2 with `python -m pip install ziglang==0.15.2` or place the Zig executable on the search path. On Linux the build uses `c++` and `cc`.

```sh
python run.py build
python run.py replay
```

The replay uses MNIST, Fashion-MNIST and CIFAR-10. It trains 20 clients for 20 rounds on each of five data partitions. At the default projection dimension of 128, it compares the full-dimensional scores, projected scores and payments for all 6,000 client updates with the archived records.

| Command | Experiment |
| --- | --- |
| `python run.py rounds` | Sequential computation for 5, 10, 15 and 50 clients, Fig. 8(a) |
| `python run.py dimension` | Generation and verification of one client's consistency proof at five update dimensions, Fig. 8(b) |
| `python run.py repeat` | All training, evaluation, participation, disclosure and timing experiments, followed by the report |

These commands download the required datasets on first use. To reuse a local cache, append `--data PATH --offline`. The [experiment notes](docs/experiments.md) give the file names, parameters and mapping from measurements to figures.

The training experiments evaluate projected updates directly. We measure cryptographic operations separately. Fig. 8(a) covers a local round with 170 output-layer coordinates. Fig. 8(b) includes full-model updates and measures only the consistency proof. The timings exclude network transmission and blockchain consensus.
