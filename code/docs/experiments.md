# Experiments

## Local training

[LinearModel::train_and_get_update](../src/model/linear_model.cpp), its header and the vector utilities are unchanged from revision `1096813`. All three files are included here. The experiment driver sets the initial weights and the order of the examples. Each client starts from the same global model in a given round.

The network has 16 hidden ReLU units and ten outputs. It has 12,730 parameters for MNIST and Fashion-MNIST and 49,338 for CIFAR-10. Clients make one pass through 100 examples at a learning rate of 0.01. In each of five partitions, we reserve 1,000 examples for the public reference and another 1,000 for estimating individual contributions. The reference uses 128 public examples at the updated global model.

[benchlib.py](../experiments/benchlib.py) implements the data partitions, sparse projection, cosine score and payment rule. With a unit budget, a client with score `z` receives a share proportional to `max(z - 0.1, 0)`. If every weight is zero, the budget remains unspent. Scores are rounded to six decimal places before settlement. The older prototype used a projection norm and estimates for some timing components. None of its scores or timings enter this release.

## Files and results

The [archive](../records/measurements.zip) contains 225 CSV files and 27 JSON files under `raw/`. The [manifest](../records/SHA256SUMS.txt) gives their individual checksums. The report can be regenerated from the archive alone. The CSV files under `records/summary/` are convenient extracts of that report.

| Result | Experiment code | Raw records | Report files |
| --- | --- | --- | --- |
| Scores and reward shares, Figs. 6 and 7 | [service_eval.py](../experiments/service_eval.py) | `*_mixed_*.csv` | `mixed.csv`, `MNIST_example.csv` |
| Rankings and eligibility | [service_eval.py](../experiments/service_eval.py), [audit.py](../experiments/audit.py) | `*_honest_*.csv`, `*_audit_*.csv` | `rank.csv`, `baseline.csv`, `near.csv` |
| Sequential rounds, Fig. 8(a) | [roundbench.py](../experiments/roundbench.py), [fifty.py](../experiments/fifty.py) | `bench_*.json` | `times.csv`, `TSC-Fig8.pdf` |
| Consistency proof, Fig. 8(b) | [dimension.py](../experiments/dimension.py), [proofblock.c](../src/proofblock.c) | `dim_*.json` | `dimension_summary.csv`, `TSC-Fig8b.pdf` |
| Participation and accuracy, Fig. 9 | [service_eval.py](../experiments/service_eval.py), [sensitivity.py](../experiments/sensitivity.py) | `*_policy_*.csv`, `*_sensitivity_*.csv` | `participation.csv`, `action_pooled.csv` |
| Update inference, Fig. 10 | [release_stats.py](../experiments/release_stats.py) | `*_disclosure_*.csv` | `release.csv`, `release20.csv` |
| Reconstruction, Fig. 11 | [audit.py](../experiments/audit.py) | `*_probe_*.csv` | `reconstruction.csv` |

The first digit of an experimental CSV file identifies the dataset. The values 0, 1 and 2 denote MNIST, Fashion-MNIST and CIFAR-10, respectively. Client indices start at zero in the records and at one in the paper. Rounds start at one. Seeds 1 through 5 determine the data partitions. The four projection dimensions are 32, 64, 128 and 256. Each column has four nonzero entries.

The mixed cohort contains five clients of each type. For the ranking experiments, all clients train on their own non-IID data. The ranking comparison uses held-out loss. Correlations with constant input are left undefined. The participation experiment varies costs, the number of consecutive nonpositive payoffs before switching actions and the source of public updates. Fig. 10 uses the paired disclosure records computed by `release_stats.py`.

## Timing measurements

The experiments use Python 3.12 and the versions in [requirements.txt](../requirements.txt). The reported timings were collected on an Intel Core Ultra 7 356H under Windows. The C and C++ components were compiled with Zig 0.15.2. Elapsed times, memory use and freshly generated protocol values vary across runs. All signing, verification and settlement take place locally.

**Fig. 8(a).** The sequential experiment uses the 170 coordinates of the output layer on MNIST, ternary updates, a projection dimension of 32 and 60 proof repetitions. Each client count has three independent trials. The timer starts after key preparation and local training. It includes encryption, admission, aggregation, threshold decryption and its verification, evaluation, proof generation, verification, signatures and settlement. The total is the elapsed time measured by the driver. An independently sampled local beacon supplies the public randomness. The code measures no live blockchain transactions.

**Fig. 8(b).** [dim_inputs.py](../experiments/dim_inputs.py) regenerates the first round for seeds 1, 2 and 3. It checks all 20 projected scores per partition against the corresponding training records. The benchmark uses client 0 and the associated reference. The three smaller dimensions retain the last 170, 1,000 or 5,000 coordinates of the MNIST update and reference. The two full lengths cover MNIST and CIFAR-10. The projection dimension is 128.

Each trial starts with an encrypted update and a public matrix. It measures setup, mask sampling, proof generation and verification. The packed implementation calls the same group operations as the Python reference with 12 workers. The driver checks interoperability before the sweep. The proof size counts the commitments and responses for every coordinate and all 60 repetitions. The summary reports the mean time, sample standard deviation and maximum peak working set across the three runs. The archive contains timing records and digests. The fresh experiment generates and verifies the actual proofs.

## Datasets

The [dataset loader](../experiments/datasets.py) downloads the original compressed files into `data/` on demand and checks them against the SHA-256 digests of the files used in the experiments. An existing cache can be selected with `python run.py replay --data PATH --offline`. Place the following files directly in that directory.

| Dataset | Files |
| --- | --- |
| [MNIST](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) | `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz` |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | The four corresponding archives with `-fm` appended to each file name, e.g. `train-images-idx3-ubyte.gz-fm` |
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | `cifar-10-binary.tar.gz` |

`rounds` uses MNIST alone. `dimension` uses MNIST and CIFAR-10. `replay` and `repeat` use all three datasets. The datasets and compiled libraries are excluded from the repository. Each run has its own directory under `results/`. To compare times across machines, keep the archived records separate from fresh measurements.
