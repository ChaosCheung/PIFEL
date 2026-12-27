# PIFEL

**Privacy-Preserving Incentives with Verifiable Contribution Evaluation for Federated Learning Services**

The [code directory](code/) contains the local training implementation, evaluation scripts and measurements for PIFEL.

- [Local SGD in C++](code/src/model/linear_model.cpp)
- [Contribution scores and reward allocation](code/experiments/benchlib.py)
- [Experimental setup and results](code/docs/experiments.md)
- [Instructions for repeating the experiments](code/README.md)

## Reproduce the figures and tables

From the root of a local copy, run the following commands in a Python 3.12 environment.

```sh
cd code
python -m pip install -r requirements.txt
python run.py check
python run.py report
```

The report uses the archived measurements. Training from scratch and running new timing experiments are described in [code/README.md](code/README.md).
