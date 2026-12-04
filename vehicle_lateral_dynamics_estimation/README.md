# Lateral vehicle dynamics of a Ferrari 250 LM: code and data

Code, data and trained models to reproduce the Ferrari 250 LM experiments of the paper:

**Model-Structured Neural Networks for Dynamics Learning of Physical Systems: A Compositional Modeling Approach with nnodely**

The yaw rate and the yaw angle of a Ferrari 250 LM are predicted from real telemetry (handwheel angle, speed,
longitudinal acceleration) over 25 s rollouts. The MSNN, built with [nnodely](https://github.com/tonegas/nnodely) 2,
is compared with an MLP, a GRU, a single-track model with a residual MLP (ST+MLP) and single-track models with linear
and Fiala tires. A version of the folder with the MSNN alone is in
[nnodely-applications](https://github.com/tonegas/nnodely-applications/tree/main/vehicle/vehicle_lateral_dynamics_estimation).

The networks run on the **JAX backend** of Keras 3 (`KERAS_BACKEND=jax`, set by the scripts), on CPU; the
single-track models are identified with SciPy.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12, nnodely 2.0.0, Keras 3.15.1, JAX 0.12.1 and SciPy 1.18.1. All commands are run from this
folder.

## Quick start

The trained models of the paper are included, so the results can be checked without training:

```bash
python summarize.py main                # tables of the metrics recorded in runs/runs.csv
python evaluate.py main                 # the same metrics, recomputed from the trained models
python handling_diagram.py              # steady-state analysis of the MSNN
python paper/plot_paper.py              # the figures of the paper, into paper/figs/
```

To train or identify a model:

```bash
python train.py msnn --seeds 0                          # the MSNN with the settings of config.yaml
python train.py msnn --seeds 0 --tag my_msnn --set msnn.past=5 train_horizon=100
python fit_single_track.py fiala_izz --starts 5         # single-track model with Fiala tires
```

`bash run_all.sh` repeats the whole study from scratch: every training and identification, the tables and the
figures. It takes several hours on a multi-core machine and replaces the delivered results.

## Studies

`experiments.py` lists every run of the paper, grouped by study, with its settings:

```bash
python experiments.py --list            # the runs and whether their results exist
python experiments.py sensitivity       # train the runs of a study that have no results
python experiments.py main --force      # train them again
```

| Study | Runs |
|---|---|
| `main` | MSNN, MLP, GRU, ST+MLP (10 seeds); single-track models, linear and Fiala |
| `ablation` | MSNN without scheduling or FIR filters, with scheduling on part of the variables, with a residual MLP |
| `sensitivity` | memory length, number and placement of the centres, FIR initialization, training horizon, integration |
| `handling` | MSNN odd in the steering (sensor offsets); Fiala fits with a bounded height of the centre of gravity |
| `data_efficiency` | MSNN, MLP, GRU and ST Fiala trained on 5 % to 100 % of the training data (10 seeds) |

## Files

| Path | Content |
|---|---|
| `config.yaml` | data, protocol and nominal settings of the networks; any value can be overridden with `--set` |
| `models/msnn.py` | the MSNN: FIR filters, fuzzy activations, local models, yaw-angle integration, and its variants |
| `models/mlp.py`, `models/gru.py`, `models/hybrid.py` | the MLP, GRU and ST+MLP networks |
| `models/single_track.py` | the single-track model with linear or Fiala tires and its identification |
| `models/common.py` | rollout and loss, data windows, training, metrics, saving and loading of the parameters |
| `train.py` | trains a network for one or more seeds |
| `fit_single_track.py` | identifies a single-track model |
| `experiments.py` | every run of the paper, by study |
| `summarize.py` | tables of the studies from `runs/runs.csv` |
| `evaluate.py` | metrics recomputed from the trained models |
| `handling_diagram.py` | steady-state handling diagram, understeer gradient and sensor offsets of the MSNN |
| `paper/plot_paper.py` | the figures of the paper (template `paper/utils_matplot.py`) |
| `build_datasets.py` | downloads and preprocesses the telemetry into `telemetries/` and `parameters/` |
| `run_all.sh` | the whole study, end to end |

## Data

The telemetry is the open dataset of the Stanford REVS Program, recorded at the 2014 Targa Sixty-Six event.
`build_datasets.py` downloads it, filters and resamples it at 20 Hz and keeps the samples above 10 m/s; the
processed runs are already in `telemetries/`:

- `training/` (2 runs), `validation/` (1 run), `test/` (1 run): the splits of every model;
- `extra/` (4 runs): used by no model, only for the measured steady states of the handling diagram.

`parameters/params.csv` holds the vehicle parameters, `parameters/data_info.csv` the ranges of the inputs that
place the centres of the MSNN and scale the inputs of the MLP and GRU.

## Results in `runs/`

- `runs/runs.csv`: one row of test metrics per run and seed (RMSE and R² of yaw rate and yaw angle, Total RMSE,
  parameters, training time);
- `runs/models/<run>/seed<k>.npz`: the trained parameters of each network, and `settings.yaml`, the settings to
  build it again (`train.load_trained` loads both);
- `runs/single_track/<run>/seed<k>.json`: the identified parameters of each single-track model;
- `runs/handling/`: the handling curves and the measured steady states written by `handling_diagram.py`.
