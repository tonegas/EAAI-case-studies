#!/bin/sh
# The whole Ferrari 250 LM study from scratch: datasets, every run of experiments.py, tables, steady-state analysis
# and figures. Replaces the delivered results (runs/). Several hours on a multi-core machine.
set -e
cd "$(dirname "$0")"
python build_datasets.py
rm -rf runs/models runs/single_track runs/handling runs/runs.csv
python experiments.py all
python summarize.py
python handling_diagram.py
python paper/plot_paper.py
