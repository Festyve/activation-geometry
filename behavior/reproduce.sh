#!/bin/sh
# Rebuild every summary from the released numeric tables and masked ratings.
# From the repository root, run: sh behavior/reproduce.sh
set -eu
python -m unittest discover behavior -t .
python -m behavior.ceiling forecast qwen mistral
python -m behavior.analyze
python -m behavior.ceiling evaluate qwen mistral
python -m behavior.audit agreement
python -m behavior.native_analysis
python -m behavior.decisions
python -m behavior.stress
python -m behavior.repeatability
python -m behavior.read_answers tally
python -m behavior.chart
python -m behavior.verify
