"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import sys

from seeing_dark.experiment import read_experiment, run_experiment

experiment = read_experiment(sys.argv[1])
run_experiment(experiment)
