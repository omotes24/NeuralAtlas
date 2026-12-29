# law.py -- paths of the figures: the measured values are read from ../results, the TikZ sources go to out/figs, the tables and the numbers to out
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = f"{HERE}/../results"; OPEN = f"{HERE}/out"; FIG = f"{OPEN}/figs"
os.makedirs(f"{FIG}/img", exist_ok=True)
def write(path, text): open(path, "w", encoding="utf8").write(text)
