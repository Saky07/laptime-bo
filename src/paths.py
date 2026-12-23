"""
Project paths — resolved relative to this file, so scripts work no matter which
directory you run them from (e.g. from the repo root OR from inside src/).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")

os.makedirs(RESULTS, exist_ok=True)   # ensure the output dir exists
