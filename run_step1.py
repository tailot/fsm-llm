"""Pipeline completa dello Step 1 (SPEC §7): training + valutazione.

Uso:
    python run_step1.py                 # training di default + valutazione
    python run_step1.py -- --epochs 5   # opzioni passate al training (dopo il separatore)
"""

import sys

from fsm_llm.evaluate import main as eval_main
from fsm_llm.train import main as train_main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    train_main(argv)
    eval_main([])