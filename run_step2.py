"""Pipeline completa dello Step 2 (SPEC §7): scale-up + BPE + QAT + distillazione + export.

Passi (ognuno in un processo separato, così la memoria GPU si libera tra i passi):

  1. tokenizer BPE sul corpus sintetico        -> assets/bpe256.json (saltato se già presente)
  2. training baseline step2 + QAT             -> checkpoints/step2[_s{seed}].pt
  3. distillazione da teacher forte, T=2       -> checkpoints/step2_kd[_s{seed}].pt
  4. valutazione baseline e KD (4 domini)      -> checkpoints/*_results.json
  5. export INT8 + verifica di qualità         -> checkpoints/step2_int8[_s{seed}].pt

Il BPE è addestrato una volta sola sul corpus seed 1234 (è un asset del progetto,
committato in ``assets/``): i run multi-seed riutilizzano lo stesso tokenizer.

Uso:
    python run_step2.py                # seed 1234, pipeline completa
    python run_step2.py 42             # seed diverso (run multi-seed)
    python run_step2.py --skip-kd      # salta un passo (vedi --help)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))


def run(module: str, extra: list[str]) -> None:
    cmd = [sys.executable, "-m", module, *extra]
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=_ROOT)


def main() -> None:
    ap = argparse.ArgumentParser(description="FSM-LLM — pipeline Step 2")
    ap.add_argument("seed", type=int, nargs="?", default=1234, help="seed del run (default 1234)")
    ap.add_argument("--epochs", type=int, default=25, help="epoche di training del baseline")
    ap.add_argument("--kd-epochs", type=int, default=20, help="epoche di training della distillazione")
    ap.add_argument("--teacher-epochs", type=int, default=40, help="epoche di training del teacher")
    ap.add_argument("--skip-bpe", action="store_true", help="non (ri)addestrare il tokenizer BPE")
    ap.add_argument("--skip-train", action="store_true", help="non allenare il baseline")
    ap.add_argument("--skip-kd", action="store_true", help="non fare la distillazione")
    ap.add_argument("--skip-eval", action="store_true", help="non valutare")
    ap.add_argument("--skip-export", action="store_true", help="non esportare in INT8")
    args = ap.parse_args()

    s = args.seed
    suffix = "" if s == 1234 else f"_s{s}"
    base_ckpt = os.path.join("checkpoints", f"step2{suffix}.pt")
    kd_ckpt = os.path.join("checkpoints", f"step2_kd{suffix}.pt")
    bpe_path = os.path.join("assets", "bpe256.json")

    # Flag comuni a training e distillazione: scale step2, tokenizer BPE, QAT
    student_flags = ["--scale", "step2", "--tokenizer", "bpe", "--bpe-path", bpe_path, "--qat"]

    if not args.skip_bpe and not os.path.exists(bpe_path):
        run("fsm_llm.bpe", ["--target", "256", "--seed", "1234", "--out", bpe_path])

    if not args.skip_train:
        run("fsm_llm.train", [*student_flags, "--seed", str(s),
                              "--epochs", str(args.epochs), "--out", base_ckpt])

    if not args.skip_kd:
        run("fsm_llm.distill", [*student_flags, "--seed", str(s), "--teacher", "forte",
                                "--teacher-epochs", str(args.teacher_epochs),
                                "--temperature", "2.0", "--epochs", str(args.kd_epochs),
                                "--out", kd_ckpt])

    if not args.skip_eval:
        for ckpt, tag in ((base_ckpt, f"step2{suffix}"), (kd_ckpt, f"step2_kd{suffix}")):
            if os.path.exists(ckpt):
                run("fsm_llm.evaluate", ["--ckpt", ckpt, "--seed", str(s),
                                         "--out", os.path.join("checkpoints", f"{tag}_results.json")])

    if not args.skip_export and os.path.exists(base_ckpt):
        run("fsm_llm.export_int8", ["--ckpt", base_ckpt,
                                    "--out", os.path.join("checkpoints", f"step2_int8{suffix}.pt")])


if __name__ == "__main__":
    main()