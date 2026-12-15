"""Surface hopping with Q-Chem (ADC(2), EOM-CCSD) from one input file.

  template [adc(2)|eom-ccsd] [-o run.in]   write a sample input (--full: all settings)
  check    run.in                          look for mistakes, show the final $rem
  setup    run.in [-d folder]              write all files and Slurm scripts
  prepare  input.in                        (called by 1_prepare.sh)
"""
import argparse
import sys
from pathlib import Path

# use the PySurf copy this script belongs to
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pysurf import qchem_input as qi  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("template")
    p.add_argument("method", nargs="?", default="adc(2)")
    p.add_argument("-o", "--output", default="run.in")
    p.add_argument("--full", action="store_true", help="show every setting")
    sub.add_parser("check").add_argument("input")
    p = sub.add_parser("setup")
    p.add_argument("input")
    p.add_argument("-d", "--folder", help="default: <input name>_run next to the input")
    sub.add_parser("prepare").add_argument("input")
    args = parser.parse_args(argv)

    if args.command == "template":
        out = Path(args.output)
        text = qi.template(args.method, out.name, args.full)
        if out.exists():
            raise SystemExit(f"{out} exists already; nothing was changed")
        out.write_text(text)
        print(f"wrote {out}")
    elif args.command == "check":
        run = qi.RunInput(args.input)
        rem, source, _ = run.qchem_job()
        print(run.summary(rem, source) + "\n\nInput is fine.")
    elif args.command == "setup":
        _, folder = qi.setup(args.input, args.folder)
        print((folder / "summary.txt").read_text())
        print(f"Wrote {folder}. To start:\n  bash {folder}/submit.sh")
    else:
        qi.prepare(args.input)


if __name__ == "__main__":
    main()
