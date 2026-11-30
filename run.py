"""Entry points for the retained HMDA experiments."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
commands = {
    "conditioned": "two_party_quality_candidate.py",
    "federated": "federated_hmda.py",
    "fedavg": "fedavg_gan.py",
    "heterogeneous": "heterogeneous_fedgan.py",
    "benchmark": "src/evaluation/benchmark.py",
    "diversity": "src/evaluation/diversity.py",
}
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    raise SystemExit(subprocess.call([sys.executable, str(ROOT/commands[args.command]), *args.options]))
