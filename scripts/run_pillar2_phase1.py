from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stats.phase1_dgp_priors import run_phase1_dgp_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pillar 2 Phase 1 DGP audit and Empirical Bayes priors.")
    parser.add_argument("--data-dir", default=None, help="Path to read-only pune-final-datasets directory.")
    parser.add_argument("--output-dir", default="outputs/pillar2/phase1", help="Output directory for Phase 1 artifacts.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap diagnostics.")
    parser.add_argument("--n-boot-gof", type=int, default=500, help="Bootstrap iterations for fixed-candidate KS GoF.")
    parser.add_argument("--n-boot-ci", type=int, default=5000, help="Bootstrap iterations for paired-locality CIs.")
    args = parser.parse_args()

    payload = run_phase1_dgp_audit(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        n_boot_gof=args.n_boot_gof,
        n_boot_ci=args.n_boot_ci,
    )

    out_dir = Path(args.output_dir)
    print(f"Pillar 2 Phase 1 completed -> {out_dir.resolve()}")
    print("\nDiagnostics:")
    for item in payload["diagnostics"]:
        print(f"  [{item['status']}] {item['check']}: {item['metric']}")

    print("\nGenerated files:")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(out_dir)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
