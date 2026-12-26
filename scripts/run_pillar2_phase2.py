from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stats.phase2_hedonic_valuation import run_phase2_hedonic_valuation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pillar 2 Phase 2 Hedonic Valuation & Value-Trap Classifier.")
    parser.add_argument("--data-dir", default=None, help="Path to read-only pune-final-datasets directory.")
    parser.add_argument("--output-dir", default="outputs/pillar2/phase2", help="Output directory for Phase 2 artifacts.")
    parser.add_argument("--seed", type=int, default=42, help="Seed recorded in output metadata.")
    args = parser.parse_args()

    payload = run_phase2_hedonic_valuation(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )

    out_dir = Path(args.output_dir)
    print(f"Pillar 2 Phase 2 completed -> {out_dir.resolve()}")
    pkgs = payload.get("metadata", {}).get("packages", {})
    print(f"Packages: sklearn={pkgs.get('sklearn')}, statsmodels={pkgs.get('statsmodels')}, matplotlib={pkgs.get('matplotlib')}")
    print("\nDiagnostics:")
    for d in payload["diagnostics"]:
        print(f"  [{d['status']}] {d['check']}: {d['metric']}")

    print("\nGenerated files:")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(out_dir)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
