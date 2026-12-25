"""Master runner for all DLLR viability tests."""

import argparse
import sys

from tests import phase0_shortcut_sanity, phase1_deq_grad_check, phase1_looped_graph


def main():
    parser = argparse.ArgumentParser(description="Run all DLLR viability tests.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    results = {}
    print("=" * 64)
    results["Phase 0 (1A + 3A Shortcut Sanity)"] = phase0_shortcut_sanity.run_test(
        seed=args.seed, device_str=args.device
    )
    print("=" * 64)
    results["Phase 1A (P_psi*R_phi + 3B Halting)"] = phase1_looped_graph.run_test(
        seed=args.seed, device_str=args.device
    )
    print("=" * 64)
    results["Phase 1B (2A DEQ vs Checkpointed BPTT)"] = phase1_deq_grad_check.run_test(
        seed=args.seed, device_str=args.device
    )
    print("=" * 64)

    print("\n=== VIABILITY SUITE SUMMARY ===")
    all_passed = True
    for name, ok in results.items():
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_passed = False
        print(f"  [{status}] {name}")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
