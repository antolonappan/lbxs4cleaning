#!/usr/bin/env python3
"""
Summarize CMB-S4 map filenames like:
  cmbs4_10a1lat_noise_f020_b11.40_ellmin70_map_2048_mc_0158.fits

Extracts:
  - frequency:   f020  -> 20
  - beam (arcmin): b11.40 -> 11.40
  - simulation index: mc_0158 -> 158

Outputs a human-readable summary + a CSV.
"""

import argparse
import csv
import re
from pathlib import Path
from collections import defaultdict

PATTERN = re.compile(
    r"""
    (?:^|[_-])f(?P<freq>\d{2,3})            # f020, f095, etc., preceded by start/_/-
    .*?
    (?:^|[_-])b(?P<beam>\d{1,2}\.\d{2})   # b11.40, b02.50, etc.
    .*?
    (?:^|[_-])mc[_-]?(?P<sim>\d{1,6})       # mc_0158, mc158, mc-0010
    """,
    re.IGNORECASE | re.VERBOSE,
)

def parse_args():
    p = argparse.ArgumentParser(description="Summarize CMB-S4 file naming patterns.")
    p.add_argument(
        "directory",
        help="Directory to scan (recursively)."
    )
    p.add_argument(
        "--glob",
        default="**/*.fits*",
        help="Glob pattern relative to directory (default: '**/*.fits*')."
    )
    p.add_argument(
        "--out-csv",
        default="cmbs4_summary.csv",
        help="Where to write the CSV (default: cmbs4_summary.csv)."
    )
    return p.parse_args()

def main():
    args = parse_args()
    root = Path(args.directory).expanduser().resolve()
    files = list(root.glob(args.glob))

    if not files:
        print(f"No files matched under {root} with pattern {args.glob}")
        return

    # Maps
    beams_by_freq = defaultdict(set)              # freq -> set of beams
    sims_by_pair = defaultdict(set)               # (freq, beam) -> set of sim indices
    bad_files = []

    for f in files:
        m = PATTERN.search(f.name)
        if not m:
            bad_files.append(f.name)
            continue
        freq = int(m.group("freq"))
        beam = float(m.group("beam"))
        sim  = int(m.group("sim"))
        beams_by_freq[freq].add(beam)
        sims_by_pair[(freq, beam)].add(sim)

    # Print summary
    print("="*80)
    print("CMB-S4 Filename Summary")
    print("="*80)
    all_freqs = sorted(beams_by_freq.keys())
    print(f"Total unique frequencies: {len(all_freqs)} -> {all_freqs}\n")

    print("Beams seen per frequency:")
    for freq in all_freqs:
        beams = sorted(beams_by_freq[freq])
        print(f"  f{freq:03d}: {len(beams)} beam(s) -> {beams}")
    print()

    print("Simulation counts per (frequency, beam):")
    header = ["freq", "beam_arcmin", "num_sims"]
    rows = []
    for (freq, beam), sims in sorted(sims_by_pair.items(), key=lambda x: (x[0][0], x[0][1])):
        n = len(sims)
        print(f"  (f{freq:03d}, b{beam:0.2f}) -> {n} simulations")
        rows.append([freq, beam, n])

    # CSV output
    out_csv = (Path.cwd() / args.out_csv).resolve()
    with open(out_csv, "w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        writer.writerows(rows)

    print("\nSaved CSV to:", out_csv)

    if bad_files:
        print("\nFiles that didn't match expected pattern (first 20 shown):")
        for name in bad_files[:20]:
            print("  -", name)
        if len(bad_files) > 20:
            print(f"  ... and {len(bad_files)-20} more")
    print()

if __name__ == "__main__":
    main()
