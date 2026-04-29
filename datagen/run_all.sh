#!/usr/bin/env bash
set -e

echo "=== Weekday run 1 ==="
python3 generate_routes.py --day-type weekday
python3 simulate.py --scenario all --day-type weekday --output-dir output/weekday_run1

echo "=== Weekday run 2 ==="
python3 generate_routes.py --day-type weekday
python3 simulate.py --scenario all --day-type weekday --output-dir output/weekday_run2

echo "=== Weekend run 1 ==="
python3 generate_routes.py --day-type weekend
python3 simulate.py --scenario all --day-type weekend --output-dir output/weekend_run1

echo "=== Merging all CSVs into output/all_features.csv ==="
python3 - <<'EOF'
import os, csv, glob

out_path = "output/all_features.csv"
files = sorted(glob.glob("output/weekday_run1/*.csv") +
               glob.glob("output/weekday_run2/*.csv") +
               glob.glob("output/weekend_run1/*.csv"))

with open(out_path, "w", newline="") as out_f:
    writer = None
    for path in files:
        with open(path, newline="") as in_f:
            reader = csv.DictReader(in_f)
            if writer is None:
                writer = csv.DictWriter(out_f, fieldnames=reader.fieldnames)
                writer.writeheader()
            for row in reader:
                writer.writerow(row)

print(f"  Merged {len(files)} files → {out_path}")
EOF

echo "=== All done. ==="
