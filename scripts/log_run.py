# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Print a results entry for a finished run, to append to results/<arch>.md.

    python scripts/log_run.py logs/tds/r01_legacy_40ep --run 1 --name "Baseline"
"""

import argparse
import json
from datetime import date
from pathlib import Path

from emg2qwerty.run_record import format_entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--run", type=int, required=True, help="run number")
    parser.add_argument("--name", required=True, help="short run name")
    args = parser.parse_args()

    results_path = args.run_dir / "results.json"
    results = json.loads(results_path.read_text())
    finished = date.fromtimestamp(results_path.stat().st_mtime).isoformat()
    print(format_entry(results, args.run, args.name, finished, str(args.run_dir)))


if __name__ == "__main__":
    main()
