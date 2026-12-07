"""
Score the results of a run again that the judge failed on (status 'judge_error'), from
their stored answers. No model is called, only the judge.

    python rescore.py 3          # run 3
    just rescore 3               # the same inside the Docker backend

A run already does one such pass at its end. Use this for an older run, or when the
judge's provider was down for longer. Refused for a run made with another judge, judge
prompt or scoring version (see evaluator.rescore_judge_errors).
"""

import asyncio
import logging
import sys

from database import init_db
from evaluator import rescore_judge_errors


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        sys.exit(__doc__)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    init_db()
    run_id = int(sys.argv[1])
    try:
        rescored, failing = asyncio.run(rescore_judge_errors(run_id))
    except ValueError as exc:
        sys.exit(str(exc))
    print(f"Run {run_id}: {rescored} rescored, {failing} still failing")


if __name__ == "__main__":
    main()
