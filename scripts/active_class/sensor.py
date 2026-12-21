"""Run one query-driven measurement over a line-delimited JSON stream."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from magicbrain import ActiveClassBank


def emit(message, stream=sys.stdout):
    print(json.dumps(message, separators=(",", ":")), file=stream, flush=True)


def read(index: int) -> int:
    emit({"type": "read", "index": index})
    line = sys.stdin.readline(4097)
    if not line:
        raise ValueError("sensor disconnected before answering")
    if len(line) > 4096:
        raise ValueError("sensor response exceeds 4096 characters")
    reply = json.loads(line)
    if (
        type(reply) is not dict
        or set(reply) != {"index", "value"}
        or type(reply["index"]) is not int
        or reply["index"] != index
    ):
        raise ValueError("expected index and value for the requested coordinate")
    return reply["value"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path, help="JSON object with patterns and labels")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--error-budget", type=int, default=0)
    parser.add_argument(
        "--policy", choices=["baseline", "fixed", "adaptive"], default="adaptive"
    )
    parser.add_argument(
        "--backend", choices=["auto", "c", "asm", "python"], default="auto"
    )
    args = parser.parse_args()
    try:
        data = json.loads(args.bank.read_text(encoding="utf-8"))
        if type(data) is not dict or set(data) != {"patterns", "labels"}:
            raise ValueError("expected a bank containing patterns and labels")
        bank = ActiveClassBank(data["patterns"], data["labels"])
        outcome = bank.acquire(
            read,
            limit=args.limit,
            error_budget=args.error_budget,
            policy=args.policy,
            backend=args.backend,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        emit({"type": "error", "reason": str(exc)}, sys.stderr)
        return 2
    emit({"type": "result", **outcome})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
