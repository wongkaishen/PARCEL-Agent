"""Command line.

    parcel validate scenarios/shop           check every scenario file
    parcel run scenarios/shop/S01_*.yaml --agent scripted --repeats 1
    parcel run scenarios/shop --agent all --repeats 5        # A, B and C
    parcel run scenarios/shop --agent A --model qwen-local   # any profile in the settings file
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from . import db
from .agents import AGENTS
from .models import Scenario, Settings
from .runner import append_log, run_once, summarize


def _scenario_files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        out += sorted(p.glob("*.yaml")) if p.is_dir() else [p]
    return out


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="parcel", description="PARCEL-Agent benchmark")
    ap.add_argument("--settings", default="config/settings.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="check scenario files")
    v.add_argument("paths", nargs="+")

    r = sub.add_parser("run", help="run scenarios")
    r.add_argument("paths", nargs="+")
    r.add_argument("--agent", choices=[*sorted(AGENTS), "all"], default="scripted",
                   help="all = A, B and C")
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--model", default=None,
                   help="model profile from the settings file (default: main_model)")

    args = ap.parse_args(argv)
    files = _scenario_files(args.paths)

    if args.cmd == "validate":
        bad = 0
        for f in files:
            try:
                Scenario.load(f)
                print(f"ok    {f}")
            except Exception as e:  # noqa: BLE001 - report every bad file
                bad += 1
                print(f"ERROR {f}: {e}")
        return 1 if bad else 0

    settings = Settings.load(args.settings)
    engine = db.make_engine(settings)
    if args.model is not None and args.model not in settings.models:
        print(f"unknown model profile {args.model!r}; choose from {', '.join(sorted(settings.models))}")
        return 2
    agents = [AGENTS[n](profile=args.model) for n in ("ABC" if args.agent == "all" else [args.agent])]
    warm_up = getattr(agents[0], "warm_up", None)      # same model for all: once is enough
    if warm_up is not None:
        note = warm_up(settings)
        if note:
            print(note)
    records = []
    for f in files:
        sc = Scenario.load(f)
        for rep, agent in ((r, a) for r in range(1, args.repeats + 1) for a in agents):
            rec = run_once(sc, agent, settings, engine, repeat=rep)
            records.append(rec)
            path = append_log(rec, settings.log_dir)
            mark = "COMPLETED" if rec.completed else "not completed"
            print(f"{sc.id} {agent.name} r{rep}: {mark} [{rec.status}] "
                  f"{len(rec.steps)} steps {rec.seconds}s -> {path}")
            if rec.llm_calls:
                unreported = sum(1 for c in rec.llm_calls if c.cost_usd is None)
                print(f"    {len(rec.llm_calls)} model calls, {rec.tokens_in} in / {rec.tokens_out} out tokens, "
                      f"cost ${rec.cost_usd:.6f}"
                      + (f" ({unreported} call(s) with no reported cost)" if unreported else ""))
                providers = sorted({c.provider or "unknown" for c in rec.llm_calls})
                print(f"    profile {rec.profile} ({rec.provider}, {rec.model}); served by: {', '.join(providers)}")
            label = "API ERROR, run invalid" if rec.status == "invalid" else "API error, retried"
            for e in rec.api_errors:
                print(f"    {label}: {e}")
            if rec.retry_seconds:
                print(f"    {rec.retry_seconds}s lost to API retries (left out of run time)")
            for n in rec.end_state_notes:
                print(f"    - {n}")
    s = summarize(records)
    print(f"batch: {s['runs']} runs | completed {s['completed']} | not completed {s['not_completed']} | "
          f"refusals {s['refusal']} (counted separately) | invalid {s['invalid']} (re-do)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
