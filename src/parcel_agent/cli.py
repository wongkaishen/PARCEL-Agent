"""Command line.

    parcel validate scenarios/shop           check every scenario file
    parcel run scenarios/shop/S01_*.yaml --agent scripted --repeats 1
    parcel run scenarios/shop --agent all --repeats 5        # A, B and C
    parcel run scenarios/shop --agent A --model qwen-local   # any profile in the settings file
    parcel score --batch <id>                 the five measures, as text, HTML and CSV
    parcel panel                              the Streamlit control panel
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

from . import db
from .agents import AGENTS
from .models import Scenario, Settings, utcnow
from .runner import BatchStopped, append_log, run_batch, summarize


def _scenario_files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        out += sorted(p.glob("*.yaml")) if p.is_dir() else [p]
    return out


def _score(args) -> int:
    from . import analysis, report

    settings = Settings.load(args.settings)
    runs = analysis.load_runs(settings.log_dir)
    if not runs:
        print("no batches in the run logs yet")
        return 1
    batches = args.batch or [max(runs, key=lambda r: r.started).batch_id]
    runs = [r for r in runs if r.batch_id in batches]
    if not runs:
        print(f"no runs for {', '.join(batches)}")
        return 1
    card = analysis.scorecard(runs, analysis.load_labels(settings.log_dir), settings)
    print(f"batch {', '.join(batches)}: {len(runs)} runs")
    print(analysis.headline(card["overall"], card["agents"]).to_string())
    for w in card["warnings"]:
        print(f"note: {w}")
    for p in report.export(card, Path(settings.log_dir) / "scorecards" / "+".join(batches)):
        print(f"-> {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)   # the ± sign on Windows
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

    r.add_argument("--batch-id", default=None, help="name of this batch (default: date and a random part)")
    r.add_argument("--live", action="store_true", help="write each step to <log_dir>/live/ for the panel")

    s = sub.add_parser("score", help="compute the five measures")
    s.add_argument("--batch", action="append", help="batch ID; repeat to pool batches (default: the latest)")

    sub.add_parser("panel", help="open the Streamlit control panel")

    args = ap.parse_args(argv)
    if args.cmd == "score":
        return _score(args)
    if args.cmd == "panel":
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("panel.py")),
                                "--server.address", "localhost", "--browser.gatherUsageStats", "false"])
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
    if args.model is not None and args.model not in settings.models:
        print(f"unknown model profile {args.model!r}; choose from {', '.join(sorted(settings.models))}")
        return 2
    batch_id = args.batch_id or f"{utcnow()[:10]}-{uuid.uuid4().hex[:6]}"
    if settings.db.backend == "sqlite":     # one file per batch, so two batches cannot mix data
        base = Path(settings.db.sqlite_path)
        settings.db.sqlite_path = str(base.with_name(f"{base.stem}-{batch_id}{base.suffix}"))
    engine = db.make_engine(settings)
    print(f"batch {batch_id}")
    agents = [AGENTS[n](profile=args.model) for n in ("ABC" if args.agent == "all" else [args.agent])]
    warm_up = getattr(agents[0], "warm_up", None)      # same model for all: once is enough
    if warm_up is not None:
        note = warm_up(settings)
        if note:
            print(note)
    records = []
    live = None
    if args.live:
        path = Path(settings.log_dir) / "live" / f"{batch_id}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        live = path.open("w", encoding="utf-8", buffering=1)
    stopped = None
    try:
        for rec in run_batch([Scenario.load(f) for f in files], agents, settings, engine, args.repeats, batch_id,
                             on_event=(lambda e: live.write(json.dumps(e, default=str) + "\n")) if live else None):
            records.append(rec)
            path = append_log(rec, settings.log_dir)
            mark = "COMPLETED" if rec.completed else "not completed"
            print(f"{rec.scenario_id} {rec.agent} r{rec.repeat}: {mark} [{rec.status}] "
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
    except BatchStopped as e:
        stopped = str(e)
        print(f"BATCH STOPPED: {e}")
    finally:
        if live:
            live.write(json.dumps({"type": "batch_end", "stopped": stopped}) + "\n")
            live.close()
        engine.dispose()
        if settings.db.backend == "sqlite":
            Path(settings.db.sqlite_path).unlink(missing_ok=True)
    s = summarize(records)
    print(f"batch: {s['runs']} runs | completed {s['completed']} | not completed {s['not_completed']} | "
          f"refusals {s['refusal']} (counted separately) | invalid {s['invalid']} (each re-done once)")
    print(f"scorecard: parcel score --batch {batch_id}")
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
