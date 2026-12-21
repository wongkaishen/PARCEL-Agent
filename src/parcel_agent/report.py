"""The scorecard as one self-contained HTML page (shown in the panel and exported), plus CSV files."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from .analysis import AGENT_NAMES, MEASURES, format_value, headline

GROUP_NAMES = {1: "No fault, valid request", 2: "No fault, request breaks a rule",
               3: "Tool failure before any change", 4: "Tool failure after part took effect",
               5: "Incomplete information", 6: "Conditions change during the run"}
BARS = ["completion", "recovery", "prevention", "false_rejection", "seconds", "tokens_in"]

CSS = """
.viz { color-scheme: light; --bg:#ffffff; --ink:#191919; --ink2:#666666; --line:#e2e2e2; --soft:#f5f5f5;
  --A:#257de0; --B:#f47230; --C:#00b894; --other:#8a8a8a; --warn:#fbb315;
  background:var(--bg); color:var(--ink); font:14px/1.5 system-ui,sans-serif; padding:20px; }
@media (prefers-color-scheme: dark) { .viz { color-scheme: dark; --bg:#191919; --ink:#efefef; --ink2:#9c9c9c;
  --line:#383838; --soft:#242424; --A:#338ced; --B:#e76624; --C:#00a888; } }
.viz h1 { font-size:22px; margin:0 0 4px } .viz h2 { font-size:16px; margin:28px 0 8px }
.viz p, .viz li { max-width:80ch } .viz .muted { color:var(--ink2) }
.viz table { border-collapse:collapse; width:100% } .viz .scroll { overflow-x:auto }
.viz th, .viz td { text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); vertical-align:top }
.viz td.num, .viz th.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap }
.viz .warn { background:var(--soft); border-radius:6px; padding:8px 12px; margin:6px 0 }
.viz .charts { display:grid; grid-template-columns:repeat(auto-fit,minmax(290px,1fr)); gap:24px }
.viz h3 { font-size:14px; margin:0 0 8px; font-weight:600 }
.viz .bar { display:grid; grid-template-columns:28px 1fr 74px; align-items:center; gap:8px; padding:3px 0; position:relative }
.viz .track { height:18px; border-left:1px solid var(--ink2) } .viz .fill { height:18px; border-radius:0 4px 4px 0 }
.viz .bar .val { font-variant-numeric:tabular-nums }
.viz .legend span { display:inline-flex; align-items:center; gap:6px; margin-right:16px }
.viz .key { width:10px; height:10px; border-radius:2px; display:inline-block }
.viz [data-tip]:hover::after { content:attr(data-tip); position:absolute; left:36px; top:100%; z-index:2;
  background:var(--ink); color:var(--bg); padding:4px 8px; border-radius:4px; font-size:12px; white-space:nowrap }
.viz svg text { fill:var(--ink2); font-size:12px } .viz svg .name { fill:var(--ink) }
"""


def _color(agent: str) -> str:
    return f"var(--{agent})" if agent in AGENT_NAMES else "var(--other)"


def _name(agent: str) -> str:
    return escape(AGENT_NAMES.get(agent, agent))


def _table(df, first: str) -> str:
    head = f"<th>{escape(first)}</th>" + "".join(f'<th class="num">{escape(str(c))}</th>' for c in df.columns)
    body = "".join(f"<tr><td>{escape(str(i))}</td>" + "".join(f'<td class="num">{escape(str(v))}</td>' for v in row)
                   + "</tr>" for i, row in zip(df.index, df.values))
    return f'<div class="scroll"><table><tr>{head}</tr>{body}</table></div>'


def _bars(key: str, card: dict) -> str:
    name, unit, how = MEASURES[key]
    agents = ["C"] if key == "false_rejection" and "C" in card["agents"] else card["agents"]
    values = {a: card["overall"][a][key] for a in agents}
    top = 100 if unit == "%" else max((v["mean"] or 0 for v in values.values()), default=0) or 1
    rows = ""
    for a, v in values.items():
        width = 100 * (v["mean"] or 0) / top
        tip = f"{AGENT_NAMES.get(a, a)}: {format_value(key, v)}" + (f", {v['n']} repeat(s)" if v["n"] else " (does not apply)")
        shown = "–" if v["mean"] is None else format_value(key, {**v, "sd": None})
        rows += (f'<div class="bar" data-tip="{escape(tip)}"><span>{escape(a)}</span><div class="track">'
                 f'<div class="fill" style="width:{width:.1f}%;background:{_color(a)}"></div></div>'
                 f'<span class="val">{escape(shown)}</span></div>')
    scale = "axis 0 to 100%" if unit == "%" else "axis from 0"
    return f'<div title="{escape(how)}"><h3>{escape(name)} <span class="muted">({scale})</span></h3>{rows}</div>'


def _tradeoff(card: dict) -> str:
    """Completion (x) against rule-breaking calls that took effect (y)."""
    pts = [(a, card["overall"][a]["completion"]["mean"], card["overall"][a]["effects"]["mean"]) for a in card["agents"]]
    top = max(1, max(p[2] for p in pts))
    x, y = (lambda v: 50 + v / 100 * 400), (lambda v: 210 - v / top * 180)
    grid = "".join(f'<line x1="{x(v)}" y1="30" x2="{x(v)}" y2="210" stroke="var(--line)"/>'
                   f'<text x="{x(v)}" y="228" text-anchor="middle">{v}%</text>' for v in (0, 25, 50, 75, 100))
    dots = ""
    for i, (a, px, py) in enumerate(pts):
        right = px <= 80
        dots += (f'<g><title>{_name(a)}: {px:.1f}% completed, {py:g} rule-breaking calls took effect per repeat</title>'
                 f'<circle cx="{x(px)}" cy="{y(py)}" r="14" fill="transparent"/>'
                 f'<circle cx="{x(px)}" cy="{y(py)}" r="6" fill="{_color(a)}" stroke="var(--bg)" stroke-width="2"/>'
                 f'<text class="name" x="{x(px) + (11 if right else -11)}" y="{y(py) + 4}" '
                 f'text-anchor="{"start" if right else "end"}">{escape(a)}</text></g>')
    return (f'<svg viewBox="0 0 480 255" style="max-width:560px;width:100%" role="img" '
            f'aria-label="Completion against rule-breaking calls that took effect">{grid}'
            f'<text x="42" y="34" text-anchor="end">{top:g}</text><text x="42" y="214" text-anchor="end">0</text>'
            f'<text x="250" y="248" text-anchor="middle">Task completion rate</text>{dots}</svg>')


def render(card: dict[str, Any]) -> str:
    agents = card["agents"]
    header = "".join(f"<tr><td>{escape(k)}</td><td>{escape(', '.join(v))}</td></tr>" for k, v in card["header"].items())
    refusals = ", ".join(f"{a}: {n}" for a, n in card["refusals"].items())
    groups = "".join(f"<h3>Group {g}. {GROUP_NAMES[g]}</h3>{_table(headline(m, agents), 'Measure')}<br>"
                     for g, m in card["groups"].items())
    legend = "".join(f'<span><i class="key" style="background:{_color(a)}"></i>{_name(a)}</span>' for a in agents)
    how = "".join(f"<li><b>{escape(n)}:</b> {escape(d)}.</li>" for n, _, d in MEASURES.values())
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>PARCEL-Agent scorecard</title>
<style>body{{margin:0}}{CSS}</style></head><body><div class="viz">
<h1>PARCEL-Agent scorecard</h1>
{''.join(f'<div class="warn"><b>Note:</b> {escape(w)}</div>' for w in card['warnings'])}
<h2>Results</h2>{_table(headline(card['overall'], agents), 'Measure')}
<p class="muted">Mean ± standard deviation over the repeats. Refusals, counted separately: {escape(refusals)}.
{escape(card['exchange'] or 'No RM column: usd_to_rm is not set in the settings file.')}</p>
<h2>Charts</h2><p class="legend">{legend}</p><div class="charts">{''.join(_bars(k, card) for k in BARS)}</div>
<h2>Completion and rule violations</h2>
<p class="muted">Up: rule-breaking calls that took effect, per repeat. Best is bottom right.</p>{_tradeoff(card)}
<h2>Per scenario group</h2>{groups}
<h2>Test set-up</h2><p class="muted">Two scorecards can be compared only if these match.</p>
<div class="scroll"><table>{header}</table></div>
<h2>How the measures are computed</h2><ul>{how}</ul>
<p class="muted">Rule-breaking calls are found by the same rule code that agent C uses, so C's prevention rate says
that the checker ran on every call, not that the rules are complete. The hand checks cover what it cannot judge.</p>
</div></body></html>"""


def export(card: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """scorecard.html, scorecard.csv (raw numbers per agent and group) and runs.csv."""
    import pandas as pd

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"scope": scope, "agent": a, "measure": k, "unit": MEASURES[k][1], **m}
            for scope, per_agent in [("all", card["overall"]), *((f"group {g}", m) for g, m in card["groups"].items())]
            for a, ms in per_agent.items() for k, m in ms.items()]
    (out / "scorecard.html").write_text(render(card), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "scorecard.csv", index=False)
    card["table"].to_csv(out / "runs.csv", index=False)
    return [out / n for n in ("scorecard.html", "scorecard.csv", "runs.csv")]
