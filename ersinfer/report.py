"""Static HTML report + CSV outputs."""
import base64
import io
import json
import os
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def soc_plot(name, res, truth=None):
    laps = res["laps"]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    if "neutral" in laps:
        for lp in laps.loc[laps["neutral"].astype(bool), "lap"]:
            ax.axvspan(lp - 0.5, lp + 0.5, color="#f2c94c", alpha=0.25, lw=0)
    ax.fill_between(laps["lap"], laps["soc_end_p10"], laps["soc_end_p90"], alpha=0.25, label="p10–p90")
    ax.plot(laps["lap"], laps["soc_end_p50"], lw=1.8, label="estimate (p50)")
    bl = [c for c in res["clips"] if c.battery_limited]
    if bl:
        ax.scatter([c.lap for c in bl], [3] * len(bl), marker="v", s=25, label="battery-limited clip")
    if truth is not None and len(truth):
        ax.scatter(truth["lap"], truth["soc_pct"], s=14, c="k", label="label")
    ax.set_ylim(0, 105); ax.set_xlabel("lap"); ax.set_ylabel("SoC % (lap end)")
    ax.set_title(name, loc="left", fontsize=10); ax.legend(fontsize=7, ncol=4, loc="lower right")
    ax.grid(alpha=0.3)
    return _png(fig)


def write(out_dir, title, results: dict, labels: pd.DataFrame = None, notes=""):
    os.makedirs(out_dir, exist_ok=True)
    rows, blocks = [], []
    for drv, res in results.items():
        laps = res["laps"]
        laps.assign(driver=drv).to_csv(os.path.join(out_dir, f"laps_{drv}.csv"), index=False)
        pd.DataFrame([asdict(c) for c in res["clips"]]).to_csv(os.path.join(out_dir, f"clips_{drv}.csv"), index=False)
        tl = labels[labels["driver"].astype(str) == str(drv)] if labels is not None else None
        blocks.append(f'<img src="data:image/png;base64,{soc_plot(drv, res, tl)}">')
        rows.append({
            "driver": drv,
            "deploy MJ/lap": round(laps["deploy_mj"].median(), 2),
            "harvest MJ/lap": round(laps["harvest_mj"].median(), 2),
            "clips": len(res["clips"]),
            "battery-limited clips": sum(c.battery_limited for c in res["clips"]),
            "fit kW": round(res["fit"]["p_total_kw"]),
            "part-throttle harvest kW": round(res["fit"]["part_throttle_harvest_kw"]),
        })
    table = pd.DataFrame(rows).to_html(index=False, border=0)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(rows, f, indent=1)
    html = f"""<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>body{{font:14px system-ui;max-width:900px;margin:24px auto;padding:0 12px}}
table{{border-collapse:collapse}}td,th{{padding:4px 10px;border-bottom:1px solid #ddd;text-align:right}}
img{{width:100%;margin:6px 0}}.n{{color:#666;font-size:12px}}</style>
<h1>{title}</h1><p class="n">Estimated battery state of charge from public timing data.
Estimates, not team data. Bands show parameter uncertainty only. {notes}</p>
{table}{''.join(blocks)}"""
    path = os.path.join(out_dir, "report.html")
    with open(path, "w") as f:
        f.write(html)
    return path
