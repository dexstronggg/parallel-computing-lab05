import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("report")
sizes = [1, 4, 9, 16]
methods = ["3-1", "3-2", "2D"]
cases = "ABC"
groups = {(c, p, k): [] for c in cases for p in sizes for k in methods}
for p in sizes:
    with (out / f"p{p}.csv").open() as stream:
        for record in csv.DictReader(stream):
            assert int(record["p"]) == p
            groups[record["case"], p, record["method"]].append(record)

metrics = {}
table = ["| Набор | Процессы | Версия | Шаги | Время, мс | Ускорение | Эффективность, % |",
         "|:---|---:|:---|---:|---:|---:|---:|"]
with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow("case p method steps mean_ms speedup efficiency_pct min_ms max_ms max_error".split())
    for (c, p, k), records in groups.items():
        assert sorted(int(r["trial"]) for r in records) == list(range(1, 6))
        times = [float(r["seconds"]) * 1000 for r in records]
        steps = {r["steps"] for r in records}
        assert len(steps) == 1 and min(times) > 0
        count = steps.pop()
        t = mean(times)
        s = 1 if p == 1 else metrics[c, 1, k][0] / t
        e = 100 * s / p
        metrics[c, p, k] = t, s, e
        err = max(float(r["error"]) for r in records)
        assert err < 1e-6
        writer.writerow([c, p, k, count, t, s, e, min(times), max(times), err])
        table.append(f"| {c} | {p} | {k} | {count} | {t:.3f} | {s:.2f} | {e:.1f} |")
(out / "table.md").write_text("\n".join(table) + "\n", encoding="utf-8")

for index, name, title in [(1, "speedup", "Ускорение, раз"),
                           (2, "efficiency", "Эффективность, %")]:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True,
                             layout="constrained")
    for ax, c, dims in zip(axes, cases, ["20 000 × 200", "8 000 × 500", "2 000 × 1 000"]):
        for k, style, color in zip(methods, ["o-", "s--", "D-."],
                                   ["#3057AB", "#00816C", "#BD4719"]):
            ax.plot(sizes, [metrics[c, p, k][index] for p in sizes],
                    style, color=color, label=k, linewidth=2)
        ax.set_title(f"{c}   ·   {dims}")
        ax.set_xticks(sizes)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Процессы MPI")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(title)
    axes[0].legend(frameon=False)
    fig.savefig(out / f"{name}.png", dpi=160)
    plt.close(fig)
