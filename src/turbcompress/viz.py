from __future__ import annotations


def plot_ratio_vs_error(rows: list[dict], datasets: list[str], out_path: str) -> None:
    """Benchmark summary: max error / value range against compression ratio, one
    panel per dataset and one line per codec + mode. Failed points and points with
    zero error (no place on a log axis) are left out."""
    import math

    from matplotlib.figure import Figure

    fig = Figure(figsize=(5 * len(datasets), 4.5), layout="constrained")
    axes = fig.subplots(1, len(datasets), squeeze=False)[0]
    for ax, name in zip(axes, datasets):
        lines: dict[str, list[tuple[float, float]]] = {}
        for r in rows:
            if r["dataset"] != name or r["status"] != "ok":
                continue
            y = r["max_abs_error_over_range"]
            if y > 0 and math.isfinite(y):
                lines.setdefault(f"{r['codec']} {r['mode']}", []).append((r["compression_ratio"], y))
        for label, pts in lines.items():
            pts.sort()
            ax.loglog(*zip(*pts), marker="o", label=label)
        ax.set_title(name)
        ax.set_xlabel("compression ratio")
        ax.set_ylabel("max abs error / value range")
        ax.grid(True, which="both", alpha=0.3)
        if lines:
            ax.legend(fontsize="small")
    fig.savefig(out_path, dpi=120)
