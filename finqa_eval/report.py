"""Build summary tables, CSVs and plots strictly from ``results/predictions``."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .mcq import LETTERS, positional_metrics
from .stats import bootstrap_ci, mcnemar_from_pairs
from .taxonomy import LABELS

CONDITION_ORDER = ["closed_book", "full_context", "retrieved", "oracle", "full_context_rowwise"]
PAIRS = [
    ("full_context", "closed_book"),
    ("retrieved", "full_context"),
    ("oracle", "full_context"),
    ("oracle", "retrieved"),
    ("full_context_rowwise", "full_context"),
]
# Categorical palette in fixed slot order (validated reference palette); neutral gray for "other".
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_predictions(pred_dir: str | Path) -> tuple[list[dict], list[dict]]:
    """All eval rows and MCQ rows under ``pred_dir`` (one run directory)."""
    pred_dir = Path(pred_dir)
    ev = [r for p in sorted(pred_dir.glob("eval__*.jsonl")) for r in read_jsonl(p)]
    mc = [r for p in sorted(pred_dir.glob("mcq__*.jsonl")) for r in read_jsonl(p)]
    return ev, mc


def _pct(x: float | None) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.1f}"


def _ci(m: float, lo: float, hi: float) -> str:
    return "n/a" if m != m else f"{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _models(rows: list[dict]) -> list[str]:
    return sorted({r["model"] for r in rows})


def _conds(rows: list[dict]) -> list[str]:
    present = {r["condition"] for r in rows}
    return [c for c in CONDITION_ORDER if c in present]


def accuracy_rows(ev: list[dict], n_boot: int, seed: int = 0) -> list[dict[str, Any]]:
    """Accuracy (+CI), extraction-failure rate and accuracy-given-extracted per cell."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in ev:
        groups[(r["model"], r["dataset"], r["condition"])].append(r)
        groups[(r["model"], "all", r["condition"])].append(r)
    out = []
    for (model, ds, cond), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], CONDITION_ORDER.index(kv[0][2]))):
        acc = bootstrap_ci([float(r["correct"]) for r in rs], n_boot, seed=seed)
        fail = sum(r["extraction_failed"] for r in rs)
        ok = [float(r["correct"]) for r in rs if not r["extraction_failed"]]
        out.append({
            "model": model, "dataset": ds, "condition": cond, "n": len(rs), "acc": acc[0], "lo": acc[1], "hi": acc[2],
            "extraction_failure_rate": fail / len(rs), "n_extraction_failures": fail,
            "acc_given_extracted": sum(ok) / len(ok) if ok else float("nan"),
            "truncated_rate": sum(r.get("finish_reason") == "length" for r in rs) / len(rs),
        })  # fmt: skip
    return out


def retrieval_rows(ev: list[dict]) -> list[dict[str, Any]]:
    """Retrieval recall@k per dataset (model-independent; de-duplicated by item id)."""
    seen: dict[tuple, dict] = {}
    for r in ev:
        if r["condition"] == "retrieved" and r.get("retrieval"):
            seen.setdefault((r["dataset"], r["id"]), r["retrieval"])
    out = []
    for ds in sorted({k[0] for k in seen}):
        recs = [v for k, v in seen.items() if k[0] == ds]

        def mean(key: str, recs: list[dict] = recs) -> tuple[float, int]:
            vals = [float(x[key]) for x in recs if x.get(key) is not None]
            return (sum(vals) / len(vals) if vals else float("nan"), len(vals))

        out.append({
            "dataset": ds, "retriever": recs[0].get("retriever"), "k_rows": recs[0].get("k_rows"),
            "k_sentences": recs[0].get("k_sentences"), "n_items": len(recs),
            "row_recall": mean("row_recall"), "sent_recall": mean("sent_recall"),
            "recall": mean("recall"), "all_gold_retrieved": mean("all_gold_retrieved"),
        })  # fmt: skip
    return out


def attribution_rows(ev: list[dict]) -> list[dict[str, Any]]:
    """Accuracy in the retrieved condition split by whether all gold evidence was retrieved."""
    groups: dict[tuple, list[float]] = defaultdict(list)
    for r in ev:
        if r["condition"] == "retrieved" and r.get("retrieval") and r["retrieval"].get("all_gold_retrieved") is not None:
            groups[(r["model"], r["dataset"], bool(r["retrieval"]["all_gold_retrieved"]))].append(float(r["correct"]))
    return [
        {"model": m, "dataset": ds, "all_gold_retrieved": hit, "n": len(v), "acc": sum(v) / len(v)}
        for (m, ds, hit), v in sorted(groups.items())
    ]


def mcnemar_rows(ev: list[dict]) -> list[dict[str, Any]]:
    """Paired McNemar tests between conditions on the items both conditions answered."""
    idx: dict[tuple, dict[str, bool]] = defaultdict(dict)
    for r in ev:
        idx[(r["model"], r["dataset"], r["condition"])][r["id"]] = bool(r["correct"])
    out = []
    for model, ds in sorted({(k[0], k[1]) for k in idx}):
        for a, b in PAIRS:
            da, db = idx.get((model, ds, a)), idx.get((model, ds, b))
            if not da or not db:
                continue
            ids = sorted(set(da) & set(db))
            res = mcnemar_from_pairs([da[i] for i in ids], [db[i] for i in ids])
            out.append({
                "model": model, "dataset": ds, "a": a, "b": b, **res,
                "acc_a": sum(da[i] for i in ids) / len(ids), "acc_b": sum(db[i] for i in ids) / len(ids),
            })  # fmt: skip
    return out


def taxonomy_rows(ev: list[dict]) -> list[dict[str, Any]]:
    groups: dict[tuple, Counter] = defaultdict(Counter)
    for r in ev:
        if not r["correct"]:
            groups[(r["model"], r["dataset"], r["condition"])][r["error_label"]] += 1
    return [
        {"model": m, "dataset": ds, "condition": c, "n_errors": sum(cnt.values()), **{lab: cnt.get(lab, 0) for lab in LABELS}}
        for (m, ds, c), cnt in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], CONDITION_ORDER.index(kv[0][2])))
    ]


def latency_rows(ev: list[dict]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in ev:
        groups[(r["model"], r["condition"])].append(r)

    def avg(rs: list[dict], key: str) -> float:
        vals = [r[key] for r in rs if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    return [
        {"model": m, "condition": c, "n": len(rs), "mean_latency_s": avg(rs, "latency_s"),
         "mean_prompt_tokens": avg(rs, "prompt_tokens"), "mean_completion_tokens": avg(rs, "completion_tokens")}
        for (m, c), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], CONDITION_ORDER.index(kv[0][1])))
    ]  # fmt: skip


def write_error_review(ev: list[dict], path: Path, n_per_model: int = 50, seed: int = 0, force: bool = False) -> bool:
    """Sample wrong answers (context conditions only) for manual review.

    Never overwrites an existing file unless ``force``: it may contain manual labels.
    """
    if path.exists() and not force:
        return False
    rng = random.Random(seed)
    rows = []
    for model in _models(ev):
        errs = sorted(
            (r for r in ev if r["model"] == model and not r["correct"] and r["condition"] != "closed_book"),
            key=lambda r: (r["dataset"], r["id"], r["condition"]),
        )
        for r in rng.sample(errs, min(n_per_model, len(errs))):
            rows.append([model, r["dataset"], r["condition"], r["id"], r["question"], r["gold"], r["scale"],
                         r["extracted_raw"], r["response"], r["error_label"], ""])  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "dataset", "condition", "id", "question", "gold", "gold_scale", "prediction",
                    "reasoning", "auto_label", "manual_label"])  # fmt: skip
        w.writerows(rows)
    return True


def build_tables(ev: list[dict], mc: list[dict], n_boot: int = 2000) -> tuple[dict[str, str], list[dict], dict[str, Any]]:
    """Markdown tables, long-form summary rows, and the computed objects (for plotting)."""
    tables: dict[str, str] = {}
    summary: list[dict[str, Any]] = []
    computed: dict[str, Any] = {}

    def add(table: str, metric: str, value: Any, **kw: Any) -> None:
        summary.append({"table": table, "model": kw.get("model", ""), "dataset": kw.get("dataset", ""),
                        "condition": kw.get("condition", ""), "metric": metric, "n": kw.get("n", ""),
                        "value": value, "ci_lo": kw.get("lo", ""), "ci_hi": kw.get("hi", "")})  # fmt: skip

    if ev:
        acc = computed["accuracy"] = accuracy_rows(ev, n_boot)
        conds = _conds(ev)
        for ds in sorted({a["dataset"] for a in acc}, key=lambda d: (d == "all", d)):
            cell = {(a["model"], a["condition"]): a for a in acc if a["dataset"] == ds}
            rows = [[m] + [_ci(cell[(m, c)]["acc"], cell[(m, c)]["lo"], cell[(m, c)]["hi"]) + f" (n={cell[(m, c)]['n']})"
                           if (m, c) in cell else "TBD" for c in conds] for m in _models(ev)]  # fmt: skip
            tables[f"accuracy_{ds}"] = (
                f"Accuracy % [95% bootstrap CI], dataset = {ds}. Extraction failures count as not correct here "
                "and are reported separately below.\n\n" + md_table(["model", *conds], rows)
            )
        tables["extraction_failures"] = md_table(
            ["model", "dataset", "condition", "n", "extraction failures", "failure rate %", "accuracy % given extracted", "hit max_tokens %"],
            [[a["model"], a["dataset"], a["condition"], a["n"], a["n_extraction_failures"], _pct(a["extraction_failure_rate"]),
              _pct(a["acc_given_extracted"]), _pct(a["truncated_rate"])] for a in acc if a["dataset"] != "all"],
        )  # fmt: skip
        for a in acc:
            kw = {"model": a["model"], "dataset": a["dataset"], "condition": a["condition"], "n": a["n"]}
            add("accuracy", "accuracy", a["acc"], lo=a["lo"], hi=a["hi"], **kw)
            add("accuracy", "extraction_failure_rate", a["extraction_failure_rate"], **kw)
            add("accuracy", "accuracy_given_extracted", a["acc_given_extracted"], **kw)

        ret = computed["retrieval"] = retrieval_rows(ev)
        if ret:
            tables["retrieval_recall"] = md_table(
                ["dataset", "retriever", "k rows + k sentences", "items", "row recall %", "sentence recall %", "evidence recall %", "all gold retrieved %"],
                [[r["dataset"], r["retriever"], f"{r['k_rows']}+{r['k_sentences']}", r["n_items"],
                  f"{_pct(r['row_recall'][0])} (n={r['row_recall'][1]})", f"{_pct(r['sent_recall'][0])} (n={r['sent_recall'][1]})",
                  f"{_pct(r['recall'][0])} (n={r['recall'][1]})", f"{_pct(r['all_gold_retrieved'][0])} (n={r['all_gold_retrieved'][1]})"]
                 for r in ret],
            )  # fmt: skip
            for r in ret:
                for key in ("row_recall", "sent_recall", "recall", "all_gold_retrieved"):
                    add("retrieval", key, r[key][0], dataset=r["dataset"], condition="retrieved", n=r[key][1])
            att = attribution_rows(ev)
            tables["retrieval_attribution"] = (
                "Accuracy in the `retrieved` condition, split by whether all gold evidence was retrieved.\n\n"
                + md_table(["model", "dataset", "all gold retrieved", "n", "accuracy %"],
                           [[a["model"], a["dataset"], "yes" if a["all_gold_retrieved"] else "no", a["n"], _pct(a["acc"])] for a in att])
            )  # fmt: skip
            for a in att:
                add("retrieval_attribution", f"accuracy_all_gold_{'yes' if a['all_gold_retrieved'] else 'no'}", a["acc"],
                    model=a["model"], dataset=a["dataset"], condition="retrieved", n=a["n"])  # fmt: skip

        mcn = computed["mcnemar"] = mcnemar_rows(ev)
        if mcn:

            def fmt(rows: list[dict]) -> str:
                return md_table(
                    ["model", "dataset", "A", "B", "paired n", "acc A %", "acc B %", "only A correct", "only B correct", "McNemar exact p"],
                    [[m["model"], m["dataset"], m["a"], m["b"], m["n"], _pct(m["acc_a"]), _pct(m["acc_b"]), m["only_a"], m["only_b"],
                      f"{m['p_value']:.4g}"] for m in rows],
                )  # fmt: skip

            main = [m for m in mcn if m["a"] != "full_context_rowwise"]
            abl = [m for m in mcn if m["a"] == "full_context_rowwise"]
            if main:
                tables["mcnemar"] = "Paired comparisons (uncorrected p-values; many tests are run).\n\n" + fmt(main)
            if abl:
                tables["serialisation_ablation"] = "Row-wise (A) vs. markdown (B) table serialisation on full context.\n\n" + fmt(
                    abl
                )
            for m in mcn:
                add("mcnemar", f"p_value[{m['a']} vs {m['b']}]", m["p_value"], model=m["model"], dataset=m["dataset"], n=m["n"])

        tax = computed["taxonomy"] = taxonomy_rows(ev)
        if tax:
            tables["error_taxonomy"] = "Counts of rule-based error labels among wrong answers.\n\n" + md_table(
                ["model", "dataset", "condition", "errors", *LABELS],
                [[t["model"], t["dataset"], t["condition"], t["n_errors"], *[t[lab] for lab in LABELS]] for t in tax],
            )
            for t in tax:
                for lab in LABELS:
                    add(
                        "error_taxonomy",
                        lab,
                        t[lab],
                        model=t["model"],
                        dataset=t["dataset"],
                        condition=t["condition"],
                        n=t["n_errors"],
                    )
        tables["latency_tokens"] = md_table(
            ["model", "condition", "n", "mean latency s", "mean prompt tokens", "mean completion tokens"],
            [[r["model"], r["condition"], r["n"], f"{r['mean_latency_s']:.2f}", f"{r['mean_prompt_tokens']:.0f}",
              f"{r['mean_completion_tokens']:.0f}"] for r in latency_rows(ev)],
        )  # fmt: skip

    if mc:
        pos = computed["positional"] = {m: positional_metrics([r for r in mc if r["model"] == m], n_boot) for m in _models(mc)}
        rows, rows2 = [], []
        for m, p in pos.items():
            ab = p["acc_by_gold_position"]
            rows.append([m, p["n_items"], *[_ci(ab[x]["acc"], ab[x]["lo"], ab[x]["hi"]) for x in LETTERS],
                         _ci(*p["permutation_avg_acc"].values()), _ci(p["consistency"]["rate"], p["consistency"]["lo"], p["consistency"]["hi"]),
                         _pct(p["extraction_failure_rate"])])  # fmt: skip
            tot, wtot = sum(p["pick_counts"].values()) or 1, sum(p["pick_counts_when_wrong"].values()) or 1
            rows2.append([m, *[f"{_pct(p['pick_counts'][x] / tot)} ({p['pick_counts'][x]})" for x in LETTERS],
                          f"{p['chi2_picks']['chi2']:.2f}", f"{p['chi2_picks']['p_value']:.4g}",
                          *[f"{_pct(p['pick_counts_when_wrong'][x] / wtot)} ({p['pick_counts_when_wrong'][x]})" for x in LETTERS],
                          f"{p['chi2_picks_when_wrong']['chi2']:.2f}", f"{p['chi2_picks_when_wrong']['p_value']:.4g}"])  # fmt: skip
            for x in LETTERS:
                add("positional", f"acc_gold_at_{x}", ab[x]["acc"], model=m, lo=ab[x]["lo"], hi=ab[x]["hi"], n=ab[x]["n"])
                add("positional", f"pick_share_{x}", p["pick_counts"][x] / tot, model=m, n=tot)
                add("positional", f"pick_share_when_wrong_{x}", p["pick_counts_when_wrong"][x] / wtot, model=m, n=wtot)
            add("positional", "permutation_avg_acc", p["permutation_avg_acc"]["acc"], model=m, n=p["n_calls"],
                lo=p["permutation_avg_acc"]["lo"], hi=p["permutation_avg_acc"]["hi"])  # fmt: skip
            add("positional", "consistency", p["consistency"]["rate"], model=m, n=p["consistency"]["n"],
                lo=p["consistency"]["lo"], hi=p["consistency"]["hi"])  # fmt: skip
            add("positional", "chi2_p_value_picks", p["chi2_picks"]["p_value"], model=m, n=tot)
            add("positional", "chi2_p_value_picks_when_wrong", p["chi2_picks_when_wrong"]["p_value"], model=m, n=wtot)
            add("positional", "extraction_failure_rate", p["extraction_failure_rate"], model=m, n=p["n_calls"])
        tables["positional_bias"] = (
            "Accuracy % [95% CI] by gold position; permutation-averaged accuracy (CI clustered by item); consistency = same "
            "underlying option chosen in all 4 rotations (items with 4 parsed answers).\n\n"
            + md_table(["model", "items", "gold at A", "gold at B", "gold at C", "gold at D", "permutation-avg acc", "consistency", "extraction failure %"], rows)
            + "\nLetter choice distribution, % (count), with chi-square tests against uniform (dof = 3). Under cyclic rotation every "
            "option occupies every position once, so a position-independent chooser picks each letter equally often.\n\n"
            + md_table(["model", "A", "B", "C", "D", "chi2", "p", "A when wrong", "B when wrong", "C when wrong", "D when wrong", "chi2 (wrong)", "p (wrong)"], rows2)
        )  # fmt: skip
    return tables, summary, computed


def write_summary_csv(summary: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["table", "model", "dataset", "condition", "metric", "n", "value", "ci_lo", "ci_hi"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary)


# ----------------------------------------------------------------------------- plots


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _grouped_bars(ax: Any, cats: list[str], series: list[str], get: Any, colors: dict[str, str]) -> None:
    """Grouped bars with CI whiskers. ``get(series, cat)`` -> (value, lo, hi) or None."""
    w = 0.8 / max(len(series), 1)
    for j, s in enumerate(series):
        xs, ys, los, his = [], [], [], []
        for i, c in enumerate(cats):
            v = get(s, c)
            if v is None or v[0] != v[0]:
                continue
            xs.append(i - 0.4 + w * (j + 0.5))
            ys.append(100 * v[0])
            los.append(100 * (v[0] - v[1]))
            his.append(100 * (v[2] - v[0]))
        ax.bar(xs, ys, width=w * 0.88, color=colors[s], label=s, yerr=[los, his],
               error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 2})  # fmt: skip
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 100)
    _style(ax)


def make_plots(computed: dict[str, Any], plot_dir: Path) -> list[str]:
    """Write PNG plots for whatever results exist; returns the files written."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "figure.dpi": 150, "savefig.bbox": "tight"})  # fmt: skip
    plot_dir.mkdir(parents=True, exist_ok=True)
    written = []
    acc = computed.get("accuracy") or []
    models = sorted({a["model"] for a in acc} | set(computed.get("positional") or {}))
    colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}  # colour follows the model everywhere

    if acc:
        datasets = sorted({a["dataset"] for a in acc if a["dataset"] != "all"})
        conds = [c for c in CONDITION_ORDER if any(a["condition"] == c for a in acc)]
        cell = {(a["model"], a["dataset"], a["condition"]): (a["acc"], a["lo"], a["hi"]) for a in acc}
        fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 4), sharey=True, squeeze=False)
        for ax, ds in zip(axes[0], datasets, strict=True):
            _grouped_bars(ax, conds, sorted({a["model"] for a in acc}), lambda s, c, ds=ds: cell.get((s, ds, c)), colors)
            ax.set_title(f"{ds}: accuracy by context condition")
            ax.set_xticklabels([c.replace("_", "\n") for c in conds])
        axes[0][0].set_ylabel("accuracy % (95% bootstrap CI)")
        axes[0][-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.savefig(plot_dir / "accuracy_by_condition.png")
        plt.close(fig)
        written.append("accuracy_by_condition.png")

    tax = computed.get("taxonomy") or []
    if tax:
        conds = [c for c in CONDITION_ORDER if any(t["condition"] == c for t in tax)]
        tmodels = sorted({t["model"] for t in tax})
        lab_colors = {lab: PALETTE[i] for i, lab in enumerate(LABELS[:-1])} | {"other": "#9c9c9c"}
        fig, axes = plt.subplots(1, len(conds), figsize=(3.4 * len(conds), 0.6 * len(tmodels) + 2.2), sharey=True, squeeze=False)
        for ax, c in zip(axes[0], conds, strict=True):
            left = [0.0] * len(tmodels)
            for lab in LABELS:
                vals = [sum(t[lab] for t in tax if t["model"] == m and t["condition"] == c) for m in tmodels]
                ax.barh(tmodels, vals, left=left, color=lab_colors[lab], edgecolor="white", linewidth=1.5, label=lab, height=0.6)
                left = [a + b for a, b in zip(left, vals, strict=True)]
            ax.set_title(c.replace("_", " "))
            ax.set_xlabel("wrong answers (count)")
            _style(ax)
            ax.yaxis.grid(False)
            ax.xaxis.grid(True, color=GRID, linewidth=0.8)
            ax.invert_yaxis()
        axes[0][-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), title="auto label")
        fig.suptitle("Error taxonomy (rule-based labels, both datasets pooled)", x=0.02, ha="left", fontweight="bold")
        fig.savefig(plot_dir / "error_taxonomy.png")
        plt.close(fig)
        written.append("error_taxonomy.png")

    pos = computed.get("positional") or {}
    if pos:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        _grouped_bars(ax, [f"gold at {x}" for x in LETTERS], sorted(pos),
                      lambda s, c: tuple(pos[s]["acc_by_gold_position"][c[-1]][k] for k in ("acc", "lo", "hi")), colors)  # fmt: skip
        ax.set_ylabel("accuracy % (95% bootstrap CI)")
        ax.set_title("Multiple-choice accuracy by position of the gold option")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.savefig(plot_dir / "accuracy_by_gold_position.png")
        plt.close(fig)
        written.append("accuracy_by_gold_position.png")

        ms = sorted(pos)
        share = [[pos[m]["pick_counts"][x] / (sum(pos[m]["pick_counts"].values()) or 1) for x in LETTERS] for m in ms]
        cmap = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#519ced", "#0e3d7e"])  # one hue, light -> dark
        fig, ax = plt.subplots(figsize=(5, 0.7 * len(ms) + 1.6))
        im = ax.imshow(share, cmap=cmap, vmin=0.0, vmax=max(0.5, max(max(r) for r in share)), aspect="auto")
        ax.set_xticks(range(4))
        ax.set_xticklabels(list(LETTERS))
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels(ms)
        for i, row in enumerate(share):
            for j, v in enumerate(row):
                ax.text(j, i, f"{100 * v:.1f}%", ha="center", va="center", color="white" if v > 0.3 else INK)
        ax.set_xticks([x - 0.5 for x in range(1, 4)], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(ms))], minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0, colors=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title("Share of picks per letter (unbiased = 25% each)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).outline.set_visible(False)
        fig.savefig(plot_dir / "position_preference_heatmap.png")
        plt.close(fig)
        written.append("position_preference_heatmap.png")
    return written
