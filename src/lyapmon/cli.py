"""Command-line interface.

    lyapmon simulate   run the feedback-loop demo and print the stability trace
    lyapmon check      run one monitor cycle from the shell (BashOperator-friendly)
    lyapmon report     summarise a JSONL history file
"""

from __future__ import annotations

import argparse
import json
import sys

from .drift import Status
from .monitor import LyapunovMonitor
from .sim import SimConfig, run_simulation
from .store import JSONLStore

_STATUS_MARK = {
    Status.WARMING_UP: "·",
    Status.STABLE: "✓",
    Status.WARNING: "!",
    Status.UNSTABLE: "✗",
}


def _cmd_simulate(args: argparse.Namespace) -> int:
    cfg = SimConfig(
        feedback_gain=args.feedback_gain,
        cycles=args.cycles,
        label_delay=args.label_delay,
        seed=args.seed,
    )
    result = run_simulation(cfg)
    g_crit = 1.0 / cfg.amplification

    print(
        f"feedback gain g={cfg.feedback_gain} (critical g*={g_crit:.3f}) — "
        f"loop is {'UNSTABLE' if cfg.feedback_gain > g_crit else 'stable'} by construction\n"
    )
    print(f"{'cyc':>3} {'eval_loss':>9} {'V':>9} {'dV':>9} {'drift':>9} {'thr':>8}  status")
    for r in result.records:
        mark = _STATUS_MARK.get(r["status"], "?")
        print(
            f"{r['cycle']:>3} {r['eval_loss']:>9.4f} {r['V']:>9.3f} {r['delta_V']:>+9.3f} "
            f"{r['drift']:>+9.4f} {r['threshold']:>8.4f}  {mark} {r['status']}"
        )

    print()
    if result.lyapmon_detect is not None:
        print(f"lyapmon UNSTABLE at cycle {result.lyapmon_detect}")
    else:
        print("lyapmon: no instability detected")
    if result.naive_detect is not None:
        print(f"naive eval-loss alarm (mean+3σ, 2 consecutive) at cycle {result.naive_detect}")
    else:
        print("naive eval-loss alarm: never fired")
    if result.lead_time is not None:
        print(f"lead time: {result.lead_time} cycles")

    if args.plot:
        _plot(result, args.plot)
        print(f"plot written to {args.plot}")
    return 0


def _plot(result, path: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: pip install 'lyapmon[plot]'", file=sys.stderr)
        raise SystemExit(2) from None

    cycles = [r["cycle"] for r in result.records]
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    axes[0].plot(cycles, [r["eval_loss"] for r in result.records], color="tab:blue")
    axes[0].set_ylabel("eval loss (holdout)")
    axes[0].set_yscale("log")
    axes[1].plot(cycles, [max(r["V"], 1e-3) for r in result.records], color="tab:purple")
    axes[1].set_ylabel("V(x)")
    axes[1].set_yscale("log")
    axes[2].plot(cycles, [r["drift"] for r in result.records], color="tab:red", label="drift D̂")
    thresholds = [r["threshold"] for r in result.records]
    axes[2].plot(cycles, thresholds, "--", color="gray", label="threshold")
    axes[2].axhline(0, color="black", lw=0.5)
    axes[2].set_ylabel("E[ΔV] estimate")
    axes[2].set_xlabel("retraining cycle")
    axes[2].legend()
    for ax in axes:
        if result.lyapmon_detect is not None:
            ax.axvline(result.lyapmon_detect, color="tab:red", ls=":", label="lyapmon alarm")
        if result.naive_detect is not None:
            ax.axvline(result.naive_detect, color="tab:blue", ls=":", label="naive alarm")
    axes[0].legend(loc="upper left")
    fig.suptitle(f"lyapmon feedback-loop demo (g={result.config.feedback_gain})")
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def _cmd_check(args: argparse.Namespace) -> int:
    metrics = json.loads(args.metrics) if args.metrics else json.load(sys.stdin)
    features = args.features.split(",") if args.features else sorted(metrics)
    monitor = LyapunovMonitor(
        features=features,
        warmup=args.warmup,
        store=JSONLStore(args.history),
    )
    verdict = monitor.observe(metrics, cycle_id=args.cycle_id)
    print(json.dumps(verdict.to_record(), indent=2))
    if args.fail_on_unstable and verdict.unstable:
        return 1
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    records, _ = JSONLStore(args.history).load()
    if not records:
        print(f"no records in {args.history}", file=sys.stderr)
        return 1
    counts: dict[str, int] = {}
    for r in records:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    last = records[-1]
    print(f"history: {args.history}")
    print(f"cycles:  {len(records)}  ({', '.join(f'{k}={v}' for k, v in sorted(counts.items()))})")
    print(
        f"latest:  cycle {last['cycle_id']} {last['status']}  "
        f"V={last['V']:.4f} dV={last['delta_V']:+.4f} "
        f"drift={last['drift_estimate']:+.5f} (thr {last['threshold']:.5f})"
    )
    unstable = [r for r in records if r["status"] == Status.UNSTABLE]
    if unstable:
        print(f"first UNSTABLE: cycle {unstable[0]['cycle_id']}")
        contrib = unstable[0].get("top_contributors") or []
        if contrib:
            print("  contributors: " + ", ".join(f"{n} ({s:.0%})" for n, s in contrib))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lyapmon", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("simulate", help="run the feedback-loop demo")
    p_sim.add_argument("--feedback-gain", type=float, default=0.65)
    p_sim.add_argument("--cycles", type=int, default=80)
    p_sim.add_argument("--seed", type=int, default=7)
    p_sim.add_argument("--label-delay", type=int, default=0,
                       help="cycles until outcome labels arrive (eval lags this much)")
    p_sim.add_argument("--plot", metavar="PNG", help="write a 3-panel plot")
    p_sim.set_defaults(fn=_cmd_simulate)

    p_check = sub.add_parser("check", help="run one monitor cycle")
    p_check.add_argument("--history", required=True, help="JSONL history path")
    p_check.add_argument("--metrics", help="JSON dict of metrics (default: stdin)")
    p_check.add_argument("--features", help="comma-separated feature order")
    p_check.add_argument("--warmup", type=int, default=10)
    p_check.add_argument("--cycle-id", default=None)
    p_check.add_argument("--fail-on-unstable", action="store_true")
    p_check.set_defaults(fn=_cmd_check)

    p_report = sub.add_parser("report", help="summarise a history file")
    p_report.add_argument("--history", required=True)
    p_report.set_defaults(fn=_cmd_report)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
