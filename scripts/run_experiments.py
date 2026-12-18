"""Step 8.5: Sequential Experiment Runner for EXP-01 through EXP-08.

Runs each experiment in an isolated subprocess so Apple MPS memory is
completely released between experiments, verifies outputs, generates training
curves, and writes final comparison CSV/JSON/Markdown reports.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.training.engine import train_model
from src.training.training_config import TrainingConfig, generate_all_training_configs
from src.utils.training_plots import plot_experiment_curves, plot_overall_comparison


def is_experiment_completed(cfg: TrainingConfig) -> bool:
    """Return True if summary, best_model.pt, and history CSV all exist."""
    return (
        (cfg.log_dir / "experiment_summary.json").exists()
        and (cfg.checkpoint_dir / "best_model.pt").exists()
        and (cfg.log_dir / "training_history.csv").exists()
    )


def run_single_experiment(exp_id: str, project_root: Path, force: bool = False) -> dict[str, Any]:
    """Run (or resume) a single experiment by ID."""
    configs = {c.experiment_id: c for c in generate_all_training_configs(project_root)}
    if exp_id not in configs:
        raise ValueError(f"Unknown experiment ID: {exp_id}")
    cfg = configs[exp_id]

    if not force and is_experiment_completed(cfg):
        print(f"[{exp_id}] Already completed; verifying and skipping.", flush=True)
        summary = json.loads((cfg.log_dir / "experiment_summary.json").read_text(encoding="utf-8"))
        plot_experiment_curves(cfg.log_dir / "training_history.csv", cfg.log_dir, exp_id)
        return summary

    summary = train_model(config=cfg, project_root=project_root, resume=not force)
    plot_experiment_curves(Path(summary["history_csv_path"]), cfg.log_dir, exp_id)
    return summary


def generate_comparison_reports(project_root: Path) -> None:
    """Aggregate all completed experiment summaries into CSV, JSON, chart, and Markdown."""
    configs = generate_all_training_configs(project_root)
    rows: list[dict[str, Any]] = []
    for cfg in configs:
        summary_path = cfg.log_dir / "experiment_summary.json"
        if summary_path.exists():
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            rows.append(s)
        else:
            rows.append({
                "experiment_id": cfg.experiment_id,
                "experiment_slug": cfg.experiment_slug,
                "model_name": cfg.model_name,
                "imbalance_strategy": cfg.imbalance_strategy,
                "status": "incomplete_or_failed",
            })

    comp_df = pd.DataFrame(rows)
    training_dir = project_root / "results" / "training"
    comp_csv = training_dir / "experiment_comparison.csv"
    comp_json = training_dir / "experiment_comparison.json"
    comp_df.to_csv(comp_csv, index=False)
    comp_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    completed_df = comp_df[comp_df["status"] == "completed"].copy()
    if len(completed_df) > 0:
        plot_overall_comparison(completed_df, training_dir / "experiment_comparison_chart.png")

    report_path = project_root / "documentation" / "full_training_experiment_report.md"
    total_sec = sum(float(r.get("total_duration_sec") or 0.0) for r in rows)
    lines = [
        "# Step 8.5: Full Training Experiment Report (EXP-01 to EXP-08)",
        "",
        f"- **Total Experiments Completed:** {len(completed_df)} / {len(configs)}",
        f"- **Total Training Duration:** {total_sec / 60.0:.2f} minutes ({total_sec:.1f}s)",
        "",
        "## Experiment Comparison (HAM10000 Validation Set)",
        "| ID | Model | Strategy | Status | Epochs | Best Epoch | Val Macro F1 | Val Bal Acc | Val Acc | Val Prec | Val Rec | Duration (s) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        if r.get("status") == "completed":
            lines.append(
                f"| {r['experiment_id']} | {r['model_name']} | {r['imbalance_strategy']} | "
                f"{r['status']} | {r['epochs_completed']} | {r['best_epoch']} | "
                f"{r['best_val_macro_f1']:.4f} | {r['best_val_balanced_accuracy']:.4f} | "
                f"{r['best_val_accuracy']:.4f} | {r['best_val_precision_macro']:.4f} | "
                f"{r['best_val_recall_macro']:.4f} | {r['total_duration_sec']:.1f} |"
            )
        else:
            lines.append(
                f"| {r['experiment_id']} | {r['model_name']} | {r['imbalance_strategy']} | "
                f"{r.get('status')} | — | — | — | — | — | — | — | — |"
            )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, help="Run single experiment (e.g. EXP-01)")
    parser.add_argument("--all", action="store_true", help="Run all 8 experiments sequentially in fresh subprocesses")
    parser.add_argument("--force", action="store_true", help="Force rerun even if completed")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]

    if args.exp:
        run_single_experiment(args.exp, project_root, force=args.force)
        return 0

    if args.all:
        configs = generate_all_training_configs(project_root)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(project_root)
        for cfg in configs:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--exp", cfg.experiment_id]
            if args.force:
                cmd.append("--force")
            print(f"\n=== Launching {cfg.experiment_id} ({cfg.model_name} + {cfg.imbalance_strategy}) ===", flush=True)
            proc = subprocess.run(cmd, env=env)
            if proc.returncode != 0:
                print(f"Experiment {cfg.experiment_id} failed with exit code {proc.returncode}. Stopping.", file=sys.stderr)
                generate_comparison_reports(project_root)
                return proc.returncode

        generate_comparison_reports(project_root)
        print("All 8 experiments completed and comparison reports generated.")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
