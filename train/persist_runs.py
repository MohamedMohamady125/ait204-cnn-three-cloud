"""Insert the two training runs into the Supabase runs table.

Run once after the weights are committed, so the weights_pointer can
reference the exact commit:

    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... \
        python train/persist_runs.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from supabase import create_client

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    metrics = json.loads((ROOT / "docs/report/metrics.json").read_text())
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    client = create_client(os.environ["SUPABASE_URL"],
                           os.environ["SUPABASE_SERVICE_ROLE_KEY"])

    for name, m in metrics.items():
        hist = m["history"]
        row = {
            "model_name": name,
            "dataset": "CIFAR-10",
            "epochs": m["epochs"],
            "lr": m["lr"],
            "batch_size": m["batch_size"],
            "optimizer": m["optimizer"],
            "techniques": m["techniques"],
            "train_metrics": {"loss": hist["train_loss"],
                              "acc": hist["train_acc"]},
            "val_metrics": {"loss": hist["val_loss"],
                            "acc": hist["val_acc"]},
            "test_metrics": {
                "test_top1_acc": m["test_top1_acc"],
                "confusion_matrix": m["confusion_matrix"],
                "per_class_precision": m["per_class_precision"],
                "per_class_recall": m["per_class_recall"],
            },
            "weights_pointer": f"models/{name}.pt @ {sha}",
        }
        res = client.table("runs").insert(row).execute()
        print(f"{name}: run {res.data[0]['id']}")


if __name__ == "__main__":
    sys.exit(main())
