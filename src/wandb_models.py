"""Optional W&B logging for the two supervised models.

If `wandb` is installed and WANDB_API_KEY is available (environment or .env),
the run logs metrics, tables and artifacts to W&B. Otherwise the same payload
is saved locally under artifacts/wandb_payloads/ and a status row is written to
artifacts/metrics/wandb_model_runs.csv, so notebooks never fail without a key.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "artifacts" / "metrics"
PAYLOADS = ROOT / "artifacts" / "wandb_payloads"
STATUS = METRICS / "wandb_model_runs.csv"
PROJECT_DEFAULT = "paris2024-member1-athletes"


def _load_api_key():
    if os.getenv("WANDB_API_KEY"):
        return os.getenv("WANDB_API_KEY")
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith("WANDB_API_KEY="):
                value = line.split("=", 1)[1].strip()
                if value:
                    os.environ["WANDB_API_KEY"] = value
                    return value
    return None


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        return value.item()
    return value


def _write_status(row):
    METRICS.mkdir(parents=True, exist_ok=True)
    if STATUS.exists():
        history = pd.read_csv(STATUS)
        history = history[history["run_name"] != row["run_name"]]
    else:
        history = pd.DataFrame()
    history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
    history.to_csv(STATUS, index=False)


def log_model_run(run_name, group, metrics, config=None, artifacts=None, tables=None):
    """Log one model run to W&B, or save an offline payload when unavailable.

    Parameters
    ----------
    run_name : str
        Unique run name (also used for the local payload filename).
    group : str
        W&B group name, e.g. country-medal-regression.
    metrics : dict
        Scalar model metrics.
    config : dict, optional
        Model configuration / feature list.
    artifacts : list of dict, optional
        Each item: {"name": str, "type": str, "paths": [file or folder]}.
    tables : dict, optional
        Mapping table name -> DataFrame (logged as W&B tables when online).
    """
    project = os.getenv("WANDB_PROJECT", PROJECT_DEFAULT)
    api_key = _load_api_key()
    PAYLOADS.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)

    payload = {
        "run_name": run_name,
        "group": group,
        "project": project,
        "metrics": _jsonable(metrics or {}),
        "config": _jsonable(config or {}),
        "artifacts": _jsonable(artifacts or []),
        "tables": {
            name: {"rows": int(len(df)), "columns": [str(c) for c in df.columns]}
            for name, df in (tables or {}).items()
        },
    }
    payload_path = PAYLOADS / f"{run_name}.json"
    payload_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    wandb_installed = True
    try:
        import wandb
    except Exception as exc:  # package not installed
        wandb_installed = False
        status = "skipped_no_wandb_package"
        message = f"wandb package not installed: {type(exc).__name__}: {exc}"

    if wandb_installed:
        if not api_key:
            status = "skipped_no_api_key"
            message = "WANDB_API_KEY not found in environment or .env; saved local payload only"
        else:
            run = None
            try:
                os.environ["WANDB_API_KEY"] = api_key
                run = wandb.init(project=project, name=run_name, group=group, config=config or {}, reinit=True)
                numeric_metrics = {}
                for key, value in (metrics or {}).items():
                    try:
                        if value is not None and not pd.isna(value):
                            numeric_metrics[str(key)] = float(value)
                    except (TypeError, ValueError):
                        pass
                run.log(numeric_metrics)
                run.summary.update(numeric_metrics)
                for table_name, df in (tables or {}).items():
                    try:
                        run.log({table_name: wandb.Table(dataframe=df)})
                    except Exception:
                        pass
                for spec in artifacts or []:
                    art = wandb.Artifact(spec["name"], type=spec.get("type", "artifact"))
                    for path_value in spec.get("paths", []):
                        path = Path(path_value)
                        if path.is_dir():
                            art.add_dir(str(path))
                        elif path.exists():
                            art.add_file(str(path))
                    run.log_artifact(art)
                status = "logged"
                message = f"logged to W&B project {project}"
            except Exception as exc:
                status = "error"
                message = f"{type(exc).__name__}: {exc}"
            finally:
                if run is not None:
                    try:
                        run.finish()
                    except Exception:
                        pass

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_name": run_name,
        "group": group,
        "project": project,
        "status": status,
        "wandb_installed": wandb_installed,
        "api_key_present": bool(api_key),
        "message": message,
        "payload_path": str(payload_path.relative_to(ROOT)),
    }
    _write_status(row)
    print(f"W&B status for {run_name}: {status} | {message} | local payload: {row['payload_path']}")
    return row
