"""Run a step written by the user: Python source that defines `clean(df)`.

It runs in a separate process so that a crash or endless loop cannot take the app down.
This is NOT a sandbox: the code can do anything the person running the app can do.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

TIMEOUT = 60
ROOT = Path(__file__).resolve().parent.parent


def execute(df: pd.DataFrame, code: str = "") -> pd.DataFrame:
    if os.getenv("DATA_KITCHEN_CUSTOM_CODE", "1") == "0":
        raise ValueError("Custom code is switched off (DATA_KITCHEN_CUSTOM_CODE=0)")
    if not code.strip():
        raise ValueError("the code is empty")
    # Keep connection strings, keys and the server's secrets out of the child's environment.
    environment = {k: v for k, v in os.environ.items()
                   if not k.startswith(("MONGO", "KAGGLE", "SECRET", "ADMIN", "HF_", "GOOGLE", "DATA_KITCHEN"))}

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "step.py").write_text(code, encoding="utf-8")
        df.to_pickle(folder / "in.pkl")
        try:
            done = subprocess.run(
                [sys.executable, "-W", "ignore", "-m", "algortihms.custom", str(folder)],
                cwd=ROOT, env=environment, capture_output=True, text=True, timeout=TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            raise ValueError(f"the code ran for more than {TIMEOUT} seconds") from None
        if done.returncode:
            lines = done.stderr.strip().splitlines()
            raise ValueError(lines[-1] if lines else "the code stopped unexpectedly")
        return pd.read_pickle(folder / "out.pkl")


def _child(folder):
    import numpy as np

    scope = {"pd": pd, "np": np}
    exec(compile((folder / "step.py").read_text(encoding="utf-8"), "your code", "exec"), scope)
    if not callable(scope.get("clean")):
        raise SystemExit("define a function called clean(df)")
    result = scope["clean"](pd.read_pickle(folder / "in.pkl"))
    if not isinstance(result, pd.DataFrame):
        raise SystemExit("clean(df) must return a DataFrame")
    result.to_pickle(folder / "out.pkl")


if __name__ == "__main__":
    _child(Path(sys.argv[1]))
