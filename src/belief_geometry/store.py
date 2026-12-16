from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel

from belief_geometry import __version__


def run_identity(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{canonical}{__version__}".encode()).hexdigest()[:12]


def describe_environment() -> dict[str, Any]:
    pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return {
        "belief_geometry": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cpu": _processor_name(),
        "logical_cores": os.cpu_count(),
        "memory_gb": round(pages / 2**30, 1),
        "system": platform.system(),
        "kernel": platform.release(),
    }


def _processor_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


@dataclass(frozen=True)
class RunWriter:
    path: Path

    def log(self, message: str) -> None:
        with (self.path / "log.txt").open("a") as stream:
            stream.write(message + "\n")


class ResultStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def directory(self, experiment: str, config: BaseModel) -> Path:
        return self.root / experiment / run_identity(config.model_dump(mode="json"))

    def completed(self, experiment: str, config: BaseModel) -> bool:
        return (self.directory(experiment, config) / "metrics.parquet").exists()

    @contextmanager
    def recording(self, experiment: str, config: BaseModel) -> Iterator[RunWriter]:
        final = self.directory(experiment, config)
        final.parent.mkdir(parents=True, exist_ok=True)
        working = Path(tempfile.mkdtemp(prefix=f".{final.name}-", dir=final.parent))
        try:
            payload = config.model_dump(mode="json")
            (working / "config.json").write_text(json.dumps(payload, indent=2) + "\n")
            (working / "env.json").write_text(json.dumps(describe_environment(), indent=2) + "\n")
            (working / "log.txt").touch()
            yield RunWriter(working)
            if final.exists():
                shutil.rmtree(final)
            working.rename(final)
        except BaseException:
            shutil.rmtree(working, ignore_errors=True)
            raise

    def _failure_path(self, experiment: str, config: BaseModel) -> Path:
        directory = self.directory(experiment, config)
        return directory.with_name(f"{directory.name}.failed.txt")

    def record_failure(self, experiment: str, config: BaseModel, reason: str) -> None:
        path = self._failure_path(experiment, config)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(reason + "\n")

    def clear_failure(self, experiment: str, config: BaseModel) -> None:
        self._failure_path(experiment, config).unlink(missing_ok=True)

    def failure(self, experiment: str, config: BaseModel) -> str:
        path = self._failure_path(experiment, config)
        return path.read_text().strip() if path.exists() else "training has not run"

    def metrics(self, experiment: str, config: BaseModel) -> pl.DataFrame:
        return pl.read_parquet(self.directory(experiment, config) / "metrics.parquet")
