"""Run TLA+ model checking via everystate (if installed) or pinned SHA-256 TLC jar."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

TLC_VERSION = "1.7.4"
TLC_URL = f"https://github.com/tlaplus/tlaplus/releases/download/v{TLC_VERSION}/tla2tools.jar"
TLC_SHA256 = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
MISE_JAVA_VERSION = "java@temurin-21.0.8+9"

VERIFICATION_DIR = Path(__file__).resolve().parent
TLA_ROOT = VERIFICATION_DIR / "tla"


def _resolve_java_cmd() -> list[str]:
    if shutil.which("java") is not None:
        probe = subprocess.run(["java", "-version"], capture_output=True, check=False)
        if probe.returncode == 0:
            return ["java"]
    if shutil.which("mise") is not None:
        return ["mise", "exec", MISE_JAVA_VERSION, "--", "java"]
    msg = "Neither `everystate`, working `java`, nor `mise` is available to run TLC."
    raise RuntimeError(msg)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_tlc_jar() -> Path:
    cache_base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    candidates = [
        cache_base / "slop-guard-tla" / f"tla2tools-{TLC_VERSION}.jar",
        cache_base / "ara-tla" / f"tla2tools-{TLC_VERSION}.jar",
    ]
    for existing in candidates:
        if existing.is_file() and _sha256_file(existing) == TLC_SHA256:
            return existing

    target = candidates[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = target.with_suffix(".tmp")
    try:
        urllib.request.urlretrieve(TLC_URL, tmp_file)
        if _sha256_file(tmp_file) != TLC_SHA256:
            msg = f"SHA-256 mismatch downloading {TLC_URL}"
            raise RuntimeError(msg)
        tmp_file.replace(target)
    finally:
        if tmp_file.exists():
            tmp_file.unlink()
    return target


def _run_spec_everystate(cfg_path: Path) -> None:
    tla_path = cfg_path.with_suffix(".tla")
    cmd = ["everystate", "-config", str(cfg_path), str(tla_path)]
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def _run_spec_tlc(cfg_path: Path, jar_path: Path, java_cmd: list[str], graph: Path | None) -> None:
    spec_dir = cfg_path.parent
    module = cfg_path.stem
    with tempfile.TemporaryDirectory(prefix="py-tla-") as tmp:
        work = Path(tmp) / spec_dir.name
        shutil.copytree(spec_dir, work)
        cmd = [
            *java_cmd,
            "-Xmx512m",
            "-XX:+UseParallelGC",
            f"-Djava.io.tmpdir={work}",
            "-jar",
            str(jar_path),
            "-workers",
            "1",
            "-fp",
            "0",
            "-seed",
            "0",
            *(["-dump", "dot,actionlabels", str(graph.resolve())] if graph else []),
            "-metadir",
            str(work / "states"),
            "-config",
            f"{module}.cfg",
            f"{module}.tla",
        ]
        print(f"+ checking TLA+ spec {spec_dir.name}/{module} via TLC {TLC_VERSION}")
        subprocess.run(cmd, cwd=work, check=True)


def run_all_tla_specs(
    spec_name: str | None = None, *, engine: str = "auto", graph: Path | None = None
) -> None:
    """Check all (or one named) TLA+ specs under verification/tla/."""
    configs = (
        sorted((TLA_ROOT / spec_name).glob("*.cfg"))
        if spec_name is not None
        else sorted(TLA_ROOT.glob("*/*.cfg"))
    )
    if len(configs) == 0:
        msg = f"No TLA+ .cfg files found for {spec_name or 'all specs'}"
        raise FileNotFoundError(msg)

    has_everystate = shutil.which("everystate") is not None
    use_everystate = engine == "everystate" or (engine == "auto" and has_everystate)
    if graph is not None and len(configs) != 1:
        msg = "TLC export requires one named model"
        raise ValueError(msg)
    if use_everystate and graph is None:
        for cfg in configs:
            _run_spec_everystate(cfg)
        return

    java_cmd = _resolve_java_cmd()
    jar = _resolve_tlc_jar()
    for cfg in configs:
        _run_spec_tlc(cfg, jar, java_cmd, graph)


def main() -> int:
    """CLI entrypoint for checking TLA+ models."""
    spec_name = sys.argv[1] if len(sys.argv) > 1 else None
    run_all_tla_specs(spec_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
