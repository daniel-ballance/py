"""Manage plugin distributions in the environment running Py, independently of activation."""

import argparse
import asyncio
import shutil
import sys
from collections.abc import Sequence
from importlib.metadata import Distribution, PackageNotFoundError, distribution, entry_points
from pathlib import Path

from py_agent.config import stripped_env
from py_agent.plugins import PLUGIN_ENTRY_POINT_GROUP

PACKAGE_COMMANDS = {
    "list": "List installed plugin distributions, versions and entry points without loading them.",
    "install": "Install a trusted Python plugin package into Py's virtual environment with uv.",
    "update": "Update an installed plugin distribution with uv.",
    "remove": "Uninstall a plugin distribution from Py's virtual environment with uv.",
}


def _list_packages() -> int:
    rows = sorted(
        (ep.dist.name, ep.dist.version, ep.name)
        for ep in entry_points(group=PLUGIN_ENTRY_POINT_GROUP)
        if ep.dist is not None
    )
    for row in rows:
        print(*row, sep="\t")
    if not rows:
        print("No plugin packages installed.")
    return 0


def _installed_plugin(name: str) -> Distribution:
    try:
        package = distribution(name)
    except PackageNotFoundError:
        package = None
    if package is None or not package.entry_points.select(group=PLUGIN_ENTRY_POINT_GROUP):
        msg = f"No installed plugin distribution {name!r}. See py list for distribution names."
        raise ValueError(msg)
    return package


async def _uv(action: str, *args: str) -> int:
    if sys.prefix == sys.base_prefix:
        msg = "Package changes require Py to run in a virtual environment."
        raise RuntimeError(msg)
    uv = shutil.which("uv")
    if uv is None:
        msg = "Install uv to manage plugin packages."
        raise RuntimeError(msg)
    process = await asyncio.create_subprocess_exec(
        uv,
        "--no-config",
        "pip",
        action,
        "--python",
        sys.executable,
        *args,
        env=stripped_env(("UV_TARGET", "UV_PREFIX", "UV_SYSTEM")),
    )
    return await process.wait()


def run_package_command(command: str, argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog=f"py {command}", description=PACKAGE_COMMANDS[command])
    if command == "install":
        parser.add_argument("source", help="Package requirement, wheel or local directory.")
    elif command in {"update", "remove"}:
        parser.add_argument("distribution", help="Distribution name shown by py list.")
    if command == "update":
        parser.add_argument("--from", dest="source", type=Path, help="Local wheel or directory.")
    args = parser.parse_args(argv)
    if command == "list":
        return _list_packages()
    if command == "install":
        return asyncio.run(_uv("install", "--", args.source))
    package = _installed_plugin(args.distribution)
    name = package.name
    if command == "remove":
        return asyncio.run(_uv("uninstall", "--", name))
    if args.source is not None:
        source = args.source.resolve(strict=True).as_uri()
        return asyncio.run(_uv("install", "--reinstall-package", name, "--", f"{name} @ {source}"))
    if package.origin is not None:
        msg = (
            f"{name} came from a direct source. "
            f"Use py update {name} --from PATH or py install SOURCE."
        )
        raise ValueError(msg)
    return asyncio.run(_uv("install", "--upgrade-package", name, "--", name))
