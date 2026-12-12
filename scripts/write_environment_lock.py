"""Record the installed runtime dependency closure for this Windows setup."""
from __future__ import annotations

import importlib.metadata as metadata
import platform
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parents[1]
DIRECT = ("numpy", "scipy", "torch", "scikit-learn", "streamlit",
          "matplotlib", "jsonschema", "packaging")


def collect() -> dict[str, str]:
    found: dict[str, str] = {}
    pending = list(DIRECT)
    while pending:
        name = pending.pop()
        canonical = canonicalize_name(name)
        if canonical in found:
            continue
        distribution = metadata.distribution(name)
        found[canonical] = distribution.version
        for raw in distribution.requires or []:
            requirement = Requirement(raw)
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            dependency = canonicalize_name(requirement.name)
            if dependency not in found:
                pending.append(requirement.name)
    return found


def main() -> None:
    if platform.system() != "Windows":
        raise SystemExit("This lock records the Windows development environment")
    packages = collect()
    path = ROOT / "requirements-lock-win-py312.txt"
    lines = ["# QuantaSound Windows research environment, generated from installed packages.",
             f"# Python {platform.python_version()} on {platform.platform()}",
             "# Direct requirements and their active runtime dependency closure; no model weights.",
             "# Rebuild in a Python 3.12 virtual environment with:",
             "# python -m pip install -r requirements-lock-win-py312.txt", ""]
    lines.extend(f"{name}=={version}" for name, version in sorted(packages.items()))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(packages)} pinned packages to {path}")


if __name__ == "__main__":
    main()
