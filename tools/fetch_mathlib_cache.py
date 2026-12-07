"""Download only the Mathlib imports used by the paper files and their dependencies."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mathlib_imports():
    imports = set()
    for path in (ROOT / "Papers").rglob("*.lean"):
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^(?:public )?import\s+(Mathlib(?:\.\w+)*)\s*$", line)
            if match:
                imports.add(match[1])
    if not imports:
        raise ValueError("No Mathlib imports found")
    return sorted(imports)


if __name__ == "__main__":
    subprocess.run(["lake", "exe", "cache", "get", *mathlib_imports()], cwd=ROOT, check=True)
