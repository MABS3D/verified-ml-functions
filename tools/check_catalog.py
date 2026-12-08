"""Check paper ownership, Lean imports, file lists and local links in the guides."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def contents(path):
    return (ROOT / path).read_text(encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lean_imports(path):
    names = re.findall(r"^import (Papers(?:\.\w+)*)$", contents(path), re.MULTILINE)
    return {name.replace(".", "/") + ".lean" for name in names}


def check_links(path):
    text = contents(path)
    for target in re.findall(r"\]\(([^\s)]+)\)", text):
        if target.startswith(("https://", "#")):
            continue
        location, _, anchor = target.partition("#")
        dest = (ROOT / path).parent.joinpath(location).resolve()
        require(dest.is_relative_to(ROOT) and dest.exists(), f"{path} links to missing {target}")
        if re.fullmatch(r"L\d+", anchor):
            require(1 <= int(anchor[1:]) <= len(dest.read_text(encoding="utf-8").splitlines()),
                    f"Invalid line anchor in {path} for {target}")


def main():
    cards = json.loads(contents("catalog.json"))
    require(len({c["folder"] for c in cards}) == len(cards), "Repeated paper folder")
    require([c["id"] for c in cards] == list(range(1, len(cards) + 1)), "Paper numbers are out of order")
    root_text = contents("README.md")
    require(lean_imports("Papers.lean") == {c["folder"] + "/Proofs.lean" for c in cards}, "Root imports differ from catalog")
    for c in cards:
        folder = c["folder"]
        arxiv = re.fullmatch(r"https://arxiv\.org/abs/\d{4}\.\d{4,5}v\d+", c["url"])
        pdf = re.fullmatch(r"https://[a-zA-Z0-9.-]+/(?:[^?#]*/)?([a-f0-9]{64})\.pdf", c["url"])
        pinned_pdf = pdf and c["source_sha256"].get(pdf[1] + ".pdf") == pdf[1]
        cvf = re.fullmatch(r"https://openaccess\.thecvf\.com/content/CVPR\d{4}/papers/(\w+\.pdf)", c["url"])
        pinned_cvf = cvf and re.fullmatch(r"[a-f0-9]{64}", c["source_sha256"].get(cvf[1], ""))
        openreview = re.fullmatch(r"https://openreview\.net/pdf\?id=[A-Za-z0-9_-]+", c["url"])
        pinned_openreview = openreview and any(
            name.endswith(".pdf") and re.fullmatch(r"[a-f0-9]{64}", digest)
            for name, digest in c["source_sha256"].items()
        )
        publisher_doi = re.fullmatch(r"https://doi\.org/10\.1038/(s\d{5}-\d{3}-\d{5}-\d)", c["url"])
        pinned_publisher = publisher_doi and re.fullmatch(
            r"[a-f0-9]{64}", c["source_sha256"].get(publisher_doi[1] + ".pdf", "")
        )
        require(arxiv or pinned_pdf or pinned_cvf or pinned_openreview or pinned_publisher,
                f"Source needs a version or pinned PDF digest for {folder}")
        require(f"({folder}/README.md)" in root_text, f"Missing paper guide for {folder}")
        require(c["url"] in contents(folder + "/README.md"), f"Paper link missing from {folder}")
        check_links(folder + "/README.md")
        require(lean_imports(folder + "/Proofs.lean") == set(c["lean"]), f"Wrong proof imports for {folder}")
        for kind, pattern in [("pytorch", "*.py"), ("tests", "test_*.py")]:
            actual = {p.relative_to(ROOT).as_posix() for p in (ROOT / folder / kind).glob(pattern)
                      if p.name != "__init__.py"}
            require(actual and actual == set(c[kind]), f"File list differs for {folder}/{kind}")
        require(c["lean"] and all((ROOT / p).is_file() for p in c["lean"]), f"Missing Lean source in {folder}")
    check_links("README.md")
    visit, seen = ["Papers.lean"], set()
    while visit:
        path = visit.pop()
        if path not in seen:
            seen.add(path)
            visit.extend(lean_imports(path))
    expected = {p.relative_to(ROOT).as_posix() for p in (ROOT / "Papers").rglob("*.lean")} | {"Papers.lean"}
    require(expected == seen, f"Unreachable Lean files {sorted(expected - seen)}")
    print(f"Checked {len(cards)} papers, their guides and all {len(seen)} local Lean files.")


if __name__ == "__main__":
    main()
