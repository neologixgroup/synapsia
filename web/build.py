"""Build the demo page: the template plus SynapsIA's own source, in one file.

    python web/build.py            # writes site/index.html

The page loads Pyodide (Python compiled to WebAssembly) from a CDN and runs
the real package in the browser. No server is involved.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARK = "/*__SYNAPSIA_SOURCES__*/{}"


def sources() -> dict[str, str]:
    pkg = ROOT / "src"
    return {p.relative_to(pkg).as_posix(): p.read_text(encoding="utf-8") for p in sorted((pkg / "synapsia").rglob("*.py"))}


def build(out: Path = ROOT / "site" / "index.html") -> Path:
    template = (ROOT / "web" / "template.html").read_text(encoding="utf-8")
    if MARK not in template:
        raise SystemExit("template is missing the sources marker")
    payload = json.dumps(sources(), ensure_ascii=False).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace(MARK, payload), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
