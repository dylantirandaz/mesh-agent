#!/usr/bin/env python3
"""Build a deterministic single-file executable Python zipapp for mesh-agent."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "src" / "mesh_agent"
ENTRYPOINT = "from mesh_agent.__main__ import main\nraise SystemExit(main())\n"


def build(dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        main_info = zipfile.ZipInfo("__main__.py", date_time=(2026, 1, 1, 0, 0, 0))
        main_info.create_system = 3
        zf.writestr(main_info, ENTRYPOINT.encode("utf-8"))
        for path in sorted(PKG_DIR.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = Path("mesh_agent") / path.relative_to(PKG_DIR)
            info = zipfile.ZipInfo(rel.as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            data = path.read_bytes().replace(b"\r\n", b"\n")
            zf.writestr(info, data)

    payload = b"#!/usr/bin/env python3\n" + buf.getvalue()
    dest.write_bytes(payload)
    try:
        os.chmod(dest, 0o755)
    except OSError:
        pass
    return hashlib.sha256(payload).hexdigest()


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist" / "mesh-agent"
    digest = build(out)
    print(f"{digest}  {out}")
