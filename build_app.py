"""Build a native application bundle for the current operating system."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import PyInstaller.__main__
import deno


def main() -> None:
    project_root = Path(__file__).resolve().parent
    separator = ";" if sys.platform == "win32" else ":"
    name = "YouTube Timeline & Channel Tools"
    deno_binary = Path(deno.find_deno_bin()).resolve()
    if not deno_binary.is_file():
        raise SystemExit(f"Deno runtime not found at {deno_binary}")

    arguments = [
        str(project_root / "app.py"),
        "--name",
        name,
        "--windowed",
        "--onedir",
        "--noconfirm",
        "--clean",
        "--collect-all",
        "yt_dlp",
        "--collect-all",
        "yt_dlp_ejs",
        "--collect-all",
        "deno",
        "--add-binary",
        f"{deno_binary}{separator}deno_runtime",
        "--distpath",
        str(project_root / "dist"),
        "--workpath",
        str(project_root / "build"),
        "--specpath",
        str(project_root),
        "--paths",
        str(project_root),
    ]

    PyInstaller.__main__.run(arguments)

    if sys.platform == "darwin":
        built = project_root / "dist" / f"{name}.app"
    elif sys.platform == "win32":
        built = project_root / "dist" / name / f"{name}.exe"
    else:
        built = project_root / "dist" / name / name

    print(f"Built application: {built}")
    if not built.exists():
        fallback = shutil.which(name)
        if fallback:
            print(f"Executable found at: {fallback}")


if __name__ == "__main__":
    main()
