"""Package a clean portable Windows distribution zip for ChemChat (pure stdlib).

Outputs into dist/:
  - ChemChat-v<version>-win-portable.zip
  - ChemChat-v<version>-win-portable.zip.sha256

Strictly excludes .git/, docs/, tests/, .venv/, dist/, backups/, and __pycache__/.
"""
from __future__ import annotations

import hashlib
import pathlib
import re
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

TOP_FILES = (
    "app.py",
    "run.bat",
    "diagnose.bat",
    "requirements.txt",
    "pyproject.toml",
    "README.md",
    "CHANGELOG.md",
)


EXCLUDED_DIRS = frozenset({
    ".git",
    "docs",
    "tests",
    "backups",
    ".venv",
    "dist",
    "__pycache__",
})

EXCLUDED_FILENAMES = frozenset({
    ".env",
    "config.json",
    "pubchem_cache.json",
    ".ds_store",
    "thumbs.db",
})

EXCLUDED_SUFFIXES = frozenset({
    ".pyc",
    ".pyo",
    ".bak",
    ".log",
    ".tmp",
    ".key",
    ".pem",
})


def _read_pyproject_version() -> str:
    pyproject_path = ROOT / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:
        in_project = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("["):
                in_project = stripped == "[project]"
                continue
            if in_project:
                m = re.match(r'^version\s*=\s*["\']([^"\']+)["\']', stripped)
                if m:
                    return m.group(1).strip()
        raise RuntimeError("Could not find [project].version in pyproject.toml")

    data = tomllib.loads(text)
    ver = data.get("project", {}).get("version")
    if not isinstance(ver, str) or not ver.strip():
        raise RuntimeError("Could not find [project].version in pyproject.toml")
    return ver.strip()


def read_version() -> str:
    init_text = (ROOT / "chemchat" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', init_text)
    if not m:
        raise RuntimeError("Could not find __version__ in chemchat/__init__.py")
    init_version = m.group(1).strip()
    pyproject_version = _read_pyproject_version()
    if init_version != pyproject_version:
        raise RuntimeError(
            f"Version mismatch: chemchat/__init__.py ({init_version!r}) != "
            f"pyproject.toml ({pyproject_version!r})"
        )
    return init_version


def _is_excluded_runtime_path(rel_path: pathlib.PurePath) -> bool:
    for part in rel_path.parts[:-1]:
        if part in EXCLUDED_DIRS or part.lower() in EXCLUDED_DIRS:
            return True
    name_lower = rel_path.name.lower()
    if name_lower in EXCLUDED_FILENAMES or name_lower.startswith(".env."):
        return True
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def iter_runtime_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for name in TOP_FILES:
        p = ROOT / name
        if p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Required release file missing: {p}")

    pkg_dir = ROOT / "chemchat"
    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if _is_excluded_runtime_path(rel):
            continue
        files.append(p)
    return files


def build_portable_zip() -> tuple[pathlib.Path, pathlib.Path, int, str]:
    version = read_version()
    dist_dir = ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    zip_name = f"ChemChat-v{version}-win-portable.zip"
    zip_path = dist_dir / zip_name
    sha_path = dist_dir / f"{zip_name}.sha256"
    prefix = pathlib.PurePosixPath(f"ChemChat-v{version}")

    files = iter_runtime_files()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src in files:
            rel = src.relative_to(ROOT).as_posix()
            zf.write(src, (prefix / rel).as_posix())

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    sha_path.write_text(f"{digest}  {zip_name}\n", encoding="utf-8")
    return zip_path, sha_path, len(files), digest


def main() -> None:
    zip_path, sha_path, count, digest = build_portable_zip()
    size_kb = zip_path.stat().st_size / 1024.0
    print(f"Packaged {count} files ({size_kb:.1f} KB) -> {zip_path}")
    print(f"SHA-256 ({sha_path.name}): {digest}")


if __name__ == "__main__":
    main()
