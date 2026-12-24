"""Resolve logical dataset inputs without loading examples or modifying files."""

import json
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs" / "datasets"


def read_mapping(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def expand(spec):
    """Expand a single path or an inclusive daily range."""
    if isinstance(spec, str):
        return [spec]
    if not isinstance(spec, dict) or set(spec) != {"pattern", "start", "end"}:
        raise ValueError(f"invalid file entry: {spec}")
    pattern = spec["pattern"]
    start, end = date.fromisoformat(spec["start"]), date.fromisoformat(spec["end"])
    if end < start or "{date}" not in pattern:
        raise ValueError(f"invalid daily range: {spec}")
    return [
        pattern.replace("{date}", (start + timedelta(days=i)).isoformat())
        for i in range((end - start).days + 1)
    ]


def catalog(folder=CONFIGS):
    datasets = {}
    for path in sorted(folder.glob("*.json")):
        cfg = read_mapping(path)
        if not isinstance(cfg.get("name"), str) or not cfg["name"].strip():
            raise ValueError(f"{path.name} needs a display name")
        files = cfg.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError(f"{path.name} needs a non-empty files object")
        datasets[path.stem] = cfg
    if not datasets:
        raise ValueError(f"no dataset manifests in {folder}")
    return datasets


def resolve_files(config, root):
    """Return a role -> tuple of paths mapping, ordered by date for daily files."""
    base = Path(root).expanduser().resolve()
    result = {}
    for role, spec in config["files"].items():
        paths = []
        for raw in expand(spec):
            rel = Path(raw)
            if not raw.strip() or rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"expected a relative file path for {role}: {raw!r}")
            path = (base / rel).resolve()
            if path == base or base not in path.parents:
                raise ValueError(f"file outside dataset root: {raw!r}")
            paths.append(path)
        result[role] = tuple(paths)
    return result


def check(config, root):
    """Return checked file count and all missing or empty inputs."""
    missing = []
    count = 0
    for paths in resolve_files(config, root).values():
        for path in paths:
            count += 1
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(path)
    return count, missing
