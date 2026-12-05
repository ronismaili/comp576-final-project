"""Resolve approved path relocations while preserving historical source hashes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELPER = 'HGCN/scripts/_paths.py'
REGISTRY = 'HGCN/results/source_archives/script_paths.json'


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _registry():
    path = ROOT / REGISTRY
    if not path.is_file():
        return None
    registry = json.loads(path.read_text())
    if registry.get('schema') != 1 or _sha(ROOT / HELPER) != registry['support_sha256'][HELPER]:
        raise ValueError('Path relocation support changed. Preserve the approved source or create a new migration.')
    return registry


def _entry_path(entry, field):
    path = (ROOT / entry[field]).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('A relocation record points outside the project')
    return path


def _verify_entry(entry):
    current = _entry_path(entry, 'new_path')
    archive = _entry_path(entry, 'archive_path')
    if (not current.is_file() or _sha(current) != entry['new_sha256']
            or not archive.is_file() or _sha(archive) != entry['old_sha256']):
        raise ValueError('A relocated source or its frozen original changed')
    return archive


def recorded_path(name, expected):
    """Check live files first. Use an exact frozen original for an approved path edit."""
    candidate = ROOT / name
    if candidate.is_file() and _sha(candidate) == expected:
        return candidate
    registry = _registry()
    entry = registry['entries'].get(str(name)) if registry else None
    if entry is not None and entry['old_sha256'] == expected:
        return _verify_entry(entry)
    for version in registry.get('history', []) if registry else []:
        if version['old_path'] == str(name) and version['old_sha256'] == expected:
            return _verify_entry(version)
    raise ValueError(f'Recorded input or source is missing or changed: {name}')


def provenance_paths():
    paths = [ROOT / HELPER]
    if (ROOT / REGISTRY).is_file():
        paths.append(ROOT / REGISTRY)
    return paths


def path_only_manifest_match(saved, current):
    """Accept only registered path edits, with all study settings and data unchanged."""
    if saved == current:
        return True
    if set(saved) != set(current) or 'source_sha256' not in saved:
        return False
    registry = _registry()
    if registry is None:
        return False
    aliases = {entry['new_path']: old for old, entry in registry['entries'].items()}
    def normalize(value):
        if isinstance(value, str):
            return aliases.get(value, value)
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        return value
    if any(normalize(saved[key]) != normalize(current[key]) for key in saved if key != 'source_sha256'):
        return False
    # Manifests created after the relocation retain the normal exact source check.
    if HELPER in saved['source_sha256'] or REGISTRY in saved['source_sha256']:
        return False
    by_new = {entry['new_path']: (old, entry) for old, entry in registry['entries'].items()}
    by_archive = {entry['archive_path']: (old, entry) for old, entry in registry['entries'].items()}
    normalized = {}
    for name, value in current['source_sha256'].items():
        if name in (HELPER, REGISTRY):
            if not (ROOT / name).is_file() or _sha(ROOT / name) != value:
                return False
            continue
        pair = by_new.get(name) or by_archive.get(name)
        if pair:
            old, entry = pair
            expected = entry['new_sha256'] if name == entry['new_path'] else entry['old_sha256']
            if value != expected:
                return False
            _verify_entry(entry)
            name, value = old, entry['old_sha256']
        if name in normalized and normalized[name] != value:
            return False
        normalized[name] = value
    return normalized == saved['source_sha256']
