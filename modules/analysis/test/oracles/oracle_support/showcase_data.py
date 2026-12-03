# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Resolve local showcase fixtures for Python oracles."""

import hashlib
import json
from pathlib import Path
import runpy

REPOSITORY = Path(__file__).resolve().parents[5]
SOURCE = REPOSITORY / 'examples/deck/spatial-analysis-showcase/public/data'
FIXTURES = REPOSITORY / 'test/data/showcase'
MAINTENANCE = REPOSITORY / 'scripts/data-cache'
LOCK = json.loads((MAINTENANCE / 'data-lock.json').read_text())


def resolve_showcase_data_path(dataset_id, file):
    """Use the checked-in fixture and the authoritative example manifest."""
    if dataset_id not in LOCK['showcase']:
        return SOURCE / dataset_id / file
    if dataset_id not in LOCK['testFixtures']:
        raise ValueError(f'Showcase dataset {dataset_id} is live-only and has no offline test fixture')
    if file == 'manifest.json':
        return SOURCE / dataset_id / file
    if file not in LOCK['showcase'][dataset_id]:
        raise ValueError(f'Unknown showcase test fixture {dataset_id}/{file}')
    return FIXTURES / dataset_id / file


def resolve_showcase_source_path(path):
    """Resolve an absolute source path while preserving its logical path for provenance."""
    path = Path(path)
    if not path.is_relative_to(SOURCE):
        return path
    relative = path.relative_to(SOURCE)
    if len(relative.parts) != 2:
        return path
    return resolve_showcase_data_path(*relative.parts)


def _image_fingerprint(path):
    if not path.is_relative_to(SOURCE):
        return None
    relative = path.relative_to(SOURCE)
    if len(relative.parts) != 2:
        return None
    dataset, file = relative.parts
    locked = LOCK['showcase'].get(dataset, {}).get(file)
    return locked if locked and 'pixels' in locked else None


def showcase_source_sha256(path):
    """Hash fixture bytes or the decoded pixels of a locked image."""
    path = Path(path)
    resolved = resolve_showcase_source_path(path)
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    locked = _image_fingerprint(path)
    if not locked:
        return digest
    if digest == locked['sha256']:
        return locked['pixels']['sha256']
    fingerprint_image = runpy.run_path(str(MAINTENANCE / 'image-fingerprint.py'))['fingerprint_image']
    return fingerprint_image(resolved)['sha256']


def matches_showcase_source_hash(path, digest):
    """Check an input digest from a fixture, including older encoded-image digests."""
    path = Path(path)
    locked = _image_fingerprint(path)
    if locked and digest == locked['sha256']:
        digest = locked['pixels']['sha256']
    return showcase_source_sha256(path) == digest
