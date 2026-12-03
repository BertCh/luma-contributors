#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Verify the locked Helene crop and the full-resolution website forecast."""

from hashlib import sha256
from pathlib import Path

ASSET_DIRECTORY = Path(__file__).resolve().parents[1] / 'public/data'
WIND_ASSETS = {
    'helene-wind.bin': (64 * 40 * 2, 'e1f30907d849fd8942ac48de3dfd1052efe3cfb9f8192cc849a2864f6d82660b'),
    'helene-wind-display.bin': (181 * 153 * 2, '47a7eaac7d47b71b5fa39afb2b47060b2dc9bc9c83670297efde5d4b1f8b8062'),
}

if __name__ == '__main__':
    for name, (expected_size, expected_sha256) in WIND_ASSETS.items():
        data = (ASSET_DIRECTORY / name).read_bytes()
        actual_sha256 = sha256(data).hexdigest()
        if len(data) != expected_size or actual_sha256 != expected_sha256:
            raise SystemExit(
                f'{name}: expected {expected_size} bytes, SHA-256 {expected_sha256}; '
                f'got {len(data)} bytes, SHA-256 {actual_sha256}'
            )
        print(f'{name}: verified {len(data)} bytes and SHA-256 {actual_sha256}')
