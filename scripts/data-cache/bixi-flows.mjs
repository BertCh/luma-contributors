// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {execFile} from 'node:child_process';
import {createWriteStream} from 'node:fs';
import {readFile, writeFile} from 'node:fs/promises';
import {endianness} from 'node:os';
import {join} from 'node:path';
import {pipeline} from 'node:stream/promises';
import {fileURLToPath} from 'node:url';
import {isDeepStrictEqual, promisify} from 'node:util';

export const BIXI_FLOWS_ID = 'bixi-flows';
const ARCHIVE_NAME = 'DonneesOuvertes2024_010203040506070809101112.zip';
const ARCHIVE_URL = `https://cdn.bixi.com/wp-content/uploads/2025/01/${ARCHIVE_NAME}`;
const ARCHIVE_DOWNLOAD_TIMEOUT_MS = 10 * 60_000;
const SHOWCASE = new URL('../../examples/deck/spatial-analysis-showcase/', import.meta.url);
const BUILDER = fileURLToPath(new URL(`scripts/data/${BIXI_FLOWS_ID}/build.py`, SHOWCASE));
const MANIFEST = new URL(`public/data/${BIXI_FLOWS_ID}/manifest.json`, SHOWCASE);
const run = promisify(execFile);

/** Run the existing August 2024 recipe, also callable with an offline trip archive. */
export async function buildBixiFlowColumns(archive, output) {
  if (endianness() !== 'LE') {
    throw new Error(`${BIXI_FLOWS_ID}: output columns require a little-endian builder host`);
  }
  const python = process.env['SHOWCASE_BIXI_PYTHON'] || 'python3';
  try {
    await run(python, ['-I', BUILDER, archive, output]);
  } catch (error) {
    throw new Error(
      `${BIXI_FLOWS_ID}: ${python} builder failed: ${error.stderr || error.message}`,
      {
        cause: error
      }
    );
  }
}

/** Build inside the data cache's stage and restore the exact attribution-bearing manifest. */
export async function rebuildBixiFlows({
  output,
  raw,
  archive = process.env['SHOWCASE_BIXI_ARCHIVE']
}) {
  const manifestBytes = await readFile(MANIFEST);
  const {license, attribution, ...expected} = JSON.parse(manifestBytes);
  if (!license || !attribution) {
    throw new Error(`${BIXI_FLOWS_ID}: showcase manifest must carry license and attribution`);
  }

  if (!archive) {
    archive = join(raw, ARCHIVE_NAME);
    const response = await fetch(ARCHIVE_URL, {
      signal: AbortSignal.timeout(ARCHIVE_DOWNLOAD_TIMEOUT_MS)
    });
    if (!response.ok || !response.body) {
      await response.body?.cancel();
      throw new Error(`${BIXI_FLOWS_ID}: archive download failed with HTTP ${response.status}`);
    }
    await pipeline(response.body, createWriteStream(archive, {flags: 'wx'}));
  }

  await buildBixiFlowColumns(archive, output);
  const generatedPath = join(output, 'manifest.json');
  const generated = JSON.parse(await readFile(generatedPath, 'utf8'));
  if (!isDeepStrictEqual(generated, expected)) {
    throw new Error(`${BIXI_FLOWS_ID}: rebuilt metadata differs from the showcase manifest`);
  }
  await writeFile(generatedPath, manifestBytes);
}
