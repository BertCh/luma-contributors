// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {existsSync, readFileSync, readdirSync, statSync} from 'node:fs';
import {join} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {expect, test} from 'vitest';
import {Texture} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describeGPUCommandGraph} from '@luma-contributors/analysis/computation-record';
import {createNullWebGPUDevice} from '../../../analysis/src/testing/index';
import {
  compactLensRecordEnvelope,
  expandLensRecordEnvelope
} from '../../src/computation-lenses/record-encoding';
import {fromRecordedLensFile, toRecordedLensFile} from '../../src/computation-lenses/registry';

// Size budget of the recorded lens records (`docs/lens-records/<scenario>.json`, compact JSON with
// the lossless encoding of computation-lenses/record-encoding.ts). A record is shrunk honestly:
// key frames instead of every iteration, only the captures a view reads, docs-sized inputs. Never
// by dropping evidence a figure shows.
const RECORDS_DIRECTORY = new URL('../../../../docs/lens-records/', import.meta.url).pathname;
const RECORD_BUDGET_BYTES = 512 * 1024;
/** Backstop for all records together; the per-record budget is the real control (~300 elements). */
const TOTAL_BUDGET_BYTES = 64_000_000;
/** A listed record may vary this much between capture runs (adapter label, timestamps). */
const ALLOWLIST_TOLERANCE = 1.02;

/**
 * Records allowed over {@link RECORD_BUDGET_BYTES}: id → size when listed and why it cannot shrink
 * honestly. An entry fails once its record is within budget (remove it) or grows past its size.
 */
const OVER_BUDGET: Readonly<Record<string, {bytes: number; reason: string}>> = {
  'gpu-spatial-analysis.buffer-surface': {
    bytes: 550_873,
    reason:
      'Shared kernel changes of the 2026-12-03 BL sprint grew the encoded shader text by 28 KB; the recorded graph grew 7 KB.'
  },
  'gpu-spatial-analysis.polygon-overlay': {
    bytes: 526_953,
    reason:
      'Shared kernel changes of the 2026-12-03 BL sprint grew the encoded shader text by 28 KB; the recorded graph grew 7 KB.'
  },
  'gpu-spatial-analysis.max-p-regions': {
    bytes: 685_580,
    reason:
      'The graph and its metrics retain the expanded seeded search, incomplete-adjacency output suppression and partition summary reductions.'
  },
  'gpu-spatial-analysis.spatial-lag-impacts': {
    bytes: 599_149,
    reason:
      'The impacts receipt includes its upstream lag fit with scaled OLS diagnostics and the constant-lag certificate and output stages.'
  },
  'gpu-spatial-analysis.spatial-lag-maximum-likelihood': {
    bytes: 602_527,
    reason:
      'The fit receipt retains scaled OLS diagnostics and the constant-lag certificate, residual and coefficient output stages.'
  }
};

function expectTerrainRecordRoundTrip(stored: Record<string, unknown>): unknown {
  const decoded = fromRecordedLensFile(stored);
  const {record, ...metadata} = decoded;
  const rewrittenText = `${JSON.stringify(toRecordedLensFile(record, metadata))}\n`;
  expect(Buffer.byteLength(rewrittenText)).toBeLessThan(RECORD_BUDGET_BYTES);
  const rewritten = JSON.parse(rewrittenText);
  const restored = fromRecordedLensFile(rewritten);
  expect(restored).toEqual(decoded);
  expect(restored.record.metrics?.map(metrics => Object.keys(metrics.nodes))).toEqual(
    record.metrics?.map(metrics => Object.keys(metrics.nodes))
  );
  // Compare the expanded base64 payloads as well as the numeric capture views.
  expect(expandLensRecordEnvelope(rewritten)).toEqual(expandLensRecordEnvelope(stored));
  return rewritten.record.metrics[0].nodes;
}

test('the current terrain stream order archive and its public rewrite fit the budget', () => {
  const archive = readFileSync(join(RECORDS_DIRECTORY, 'gpu-terrain.terrain-stream-order.json'));
  expect(archive.byteLength).toBeLessThan(RECORD_BUDGET_BYTES);
  expectTerrainRecordRoundTrip(JSON.parse(archive.toString('utf8')));
});

test('the original terrain stream order archive migrates losslessly through the public codec', () => {
  // Exact archive bytes from 98487ab5c8fd, independent of documentation recaptures.
  const path = new URL('./fixtures/terrain-stream-order.pre-metric-rows.json.gz', import.meta.url);
  const stored = JSON.parse(gunzipSync(readFileSync(path)).toString('utf8'));
  expect(Array.isArray(stored.record.metrics[0].nodes)).toBe(false);
  const expanded = JSON.stringify(expandLensRecordEnvelope(stored));
  expect(createHash('sha256').update(expanded).digest('hex')).toBe(
    '111b2f1167ee08087c9a17cc988f5085eb99607f6dd14fc6335ff7c9fc4c04ae'
  );
  expect(expectTerrainRecordRoundTrip(stored)).toEqual([
    'rows:1',
    expect.any(Array),
    expect.any(Array)
  ]);
});

function listRecordSizes(): Map<string, number> {
  const sizes = new Map<string, number>();
  if (!existsSync(RECORDS_DIRECTORY)) return sizes;
  for (const file of readdirSync(RECORDS_DIRECTORY, {withFileTypes: true})) {
    if (!file.isFile() || !file.name.endsWith('.json')) continue;
    sizes.set(file.name.slice(0, -5), statSync(join(RECORDS_DIRECTORY, file.name)).size);
  }
  return sizes;
}

const sizes = listRecordSizes();

test('repeated writes to one mip keep the compact texture dependency record in budget', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const texture = graph.createTransientTexture({
    id: 'repeated-mip',
    format: 'rgba8unorm',
    width: 1,
    height: 1,
    usage: Texture.COPY_DST | Texture.SAMPLE
  });
  const mip = graph.createTextureView(texture, {mipLevelCount: 1});
  for (let index = 0; index < 256; index++) {
    graph.addCopyPass({
      id: `write-${index}`,
      resources: [{texture: index === 0 ? texture : mip, usage: 'copy-destination'}],
      compile: () => ({encode: () => {}})
    });
  }
  graph.addRenderPass({
    id: 'sample',
    resources: [{texture, usage: 'sampled'}],
    compile: () => ({encode: () => {}})
  });
  const compiled = graph.compile();
  try {
    const {graph: recordedGraph} = describeGPUCommandGraph(compiled);
    const compact = compactLensRecordEnvelope({record: {graphs: [recordedGraph]}});
    expect(Buffer.byteLength(JSON.stringify(compact))).toBeLessThan(RECORD_BUDGET_BYTES);
    expect(recordedGraph.edges).toEqual([
      ...Array.from({length: 255}, (_, index) => ({
        from: `write-${index}`,
        to: `write-${index + 1}`,
        kind: 'waw',
        resource: texture.id
      })),
      {from: 'write-255', to: 'sample', kind: 'raw', resource: texture.id}
    ]);
  } finally {
    compiled.destroy();
    device.destroy();
  }
});

test(`each lens record is at most ${RECORD_BUDGET_BYTES} bytes unless allowlisted`, () => {
  const failures: string[] = [];
  for (const [id, bytes] of sizes) {
    const allowed = OVER_BUDGET[id];
    if (!allowed) {
      if (bytes > RECORD_BUDGET_BYTES)
        failures.push(`${id}: ${bytes} bytes exceeds the ${RECORD_BUDGET_BYTES}-byte budget`);
      continue;
    }
    if (bytes <= RECORD_BUDGET_BYTES)
      failures.push(`${id}: ${bytes} bytes is within budget; remove it from OVER_BUDGET`);
    else if (bytes > allowed.bytes * ALLOWLIST_TOLERANCE)
      failures.push(`${id}: ${bytes} bytes grew past its allowlisted ${allowed.bytes} bytes`);
  }
  expect(failures).toEqual([]);
});

test('every allowlisted record exists and gives a reason', () => {
  for (const [id, {bytes, reason}] of Object.entries(OVER_BUDGET)) {
    expect(sizes.has(id), `${id} has no recorded file; remove it from OVER_BUDGET`).toBe(true);
    expect(bytes).toBeGreaterThan(RECORD_BUDGET_BYTES);
    expect(reason.trim().length).toBeGreaterThan(0);
  }
});

test(`all lens records together stay within ${TOTAL_BUDGET_BYTES} bytes`, () => {
  const total = [...sizes.values()].reduce((sum, bytes) => sum + bytes, 0);
  expect(total).toBeLessThanOrEqual(TOTAL_BUDGET_BYTES);
});
