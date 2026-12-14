// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  buildInstrumentModalSystem,
  collectInstrumentTransferables
} from '../../../src/modal-analysis/instrument-geometry/build-instrument-modal-system';
import {computeInstrumentCacheKey} from '../../../src/modal-analysis/instrument-geometry/instrument-cache-key';
import {MATERIALS} from '../../../src/modal-analysis/materials';

test('hashes resolved geometry and material with canonical keys', () => {
  const parameters = {kind: 'tubular-bell'} as const;
  const key = computeInstrumentCacheKey(parameters);
  const {name, density, youngsModulus, poissonRatio, lossFactor} = MATERIALS.brass;
  expect(
    computeInstrumentCacheKey({
      kind: 'tubular-bell',
      length: 1,
      material: {lossFactor, poissonRatio, youngsModulus, density, name}
    })
  ).toBe(key);
  expect(computeInstrumentCacheKey({...parameters, length: 1.01})).not.toBe(key);
  expect(
    computeInstrumentCacheKey({...parameters, material: {...MATERIALS.brass, density: density + 1}})
  ).not.toBe(key);
  expect(computeInstrumentCacheKey({...parameters, heightDivisions: 7})).not.toBe(key);
  expect(
    computeInstrumentCacheKey(parameters, {structuralModeCount: 8, maximumFrequency: Infinity})
  ).toBe(key);
  expect(computeInstrumentCacheKey(parameters, {maximumFrequency: 200})).not.toBe(key);
});

test('includes solve settings in the cache key and applies the coupled frequency cutoff', () => {
  const parameters = {kind: 'tubular-bell', angularDivisions: 12, heightDivisions: 8} as const;
  const options = {structuralModeCount: 4, maximumFrequency: 200};
  const result = buildInstrumentModalSystem(parameters, options);
  expect(result.cacheKey).toBe(computeInstrumentCacheKey(parameters, options));
  expect(result.parts[0].modal.frequencies).toHaveLength(options.structuralModeCount);
  expect(result.system.frequencies).toHaveLength(2);
  expect(result.system.frequencies.every(frequency => frequency <= options.maximumFrequency)).toBe(
    true
  );
});

test('builds transferable snapshots and reports bounded work for every instrument', () => {
  const rows = [];
  for (const kind of [
    'marimba-bar',
    'timpani',
    'violin-body',
    'harp-soundbox',
    'church-bell',
    'tubular-bell'
  ] as const) {
    const result = buildInstrumentModalSystem({kind});
    const buffers = collectInstrumentTransferables(result);
    expect(buffers.length).toBeGreaterThan(0);
    expect(new Set(buffers).size).toBe(buffers.length);
    const originalFrequency = result.system.frequencies[0];
    const snapshot = structuredClone(result, {transfer: buffers});
    expect(result.system.frequencies.byteLength).toBe(0);
    expect(snapshot.system.frequencies[0]).toBe(originalFrequency);
    expect(snapshot.cacheKey).toBe(computeInstrumentCacheKey({kind}));
    // This is a Worker snapshot regression. The violin's single structural
    // part includes both plates, joined ribs, linings and end blocks.
    const maximumStructuralDegrees = kind === 'violin-body' ? 30000 : 15000;
    const maximumSeconds = kind === 'violin-body' ? 30 : 10;
    expect(
      result.degreeCounts.structural.every(count => count > 0 && count < maximumStructuralDegrees)
    ).toBe(true);
    expect(result.degreeCounts.fluid.every(count => count > 0 && count < 8000)).toBe(true);
    expect(result.timings.totalSeconds).toBeLessThan(maximumSeconds);
    expect(result.timings.structuralSeconds).toHaveLength(result.parts.length);
    expect(result.timings.fluidSeconds).toHaveLength(result.fluids.length);
    rows.push({
      instrument: kind,
      structural: result.degreeCounts.structural.join(', '),
      fluid: result.degreeCounts.fluid.join(', '),
      coupled: snapshot.system.modeCount,
      seconds: result.timings.totalSeconds
    });
  }
  console.table(rows);
}, 50000);
