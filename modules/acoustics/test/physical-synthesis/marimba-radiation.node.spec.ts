// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// biome-ignore-all lint/suspicious/noConsole: Report the measured radiation and damping.
import {expect, test} from 'vitest';
import {createMarimbaBar} from '../../src/physical-synthesis/percussion-instruments';

test('preserves the axial-line marimba fundamental and overtone levels', () => {
  const {model} = createMarimbaBar(60, 'wood-rosewood', {
    modeCount: 3,
    withResonatorTube: false,
    stripCrossSection: 'axial-line'
  });
  const relativeLevels = model.radiationWeights.map(weight => 20 * Math.log10(weight));
  console.log({relativeLevels, dampingRatios: model.dampingRatios, frequencies: model.frequencies});
  expect(model.radiationWeightUnits).toBe('relative-pascal-per-modal-velocity');
  expect(model.relativeRadiationOutputGain ?? 1).toBe(1);
  expect(relativeLevels[0]).toBe(0);
  // Factory regression only. The absolute pressure and modal ratios are independently
  // checked by the thin-bar FDTD and analytic dipole specs.
  expect(Math.abs(relativeLevels[1] - 20.22)).toBeLessThan(0.05);
  expect(Math.abs(relativeLevels[2] - 42.5)).toBeLessThan(0.05);
});

test('defaults to Lamb-strip radiation and damping and keeps the axial line as an option', () => {
  const options = {modeCount: 3, withResonatorTube: false};
  const {model} = createMarimbaBar(60, 'wood-rosewood', options);
  const {model: axialLine} = createMarimbaBar(60, 'wood-rosewood', {
    ...options,
    stripCrossSection: 'axial-line'
  });
  const {model: lambStrip} = createMarimbaBar(60, 'wood-rosewood', {
    ...options,
    stripCrossSection: 'lamb-strip'
  });
  expect(model.radiationWeights).toStrictEqual(lambStrip.radiationWeights);
  expect(model.dampingRatios).toStrictEqual(lambStrip.dampingRatios);
  expect(lambStrip.radiationWeights[2]).toBeLessThan(axialLine.radiationWeights[2]);
  expect(lambStrip.dampingRatios[2]).toBeLessThan(axialLine.dampingRatios[2]);
});

test('constant-loss material damping is the default and keeps the radiation weights', async () => {
  const {MATERIALS} = await import('../../src/modal-analysis');
  const {createUndercutBarModel} = await import('../../src/physical-synthesis');
  const bar = {
    length: 0.3,
    width: 0.055,
    thickness: 0.02,
    material: MATERIALS['wood-rosewood'],
    stripCrossSection: 'axial-line' as const,
    undercut: {length: 0.13, depth: 0.011, profile: 'polynomial' as const}
  };
  const legacy = createUndercutBarModel({...bar, materialDamping: 'square-root-loss'});
  const constant = createUndercutBarModel({...bar, materialDamping: 'constant-loss'});
  expect(createUndercutBarModel(bar).dampingRatios).toStrictEqual(constant.dampingRatios);
  expect(constant.radiationWeights).toStrictEqual(legacy.radiationWeights);
  // The bar adds its small air loss on top of the constant material ratio of 0.004 / 2.
  for (const ratio of constant.dampingRatios) expect(ratio).toBeGreaterThanOrEqual(0.002);
  expect(constant.dampingRatios[0]).toBeLessThan(0.00201);
});
