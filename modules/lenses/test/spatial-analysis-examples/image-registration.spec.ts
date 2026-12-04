// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getXFeatWeightLayout,
  XFEAT_DESCRIPTOR_DIMENSIONS
} from '@luma-contributors/analysis/raster-analysis';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {runImageRegistration} from '../../../../examples/deck/spatial-analysis-showcase/image-registration/registration-graph';
import {getRegistrationResiduals} from '../../../../examples/deck/spatial-analysis-showcase/image-registration/residuals';
import {createSyntheticImageRegistration} from '../../../../examples/deck/spatial-analysis-showcase/image-registration/synthetic-pair';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  randomWeights,
  REDUCED_CHANNELS,
  syntheticBand
} from '../../../analysis/test/gpu-raster/image-feature-match/xfeat-test-data';
import {REGISTRATION_ORACLE} from './image-registration-oracle';

it('matches permuted supplied features and recovers all held-out controls despite a false match', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const example = createSyntheticImageRegistration();
  const result = await runImageRegistration(device, example);
  expect(result.nodeOrder).toContain('image-registration-demo-select-mutual-matches');
  expect(result.nodeOrder).toContain('image-registration-demo-affine-publish-fit');
  expect(result.matches.status).toEqual({count: 6, requiredCount: 6, overflow: 0, complete: 1});
  expect(Array.from(result.first.validity)).toEqual(REGISTRATION_ORACLE.firstValidity);
  expect(Array.from(result.second.validity)).toEqual(REGISTRATION_ORACLE.secondValidity);
  expect(Array.from(result.matches.leftRows)).toEqual(REGISTRATION_ORACLE.leftRows);
  expect(Array.from(result.matches.rightRows)).toEqual(REGISTRATION_ORACLE.rightRows);
  for (const [index, score] of REGISTRATION_ORACLE.scores.entries()) {
    expect(Math.abs(result.matches.scores[index] - score)).toBeLessThan(1e-6);
  }
  expect(result.affine.validity).toBe(1);
  expect(result.affine.inlierCount).toBe(REGISTRATION_ORACLE.inlierCount);
  expect(result.affine.status).toEqual({
    iterationCount: 64,
    converged: 0,
    iterationLimitReached: 1,
    approximation: 1
  });
  for (const [index, coefficient] of result.affine.coefficients.entries()) {
    expect(Math.abs(coefficient - REGISTRATION_ORACLE.coefficients[index])).toBeLessThan(1e-4);
  }

  const diagnostics = getRegistrationResiduals(result, example.controlPoints);
  expect(diagnostics.pairs.map(pair => pair.classification)).toEqual(
    REGISTRATION_ORACLE.classifications
  );
  expect(
    diagnostics.unmatched.map(feature => [feature.image, feature.row, feature.classification])
  ).toEqual(REGISTRATION_ORACLE.unmatched);
  expect(diagnostics.controls).toHaveLength(4);
  for (const [index, [knownColumn, knownRow]] of REGISTRATION_ORACLE.controls.entries()) {
    const control = diagnostics.controls[index];
    expect(control.second).toEqual([knownColumn, knownRow]);
    expect(control.residual).toBeDefined();
    // Let only sub-millipixel differences through. NaNs fail each bound.
    expect(Math.abs(control.residual!.recovered[0] - knownColumn)).toBeLessThan(1e-3);
    expect(Math.abs(control.residual!.recovered[1] - knownRow)).toBeLessThan(1e-3);
    expect(control.residual!.distance).toBeLessThan(1e-3);
  }
  const outlier = diagnostics.pairs.find(pair => pair.leftRow === 5);
  expect(Math.abs(outlier!.residual!.distance - REGISTRATION_ORACLE.outlierResidual)).toBeLessThan(
    1e-3
  );
}, 120_000);

it('keeps three identical six-component pairs at cutoff one and rejects subnormal-only descriptors', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const example = createSyntheticImageRegistration();
  const descriptors = new Float32Array(4 * XFEAT_DESCRIPTOR_DIMENSIONS);
  for (let row = 0; row < 3; row++) {
    const start = row * XFEAT_DESCRIPTOR_DIMENSIONS + 6 * row;
    descriptors.fill(1, start, start + 6);
  }
  descriptors[3 * XFEAT_DESCRIPTOR_DIMENSIONS] = 2 ** -149;
  const validity = Uint32Array.of(1, 1, 1, 1);
  const result = await runImageRegistration(device, {
    ...example,
    input: {
      kind: 'features',
      first: {coordinates: Float32Array.of(2, 3, 11, 4, 4, 12, 14, 14), descriptors, validity},
      second: {coordinates: Float32Array.of(5, 8, 14, 9, 7, 17, 17, 19), descriptors, validity}
    },
    parameters: {...example.parameters, cosineThreshold: 1}
  });
  expect(Array.from(result.first.validity)).toEqual([1, 1, 1, 0]);
  expect(Array.from(result.second.validity)).toEqual([1, 1, 1, 0]);
  expect(result.matches.status).toEqual({count: 3, requiredCount: 3, overflow: 0, complete: 1});
  expect(Array.from(result.matches.leftRows)).toEqual([0, 1, 2]);
  expect(Array.from(result.matches.rightRows)).toEqual([0, 1, 2]);
  expect(Array.from(result.matches.scores)).toEqual([1, 1, 1]);
  expect(result.affine.validity).toBe(1);
  expect(result.affine.inlierCount).toBe(3);
  for (const [index, expected] of [1, 0, 3, 0, 1, 5].entries()) {
    expect(Math.abs(result.affine.coefficients[index] - expected)).toBeLessThan(1e-5);
  }
}, 120_000);

it('fits with caller XFeat weights and loses that fit after one source pixel becomes invalid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Reuse the deterministic positive XFeat fixture. Identical images yield the identity map.
  const image = {width: 32, height: 32, values: syntheticBand(32, 32, 0, 1)};
  const layout = getXFeatWeightLayout(REDUCED_CHANNELS);
  const props = {
    first: image,
    second: image,
    input: {
      kind: 'weights' as const,
      layout,
      channels: REDUCED_CHANNELS,
      keypointCount: 12,
      shards: randomWeights(layout)
    },
    maximumIterations: 64,
    parameters: {
      detectionThreshold: 0.014,
      cosineThreshold: 0.9999,
      inlierRadius: 0.75,
      seed: 0x6fedc
    }
  };
  const controlPoints = (
    [
      [3, 5],
      [23, 5],
      [5, 27],
      [28, 28]
    ] as const
  ).map(point => ({first: point, second: point}));
  const valid = await runImageRegistration(device, props);
  expect(valid.first.status).toEqual({count: 12, requiredCount: 46, overflow: 1, invalidCount: 0});
  expect(valid.second.status).toEqual(valid.first.status);
  expect(valid.matches.status).toEqual({count: 12, requiredCount: 12, overflow: 0, complete: 1});
  expect(Array.from(valid.matches.leftRows)).toEqual(Array.from({length: 12}, (_, row) => row));
  expect(Array.from(valid.matches.rightRows)).toEqual(Array.from(valid.matches.leftRows));
  expect(valid.affine.validity).toBe(1);
  expect(valid.affine.inlierCount).toBe(12);
  expect(valid.affine.status).toEqual({
    iterationCount: 64,
    converged: 0,
    iterationLimitReached: 1,
    approximation: 1
  });
  const validControls = getRegistrationResiduals(valid, controlPoints).controls;
  expect(validControls).toHaveLength(4);
  for (const [index, point] of controlPoints.entries()) {
    expect(validControls[index].second).toEqual(point.second);
    expect(validControls[index].residual!.distance).toBeLessThan(1e-3);
  }

  const invalidPixels = image.values.slice();
  invalidPixels[0] = -1;
  const result = await runImageRegistration(device, {
    ...props,
    first: {...image, values: invalidPixels}
  });
  expect(result.first.status).toEqual({count: 0, requiredCount: 0, overflow: 0, invalidCount: 1});
  expect(result.second.status).toEqual(valid.second.status);
  expect(result.first.coordinates).toHaveLength(0);
  expect(result.second.validity).toEqual(valid.second.validity);
  expect(result.matches.status).toEqual({count: 0, requiredCount: 0, overflow: 0, complete: 0});
  expect(result.matches.leftRows).toHaveLength(0);
  expect(result.affine.validity).toBe(0);
  expect(result.affine.inlierCount).toBe(0);
  expect(result.affine.coefficients).toHaveLength(6);
  expect(result.affine.coefficients.every(Number.isNaN)).toBe(true);
  expect(result.affine.status).toEqual({
    iterationCount: 0,
    converged: 0,
    iterationLimitReached: 0,
    approximation: 0
  });
  const diagnostics = getRegistrationResiduals(result, controlPoints);
  expect(diagnostics.controls).toHaveLength(4);
  for (const [index, point] of controlPoints.entries()) {
    expect(diagnostics.controls[index].second).toEqual(point.second);
    expect(diagnostics.controls[index].residual).toBeUndefined();
  }
}, 180_000);
