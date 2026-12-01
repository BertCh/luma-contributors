// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPU_PERMUTATION_PARAMETER_LENGTH} from '../../../src/gpu-spatial-analysis/permutation-inference/index';
import {
  addHotSpotAnalysisRecipe,
  addRateClusterMapRecipe
} from '../../../src/gpu-spatial-analysis/recipes/index';
import {GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH} from '../../../src/gpu-spatial-analysis/spatial-autocorrelation/index';
import {requireTestDevice} from '../../utils/require-test-device';
import {RecipeTestFixture} from './recipe-harness';

it('the hot spot permutation stage reports rejected Getis–Ord rows separately from capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'hot-spot-permutation-causes');
  try {
    const overflow = fixture.output('overflow', 'uint32', 1);
    const weightsOverflow = fixture.output('weights-overflow', 'uint32', 1);
    const candidateOverflow = fixture.output('candidate-overflow', 'uint32', 1);
    const invalidInput = fixture.output('invalid-input', 'uint32', 1);
    const invalidCount = fixture.output('invalid-count', 'uint32', 1);
    const pseudoPValues = fixture.output('p-values', 'float32', 3);
    const status = {
      overflow: overflow.view,
      weightsOverflow: weightsOverflow.view,
      candidateOverflow: candidateOverflow.view,
      invalidInput: invalidInput.view,
      invalidCount: invalidCount.view
    };
    const result = addHotSpotAnalysisRecipe(fixture.graph, {
      parameters: fixture.parameterBuffer(
        'autocorrelation',
        'float32',
        GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH
      ),
      minimumNeighbors: 1,
      source: {
        kind: 'lattice',
        width: 3,
        height: 1,
        values: fixture.input('values', Float32Array.of(-1, 2, 3), 'float32', 3),
        neighborCapacity: 6
      },
      permutation: {
        parameters: fixture.parameterBuffer(
          'permutation',
          'uint32',
          GPU_PERMUTATION_PARAMETER_LENGTH
        ),
        maximumPermutations: 9
      },
      output: {permutation: {status, pseudoPValues: pseudoPValues.view}}
    });
    expect(result.permutation?.status).toEqual(status);
    expect(result.status.stages.find(stage => stage.stage === 'permutation')?.status).toBe(
      result.permutation?.status
    );
    fixture.run();
    expect(await fixture.readUint32(invalidCount, 1)).toEqual([1]);
    for (const word of [overflow, weightsOverflow, candidateOverflow, invalidInput])
      expect(await fixture.readUint32(word, 1)).toEqual([0]);
    expect((await fixture.readFloat32(pseudoPValues, 3)).every(Number.isNaN)).toBe(true);
  } finally {
    fixture.destroy();
  }
});

it('the rate cluster permutation stage forwards candidate loss separately from capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'rate-cluster-permutation-causes');
  try {
    const overflow = fixture.output('overflow', 'uint32', 1);
    const weightsOverflow = fixture.output('weights-overflow', 'uint32', 1);
    const candidateOverflow = fixture.output('candidate-overflow', 'uint32', 1);
    const invalidInput = fixture.output('invalid-input', 'uint32', 1);
    const pseudoPValues = fixture.output('p-values', 'float32', 3);
    const status = {
      overflow: overflow.view,
      weightsOverflow: weightsOverflow.view,
      candidateOverflow: candidateOverflow.view,
      invalidInput: invalidInput.view
    };
    const result = addRateClusterMapRecipe(fixture.graph, {
      parameters: fixture.parameterBuffer(
        'autocorrelation',
        'float32',
        GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH
      ),
      events: fixture.input('events', Float32Array.of(1, 4, 8), 'float32', 3),
      populations: fixture.input('population', Float32Array.of(10, 10, 10), 'float32', 3),
      polygons: {
        kind: 'polygons',
        featureOffsets: fixture.input('features', Uint32Array.of(0, 1, 2, 3), 'uint32', 4),
        polygonOffsets: fixture.input('polygons', Uint32Array.of(0, 1, 2, 3), 'uint32', 4),
        ringOffsets: fixture.input('rings', Uint32Array.of(0, 4, 8, 12), 'uint32', 4),
        positions: fixture.input(
          'positions',
          Float32Array.of(0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 2, 0, 2, 1, 1, 1, 2, 0, 3, 0, 3, 1, 2, 1),
          'float32x2',
          12
        )
      },
      criterion: 'rook',
      neighborCapacity: 6,
      pairCapacity: 1,
      permutation: {
        parameters: fixture.parameterBuffer(
          'permutation',
          'uint32',
          GPU_PERMUTATION_PARAMETER_LENGTH
        ),
        maximumPermutations: 9
      },
      palette: fixture.input('palette', new Uint32Array(5), 'uint32', 5),
      output: {permutation: {status, pseudoPValues: pseudoPValues.view}}
    });
    expect(result.permutation?.status).toEqual(status);
    expect(result.status.stages.find(stage => stage.stage === 'permutation')?.status).toBe(
      result.permutation?.status
    );
    fixture.run();
    expect(await fixture.readUint32(candidateOverflow, 1)).toEqual([1]);
    for (const word of [overflow, weightsOverflow, invalidInput])
      expect(await fixture.readUint32(word, 1)).toEqual([0]);
    expect((await fixture.readFloat32(pseudoPValues, 3)).every(Number.isNaN)).toBe(true);
  } finally {
    fixture.destroy();
  }
});
