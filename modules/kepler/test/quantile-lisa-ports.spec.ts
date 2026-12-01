// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {requireTestDevice} from '../../analysis/src/testing/require-test-device';
import {CatalogGpuSession} from '../src/analysis/catalog-gpu-session';
import {addKeplerPointQuantileLISA} from '../src/analysis/point-quantile-lisa';
import {addKeplerAnalysisRecipe} from '../src/analysis/recipe-bindings';
import {getKeplerPointWeightSpatialContext} from '../src/analysis/point-weight-coordinates';
import type {KeplerPointWeightsBinding} from '../src/analysis/point-weights';

test.each([
  ['greater', false, false],
  ['two-sided', false, false],
  ['geoda-legacy', false, false],
  ['greater', true, false],
  ['two-sided', true, false],
  ['geoda-legacy', true, false],
  ['greater', true, true]
] as const)('public point inference ports for %s candidate loss=%s recipe=%s', async (alternative, candidateLoss, recipe) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new CatalogGpuSession(
    device,
    `point-ports-${alternative}-${candidateLoss}-${recipe}`
  );
  let result: {destroyParameters(): void} | undefined;
  try {
    const source = {datasetId: 'three-selected-points', revision: 1};
    const weightsSettings = {
      kind: 'knn' as const,
      longitudeColumn: 'longitude',
      latitudeColumn: 'latitude',
      k: 1,
      coordinateSpace: 'longitude-latitude' as const,
      metric: 'great-circle' as const,
      units: 'meters' as const
    };
    const status = {
      overflow: session.input('weights-overflow', Uint32Array.of(0), 'uint32'),
      requiredCount: session.input('weights-required', Uint32Array.of(6), 'uint32'),
      invalidCount: session.input('weights-invalid', Uint32Array.of(0), 'uint32')
    };
    const mask = session.input('mask', new Uint32Array(6).fill(1), 'uint32');
    const pointWeights: KeplerPointWeightsBinding = {
      source,
      settings: weightsSettings,
      status,
      coordinateMask: mask,
      weights: {
        offsets: session.input('offsets', Uint32Array.of(0, 1, 2, 3, 4, 5, 6), 'uint32'),
        neighbors: session.input('neighbors', Uint32Array.of(1, 0, 3, 2, 5, 4), 'uint32'),
        weights: session.input('weights', new Float32Array(6).fill(1), 'float32'),
        status: {
          ...status,
          candidateOverflow: session.input(
            'candidate-overflow',
            Uint32Array.of(Number(candidateLoss)),
            'uint32'
          )
        },
        spatialContext: getKeplerPointWeightSpatialContext(weightsSettings),
        information: {
          rowCount: 6,
          transform: 'binary',
          hasSelfWeights: false,
          symmetric: true,
          provenance: {source: 'GPUNeighborSearch', criterion: 'knn', neighborCount: 1}
        }
      }
    };
    const settings = {
      quantileCount: 2,
      selectedQuantile: 2,
      seed: 7,
      permutationCount: 39,
      significanceLevel: 0.05,
      multipleTesting: 'none' as const,
      islands: 'exclude' as const,
      quantileMethod: 'type-5' as const,
      alternative
    };
    const tested = session.output('tested', 'uint32', 6);
    const analysisCount = session.output('analysis-count', 'uint32', 1);
    const pseudoPValues = session.output('p-values', 'float32', 6);
    const overflow = session.output('overflow', 'uint32', 1);
    const weightsOverflow = session.output('permutation-weights-overflow', 'uint32', 1);
    const candidateOverflow = session.output('permutation-candidate-overflow', 'uint32', 1);
    const invalidInput = session.output('permutation-invalid-input', 'uint32', 1);
    const complete = session.output('permutation-complete', 'uint32', 1);
    const ineligibleCount = session.output('ineligible-count', 'uint32', 1);
    const outputs = {
      tested: tested.view,
      analysisCount: analysisCount.view,
      pseudoPValues: pseudoPValues.view,
      status: {
        overflow: overflow.view,
        weightsOverflow: weightsOverflow.view,
        candidateOverflow: candidateOverflow.view,
        invalidInput: invalidInput.view,
        complete: complete.view,
        ineligibleCount: ineligibleCount.view
      }
    };
    const values = session.input('values', Float32Array.of(1, 2, 3, 4, 5, 6), 'float32');
    result = recipe
      ? addKeplerAnalysisRecipe(
          session.graph,
          {
            schemaVersion: 1,
            algorithmVersion: 1,
            id: 'point-recipe-loss',
            source,
            population: 'all',
            backendPolicy: 'require-gpu',
            operation: {
              kind: 'quantile-lisa-points',
              column: 'value',
              weights: weightsSettings,
              ...settings
            }
          },
          {source, columns: {value: values}, pointWeights, outputs: {quantileLisa: outputs}}
        )
      : addKeplerPointQuantileLISA(session.graph, {
          source,
          population: 'all',
          values,
          mask,
          pointWeights,
          settings,
          outputs
        });
    session.run();
    // Type-5 median is 3.5. Rows 3,4,5 are members, but only rows 4 and 5 have
    // selected neighbors and positive joins. All six rows are analyzed non-islands.
    expect(Array.from(await session.readUint32(tested))).toEqual(
      candidateLoss ? [0, 0, 0, 0, 0, 0] : [0, 0, 0, 0, 1, 1]
    );
    expect(await session.readScalar(overflow)).toBe(0);
    expect(await session.readScalar(weightsOverflow)).toBe(0);
    expect(await session.readScalar(candidateOverflow)).toBe(Number(candidateLoss));
    expect(await session.readScalar(invalidInput)).toBe(0);
    // Zero joins preserve completeness under the maintainer decision of 2026-12-01 (item 5).
    expect(await session.readScalar(complete)).toBe(Number(!candidateLoss));
    expect(await session.readScalar(ineligibleCount)).toBe(candidateLoss ? 0 : 4);
    const probabilities = await session.readFloat32(pseudoPValues);
    expect(probabilities).toHaveLength(6);
    for (const row of [0, 1, 2, 3]) expect(probabilities[row]).toBeNaN();
    for (const row of [4, 5]) {
      if (candidateLoss) expect(probabilities[row]).toBeNaN();
      else expect(Number.isFinite(probabilities[row])).toBe(true);
    }
    if (!candidateLoss) expect(await session.readScalar(analysisCount)).toBe(6);
  } finally {
    await session.dispose();
    result?.destroyParameters();
  }
});

test('point Quantile LISA publishes the inference certificate on every submission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new CatalogGpuSession(device, 'quantile-lisa-complete');
  let result: ReturnType<typeof addKeplerPointQuantileLISA> | undefined;
  try {
    const source = {datasetId: 'quantile-weights-certificates', revision: 1};
    const weightsSettings = {
      kind: 'knn',
      longitudeColumn: 'longitude',
      latitudeColumn: 'latitude',
      k: 1,
      coordinateSpace: 'longitude-latitude',
      metric: 'great-circle',
      units: 'meters'
    } as const;
    const mask = session.input('mask', new Uint32Array(6).fill(1), 'uint32');
    const rootCertificate = session.output('root-certificate', 'uint32', 1);
    const childCertificate = session.output('child-certificate', 'uint32', 1);
    const rootOverflow = session.output('root-overflow', 'uint32', 1);
    const readCertificate = vi.fn(() => rootCertificate.view);
    const pointWeights: KeplerPointWeightsBinding = {
      source,
      settings: weightsSettings,
      coordinateMask: mask,
      status: {
        overflow: rootOverflow.view,
        requiredCount: session.input('weights-required', Uint32Array.of(9), 'uint32'),
        invalidCount: session.input('weights-invalid', Uint32Array.of(0), 'uint32')
      },
      weights: {
        rowCount: 6,
        status: Object.create({
          get complete() {
            return readCertificate();
          }
        }),
        spatialContext: getKeplerPointWeightSpatialContext(weightsSettings),
        information: {
          rowCount: 6,
          transform: 'binary',
          hasSelfWeights: true,
          symmetric: false,
          provenance: {source: 'GPUNeighborSearch', criterion: 'knn', neighborCount: 1}
        },
        chunks: [
          {
            rowStart: 0,
            rowCount: 3,
            weights: {
              offsets: session.input('island-offsets', Uint32Array.of(0, 1, 2, 3), 'uint32'),
              neighbors: session.input('island-neighbors', Uint32Array.of(0, 1, 2), 'uint32'),
              weights: session.input('island-weights', Float32Array.of(1, 1, 1), 'float32')
            }
          },
          {
            rowStart: 3,
            rowCount: 3,
            weights: {
              offsets: session.input('cluster-offsets', Uint32Array.of(0, 2, 4, 6), 'uint32'),
              neighbors: session.input(
                'cluster-neighbors',
                Uint32Array.of(3, 4, 4, 5, 3, 5),
                'uint32'
              ),
              weights: session.input('cluster-weights', new Float32Array(6).fill(1), 'float32'),
              status: {complete: childCertificate.view}
            }
          }
        ]
      }
    };
    const tested = session.output('tested', 'uint32', 6);
    const analysisCount = session.output('analysis-count', 'uint32', 1);
    const pseudoPValues = session.output('p-values', 'float32', 6);
    const overflow = session.output('overflow', 'uint32', 1);
    const candidateOverflow = session.output('candidate-overflow', 'uint32', 1);
    const invalidInput = session.output('invalid-input', 'uint32', 1);
    const complete = session.output('complete', 'uint32', 1);
    const ineligibleCount = session.output('ineligible-count', 'uint32', 1);
    const invalidQuantile = session.output('invalid-quantile', 'uint32', 1);
    result = addKeplerPointQuantileLISA(session.graph, {
      source,
      population: 'all',
      mask,
      pointWeights,
      values: session.input('values', Float32Array.of(1, 2, 3, 4, 5, 6), 'float32'),
      settings: {
        quantileCount: 2,
        selectedQuantile: 2,
        seed: 7,
        permutationCount: 9,
        significanceLevel: 0.05,
        multipleTesting: 'none',
        islands: 'exclude',
        quantileMethod: 'type-5',
        alternative: 'greater'
      },
      outputs: {
        tested: tested.view,
        analysisCount: analysisCount.view,
        pseudoPValues: pseudoPValues.view,
        invalidQuantile: invalidQuantile.view,
        status: {
          overflow: overflow.view,
          weightsOverflow: rootOverflow.view,
          candidateOverflow: candidateOverflow.view,
          invalidInput: invalidInput.view,
          complete: complete.view,
          ineligibleCount: ineligibleCount.view
        }
      }
    });
    const weightsStage = result.status.stages.find(({stage}) => stage === 'weights');
    expect(weightsStage?.status).toHaveProperty('complete', rootCertificate.view);
    expect(readCertificate).toHaveBeenCalledTimes(1);
    expect(result.status.weightsOverflow).toBe(rootOverflow.view);
    expect(result.status.complete).toBe(complete.view);
    expect(result.status.ineligibleCount).toBe(ineligibleCount.view);
    const stage = result.status.stages.find(({stage}) => stage === 'conditional-permutation');
    expect(stage?.status).toHaveProperty('complete', complete.view);
    expect(stage?.status).toHaveProperty('ineligibleCount', ineligibleCount.view);
    for (const [rootComplete, childComplete] of [
      [1, 1],
      [0, 1],
      [1, 1],
      [1, 0],
      [1, 1]
    ]) {
      rootCertificate.buffer.write(Uint32Array.of(rootComplete));
      childCertificate.buffer.write(Uint32Array.of(childComplete));
      session.run();
      const publishable = rootComplete === 1 && childComplete === 1;
      expect(await session.readScalar(complete)).toBe(Number(publishable));
      expect(await session.readScalar(ineligibleCount)).toBe(0);
      expect(await session.readScalar(analysisCount)).toBe(publishable ? 3 : 0);
      for (const word of [overflow, rootOverflow, candidateOverflow, invalidInput, invalidQuantile])
        expect(await session.readScalar(word)).toBe(0);
      expect(Array.from(await session.readUint32(tested))).toEqual(
        publishable ? [0, 0, 0, 1, 1, 1] : [0, 0, 0, 0, 0, 0]
      );
      const probabilities = await session.readFloat32(pseudoPValues);
      expect(probabilities.slice(0, 3).every(Number.isNaN)).toBe(true);
      expect(probabilities.slice(3).every(publishable ? Number.isFinite : Number.isNaN)).toBe(true);
      await session.waitForCompletion();
    }
  } finally {
    await session.dispose();
    result?.destroyParameters();
  }
});
