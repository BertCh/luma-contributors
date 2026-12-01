// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../analysis/src/testing/require-test-device';
import {CatalogGpuSession} from '../src/analysis/catalog-gpu-session';
import {addKeplerPointBivariateLocalMoran} from '../src/analysis/point-bivariate-local-moran';
import {addKeplerPointLocalMoran} from '../src/analysis/point-local-moran';
import {getKeplerPointWeightSpatialContext} from '../src/analysis/point-weight-coordinates';
import type {KeplerPointWeightsBinding} from '../src/analysis/point-weights';

test.each([
  'univariate',
  'bivariate'
] as const)('point %s Moran publishes weights capacity loss and failed certificates', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new CatalogGpuSession(device, `moran-status-${mode}`);
  let result: {destroyParameters(): void} | undefined;
  try {
    const source = {datasetId: 'four-points', revision: 1};
    const weightsSettings = {
      kind: 'knn',
      longitudeColumn: 'longitude',
      latitudeColumn: 'latitude',
      k: 1,
      coordinateSpace: 'longitude-latitude',
      metric: 'great-circle',
      units: 'meters'
    } as const;
    const mask = session.input('mask', Uint32Array.of(1, 1, 1, 1), 'uint32');
    const finalLoss = session.output('chunk-final-loss', 'uint32', 1);
    const candidateLoss = session.output('chunk-candidate-loss', 'uint32', 1);
    const rootCertificate = session.output('root-complete', 'uint32', 1);
    const childCertificate = session.output('child-complete', 'uint32', 1);
    const pointWeights: KeplerPointWeightsBinding = {
      source,
      settings: weightsSettings,
      coordinateMask: mask,
      status: {
        overflow: session.input('root-overflow', Uint32Array.of(0), 'uint32'),
        requiredCount: session.input('required-count', Uint32Array.of(8), 'uint32'),
        invalidCount: session.input('invalid-count', Uint32Array.of(0), 'uint32')
      },
      weights: {
        rowCount: 4,
        status: {complete: rootCertificate.view},
        spatialContext: getKeplerPointWeightSpatialContext(weightsSettings),
        information: {
          rowCount: 4,
          transform: 'binary',
          symmetric: true,
          hasSelfWeights: true,
          provenance: {source: 'GPUNeighborSearch', criterion: 'knn', neighborCount: 1}
        },
        chunks: [0, 2].map(rowStart => ({
          rowStart,
          rowCount: 2,
          weights: {
            offsets: session.input('offsets', Uint32Array.of(0, 2, 4), 'uint32'),
            neighbors: session.input(
              'neighbors',
              Uint32Array.of(rowStart, rowStart + 1, rowStart, rowStart + 1),
              'uint32'
            ),
            weights: session.input('weights', Float32Array.of(1, 1, 1, 1), 'float32'),
            ...(rowStart === 2
              ? {
                  status: {
                    overflow: finalLoss.view,
                    candidateOverflow: candidateLoss.view,
                    complete: childCertificate.view
                  }
                }
              : {})
          }
        }))
      }
    };
    const pValues = session.output('p-values', 'float32', 4);
    const inferenceOverflow = session.output('inference-overflow', 'uint32', 1);
    const weightsOverflow = session.output('weights-overflow', 'uint32', 1);
    const props = {
      source,
      population: 'all' as const,
      values: session.input('values', Float32Array.of(1, 3, 2, 7), 'float32'),
      mask,
      pointWeights,
      outputs: {
        pValues: pValues.view,
        status: {inferenceOverflow: inferenceOverflow.view, weightsOverflow: weightsOverflow.view}
      }
    };
    const settings = {
      islands: 'exclude',
      multipleTesting: 'none',
      significanceLevel: 0.05,
      permutationCount: 9,
      seed: 3
    } as const;
    result =
      mode === 'univariate'
        ? addKeplerPointLocalMoran(session.graph, {
            ...props,
            settings: {...settings, minimumNeighbors: 1, quadrantGating: 'permutation'}
          })
        : addKeplerPointBivariateLocalMoran(session.graph, {
            ...props,
            settings,
            secondValues: session.input('second-values', Float32Array.of(4, 1, 6, 2), 'float32')
          });

    for (const [final, candidate, rootComplete, childComplete] of [
      [0, 0, 1, 1],
      [1, 0, 1, 1],
      [0, 1, 1, 1],
      [0, 0, 1, 1],
      [0, 0, 0, 1],
      [0, 0, 1, 1],
      [0, 0, 1, 0],
      [0, 0, 1, 1]
    ]) {
      finalLoss.buffer.write(Uint32Array.of(final));
      candidateLoss.buffer.write(Uint32Array.of(candidate));
      rootCertificate.buffer.write(Uint32Array.of(rootComplete));
      childCertificate.buffer.write(Uint32Array.of(childComplete));
      session.run();
      const expectedLoss = final || candidate || Number(!rootComplete || !childComplete);
      expect(await session.readScalar(weightsOverflow)).toBe(0);
      expect(await session.readScalar(inferenceOverflow)).toBe(expectedLoss);
      expect(
        (await session.readFloat32(pValues)).every(expectedLoss ? Number.isNaN : Number.isFinite)
      ).toBe(true);
      await session.waitForCompletion();
    }
  } finally {
    await session.dispose();
    result?.destroyParameters();
  }
});

test('analytic point Local Moran follows root candidate loss on each submission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new CatalogGpuSession(device, 'analytic-root-candidate-loss');
  let result: ReturnType<typeof addKeplerPointLocalMoran> | undefined;
  try {
    const source = {datasetId: 'four-points', revision: 1};
    const settings = {
      kind: 'knn',
      longitudeColumn: 'longitude',
      latitudeColumn: 'latitude',
      k: 1,
      coordinateSpace: 'longitude-latitude',
      metric: 'great-circle',
      units: 'meters'
    } as const;
    const mask = session.input('mask', Uint32Array.of(1, 1, 1, 1), 'uint32');
    const candidateLoss = session.output('candidate-loss', 'uint32', 1);
    let candidateReads = 0;
    const pValues = session.output('p-values', 'float32', 4);
    const quadrants = session.output('quadrants', 'uint32', 4);
    result = addKeplerPointLocalMoran(session.graph, {
      source,
      population: 'all',
      values: session.input('values', Float32Array.of(-2, -1, 1, 3), 'float32'),
      mask,
      settings: {
        minimumNeighbors: 1,
        islands: 'exclude',
        multipleTesting: 'none',
        significanceLevel: 0.99,
        quadrantGating: 'analytic'
      },
      pointWeights: {
        source,
        settings,
        coordinateMask: mask,
        status: {
          overflow: session.input('root-overflow', Uint32Array.of(0), 'uint32'),
          requiredCount: session.input('required-count', Uint32Array.of(4), 'uint32'),
          invalidCount: session.input('invalid-count', Uint32Array.of(0), 'uint32')
        },
        weights: {
          offsets: session.input('offsets', Uint32Array.of(0, 1, 2, 3, 4), 'uint32'),
          neighbors: session.input('neighbors', Uint32Array.of(1, 0, 3, 2), 'uint32'),
          weights: session.input('weights', Float32Array.of(1, 1, 1, 1), 'float32'),
          status: Object.defineProperty({}, 'candidateOverflow', {
            get() {
              candidateReads++;
              return candidateLoss.view;
            }
          }),
          spatialContext: getKeplerPointWeightSpatialContext(settings),
          information: {
            rowCount: 4,
            transform: 'binary',
            symmetric: true,
            hasSelfWeights: false,
            provenance: {source: 'GPUNeighborSearch', criterion: 'knn', neighborCount: 1}
          }
        }
      },
      outputs: {pValues: pValues.view, quadrants: quadrants.view}
    });
    expect(candidateReads).toBe(1);
    for (const loss of [0, 1, 0]) {
      candidateLoss.buffer.write(Uint32Array.of(loss));
      session.run();
      expect(
        (await session.readFloat32(pValues)).every(loss ? Number.isNaN : Number.isFinite)
      ).toBe(true);
      expect((await session.readUint32(quadrants)).some(quadrant => quadrant !== 0)).toBe(
        loss === 0
      );
      await session.waitForCompletion();
    }
  } finally {
    await session.dispose();
    result?.destroyParameters();
  }
});
