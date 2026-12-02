// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {snapshotDensityConstructionProps} from '../../../src/gpu-spatial-analysis/point-density/density-construction-snapshot';
import {snapshotWeightsDescription} from '../../../src/gpu-spatial-analysis/spatial-weights/weights-construction-snapshot';
import {
  GPUZonalStatistics,
  type GPUZonalStatisticsProps
} from '../../../src/gpu-spatial-analysis/zonal-statistics/gpu-zonal-statistics';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('zonal statistics captures the same features that selected the feature-row route', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const pointFeatureRows = createTransientView(graph, 'feature-rows', 'uint32', 2);
    const positions = createTransientView(graph, 'polygon-positions', 'float32x2', 3);
    const ringOffsets = createTransientView(graph, 'ring-offsets', 'uint32', 2);
    const polygonOffsets = createTransientView(graph, 'polygon-offsets', 'uint32', 2);
    const featureOffsets = createTransientView(graph, 'feature-offsets', 'uint32', 2);
    const counts = createTransientView(graph, 'counts', 'uint32', 1);
    let reads = 0;
    const contributor = new GPUZonalStatistics({
      get features(): GPUZonalStatisticsProps['features'] {
        reads++;
        return reads === 1
          ? {kind: 'feature-rows', pointFeatureRows, featureCount: 1}
          : {
              kind: 'polygons',
              positions,
              ringOffsets,
              polygonOffsets,
              featureOffsets,
              candidateCapacity: 4
            };
      },
      positions,
      output: {pointCount: counts}
    });

    expect(reads).toBe(1);
    expect(contributor.props.features).toMatchObject({kind: 'feature-rows', featureCount: 1});
    expect(contributor.props.features).toHaveProperty('pointFeatureRows', pointFeatureRows);
  } finally {
    device.destroy();
  }
});

it('weights descriptions retain declared values hidden from proxy enumeration', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const offsets = createTransientView(graph, 'offsets', 'uint32', 2);
    const neighbors = createTransientView(graph, 'neighbors', 'uint32', 1);
    const weights = createTransientView(graph, 'weights', 'float32', 1);
    let reads = 0;
    const status = new Proxy({overflow: undefined}, {ownKeys: () => []});
    const description = new Proxy(
      {offsets, neighbors, weights, status},
      {
        ownKeys: () => ['neighbors', 'weights', 'status'],
        has: (target, key) => key !== 'offsets' && Reflect.has(target, key),
        get(target, key, receiver) {
          if (key === 'offsets') reads++;
          return Reflect.get(target, key, receiver);
        }
      }
    );

    const captured = snapshotWeightsDescription(description);

    expect(reads).toBe(1);
    expect(captured.offsets).toBe(offsets);
    expect(Object.hasOwn(captured.status, 'overflow')).toBe(true);
    expect(captured.status.overflow).toBeUndefined();
    expect(Object.hasOwn(captured.status, 'candidateOverflow')).toBe(false);
  } finally {
    device.destroy();
  }
});

it('density construction takes three required arguments', () => {
  expect(snapshotDensityConstructionProps.length).toBe(3);
});
