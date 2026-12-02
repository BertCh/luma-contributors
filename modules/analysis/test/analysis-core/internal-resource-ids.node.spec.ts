// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUValueCube} from '../../src/dataframe-analysis/value-cube/gpu-value-cube';
import {GPUCatchmentAccessibility} from '../../src/gpu-spatial-analysis/catchment-accessibility/gpu-catchment-accessibility';
import {GPUSpaceTimeCrossCorrelation} from '../../src/gpu-spatial-analysis/space-time-statistics/gpu-space-time-cross-correlation';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

function createPortGraph(id: string) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const port = <Format extends 'float32' | 'uint32'>(name: string, format: Format, length = 1) =>
    createTransientView(graph, `${id}-${name}`, format, length);
  return {graph, port, device};
}

it('builds a 2SFCA graph with a caller-owned ratios port named 2sfca-ratios', () => {
  const id = '2sfca';
  const {graph, port, device} = createPortGraph(id);
  const weights = (name: string) => ({
    offsets: port(`${name}-offsets`, 'uint32', 2),
    neighbors: port(`${name}-neighbors`, 'uint32'),
    weights: port(`${name}-weights`, 'float32'),
    distances: port(`${name}-distances`, 'float32'),
    status: {
      count: port(`${name}-count`, 'uint32'),
      requiredCount: port(`${name}-requiredCount`, 'uint32'),
      overflow: port(`${name}-overflow`, 'uint32'),
      candidateOverflow: port(`${name}-candidateOverflow`, 'uint32')
    }
  });
  try {
    const contributor = new GPUCatchmentAccessibility({
      id,
      method: '2sfca',
      supply: port('supply', 'float32'),
      demand: port('demand', 'float32'),
      facilityWeights: weights('facilityWeights'),
      demandWeights: weights('demandWeights'),
      costsComplete: port('costsComplete', 'uint32'),
      output: {
        accessibility: port('accessibility', 'float32'),
        ratios: port('ratios', 'float32'),
        reachableFacilities: port('reachableFacilities', 'uint32'),
        demandValidity: port('demandValidity', 'uint32')
      }
    });
    expect(() => graph.add(contributor)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('builds a per-bin value cube with a caller-owned counts port', () => {
  const id = 'value-cube';
  const {graph, port, device} = createPortGraph(id);
  try {
    const contributor = new GPUValueCube({
      id,
      scaleMode: 'per-bin',
      cellCount: 1,
      periodCount: 2,
      cells: port('cells', 'uint32', 2),
      periods: port('periods', 'uint32', 2),
      values: port('values', 'float32', 2),
      mask: port('mask', 'uint32', 2),
      output: {
        validCount: port('counts', 'uint32', 2),
        sum: port('sums', 'float32', 2),
        mean: port('means', 'float32', 2),
        status: {invalidCount: port('invalidCount', 'uint32')}
      }
    });
    expect(() => graph.add(contributor)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('builds a space-time cross correlation with a caller-owned tested-count port', () => {
  const id = 'space-time-cross-correlation';
  const {graph, port, device} = createPortGraph(id);
  try {
    const contributor = new GPUSpaceTimeCrossCorrelation({
      id,
      first: port('first', 'float32', 4),
      second: port('second', 'float32', 4),
      cellCount: 1,
      periodCount: 4,
      lags: [0],
      layout: 'cell-major',
      output: {
        correlations: port('correlations', 'float32'),
        pValues: port('p-values', 'float32'),
        testedCount: port('tested-count', 'uint32')
      }
    });
    expect(() => graph.add(contributor)).not.toThrow();
  } finally {
    device.destroy();
  }
});
