// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPURasterRankFilter} from '../../src/raster-analysis/gpu-raster-rank-filter';
import {GPURasterFillNoData} from '../../src/raster-analysis/gpu-raster-fill-nodata';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPURasterFractionalZonalStatistics} from '../../src/raster-analysis/gpu-raster-fractional-coverage';
import {GPURasterFractionalZonalDistribution} from '../../src/raster-analysis/gpu-raster-fractional-zonal-distribution';
import {
  getGPURasterWalkingCostParameterValues,
  GPURasterWalkingCost
} from '../../src/raster-analysis/gpu-raster-walking-cost';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {createParityGraph} from '../oracles/parity-wp2-geodesic-harness';
import {readFloat32, readUint32, submitGraph} from '../utils/gpu-contributor-test-utils';

it('shares offset raster samples and live validity across walking and fractional consumers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createParityGraph(device);
  const {graph} = rig;
  const grid = {
    width: 7,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0] as const,
    pixelInterpretation: 'area' as const
  };
  const {width} = grid;
  const values = rig.input('samples', [99, 6, NaN, Infinity, -Infinity, 14, 2, 16], 'float32');
  const flags = rig.input('flags', [0, 7, 1, 1, 1, 0, 2, 1], 'uint32');
  const input = {
    id: 'source',
    format: 'float32' as const,
    storage: {
      kind: 'buffer' as const,
      values: graph.createDataView(values.view.buffer, {
        format: 'float32',
        byteOffset: 4,
        length: width
      })
    },
    validity: graph.createDataView(flags.view.buffer, {
      format: 'uint32',
      byteOffset: 4,
      length: width
    })
  };
  const coverage = {
    zoneIds: rig.input('zones', Array(width).fill(0), 'uint32').view,
    cellIds: rig.input('cells', [0, 1, 2, 3, 4, 5, 6], 'uint32').view,
    fractions: rig.input('fractions', Array(width).fill(1), 'float32').view,
    zoneValidity: rig.input('zone-validity', [1], 'uint32').view,
    status: {
      count: rig.input('count', [width], 'uint32').view,
      requiredCount: rig.input('required', [width], 'uint32').view,
      overflow: rig.input('overflow', [0], 'uint32').view
    }
  };
  const common = {grid, input, coverage, zoneCount: 1};
  const scalarMean = rig.output('scalar-mean', 1, 'float32');
  const scalarArea = rig.output('scalar-area', 1, 'float32');
  const distributionMean = rig.output('distribution-mean', 1, 'float32');
  const distributionArea = rig.output('distribution-area', 1, 'float32');
  const passable = rig.output('passable', width, 'uint32');
  const costs = rig.output('costs', width, 'float32');
  const scalar = (name: string) => rig.output(name, 1, 'float32').view;
  const flag = (name: string) => rig.output(name, 1, 'uint32').view;
  try {
    graph.add(
      new GPURasterFractionalZonalStatistics({
        ...common,
        quantity: 'intensive',
        output: {
          mean: scalarMean.view,
          validArea: scalarArea.view,
          totals: scalar('total'),
          coveredArea: scalar('covered'),
          validity: flag('scalar-validity')
        }
      })
    );
    graph.add(
      new GPURasterFractionalZonalDistribution({
        ...common,
        probabilities: rig.input('probability', [0.5], 'float32').view,
        output: {
          mean: distributionMean.view,
          validArea: distributionArea.view,
          populationVariance: scalar('population-variance'),
          sampleVariance: scalar('sample-variance'),
          effectiveSampleSizes: scalar('sample-size'),
          weightSum: scalar('weights'),
          squaredWeightSum: scalar('squared-weights'),
          coveredArea: scalar('distribution-covered'),
          quantiles: scalar('median'),
          quantileValidity: flag('median-validity'),
          validity: flag('distribution-validity'),
          status: flag('distribution-status')
        }
      })
    );
    const parameters = getGPURasterWalkingCostParameterValues({}, grid);
    graph.add(
      new GPURasterWalkingCost({
        grid,
        elevation: input,
        friction: {
          id: 'friction',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: rig.input('resistance', [0, 0, 0, 0, 0, 0, Infinity], 'float32').view
          },
          validity: rig.input('resistance-validity', Array(width).fill(1), 'uint32').view
        },
        sources: rig.input('sources', Array(width).fill(1), 'uint32').view,
        parameters: rig.input('settings', Array.from(parameters), 'float32').view,
        maximumIterations: 1,
        output: {costs: costs.view, validity: passable.view, status: {converged: flag('converged')}}
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      for (const result of [scalarMean, distributionMean]) {
        expect(await readFloat32(result.buffer, 1)).toEqual([8]);
      }
      for (const result of [scalarArea, distributionArea]) {
        expect(await readFloat32(result.buffer, 1)).toEqual([3]);
      }
      expect(await readUint32(passable.buffer, width)).toEqual([1, 0, 0, 0, 0, 1, 0]);
      expect(await readFloat32(costs.buffer, width)).toEqual([0, NaN, NaN, NaN, NaN, 0, NaN]);

      flags.buffer.write(Uint32Array.of(0, 0, 1, 1, 1, 1, 1, 0));
      submitGraph(device, compiled, undefined);
      for (const result of [scalarArea, distributionArea]) {
        expect(await readFloat32(result.buffer, 1)).toEqual([2]);
      }
      expect(await readUint32(passable.buffer, width)).toEqual([0, 0, 0, 0, 1, 1, 0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});

it('rank and fill screen nonfinite donors on every submission of offset masked bands', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createParityGraph(device);
  const {graph} = rig;
  const width = 5;
  const grid = {
    width,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0] as const,
    pixelInterpretation: 'area' as const
  };
  const values = rig.input('samples', [100, 6, NaN, Infinity, -Infinity, 6], 'float32');
  const flags = rig.input('flags', [0, 7, 1, 1, 1, 2], 'uint32');
  const input = {
    id: 'observations',
    format: 'float32' as const,
    storage: {
      kind: 'buffer' as const,
      values: graph.createDataView(values.view.buffer, {
        format: 'float32',
        byteOffset: 4,
        length: width
      })
    },
    validity: graph.createDataView(flags.view.buffer, {
      format: 'uint32',
      byteOffset: 4,
      length: width
    })
  };
  const ranked = rig.output('ranked', width, 'float32');
  const rankValidity = rig.output('rank-validity', width, 'uint32');
  const fills = (['nearest', 'inverse-distance', 'gdal-four-quadrant'] as const).map(method => ({
    method,
    result: rig.output(method, width, 'float32'),
    filled: rig.output(method + '-filled', width, 'uint32'),
    validity: rig.output(method + '-valid', width, 'uint32'),
    invalidCount: rig.output(method + '-invalid', 1, 'uint32')
  }));
  try {
    graph.add(
      new GPURasterRankFilter({
        grid,
        input,
        radius: 2,
        noDataPolicy: 'ignore',
        output: {values: ranked.view, validity: rankValidity.view}
      })
    );
    for (const {method, result, filled, validity, invalidCount} of fills) {
      graph.add(
        new GPURasterFillNoData({
          id: method,
          grid,
          input,
          maximumDistance: 2,
          method,
          output: {
            values: result.view,
            filled: filled.view,
            validity: validity.view,
            status: {invalidCount: invalidCount.view}
          }
        })
      );
    }
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readFloat32(ranked.buffer, width)).toEqual([6, NaN, NaN, NaN, 6]);
      for (const {result, filled, invalidCount} of fills) {
        expect(await readFloat32(result.buffer, width)).toEqual([6, 6, 6, 6, 6]);
        expect(await readUint32(filled.buffer, width)).toEqual([0, 1, 1, 1, 0]);
        expect(await readUint32(invalidCount.buffer, 1)).toEqual([0]);
      }
      flags.buffer.write(Uint32Array.of(0, 0, 1, 1, 1, 2));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(rankValidity.buffer, width)).toEqual([0, 0, 0, 0, 1]);
      for (const {result, filled, invalidCount} of fills) {
        expect(await readFloat32(result.buffer, width)).toEqual([NaN, NaN, 6, 6, 6]);
        expect(await readUint32(filled.buffer, width)).toEqual([0, 0, 1, 1, 0]);
        expect(await readUint32(invalidCount.buffer, 1)).toEqual([2]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});
