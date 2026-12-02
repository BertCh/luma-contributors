// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPURasterFractionalCoverageParameterValues,
  GPURasterFractionalCoverage,
  GPURasterFractionalZonalStatistics
} from '../../../src/raster-analysis/gpu-raster-fractional-coverage';
import {
  GPURasterFractionalZonalDistribution,
  GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_STATUS as STATUS
} from '../../../src/raster-analysis/gpu-raster-fractional-zonal-distribution';
import {createParityGraph} from '../../oracles/parity-wp2-geodesic-harness';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

const DOMAIN = {column: 0, row: 0, width: 4, height: 4};
const CELL_AREA = 2;
const NODATA = -999;
const ZONES = [
  {shell: [0.5, 0.5, 3.5, 3.5], hole: [1.5, 1.5, 2.5, 2.5]},
  {shell: [0.75, 1, 4, 3.5]}
] as const;
const TILES = [
  {column: 0, row: 0, width: 2, height: 2},
  {column: 2, row: 0, width: 2, height: 2},
  {column: 0, row: 2, width: 2, height: 2},
  {column: 2, row: 2, width: 2, height: 2}
];

type Rectangle = readonly [number, number, number, number];
type Loss = 'candidate' | 'tuple';

function ringPositions([left, top, right, bottom]: Rectangle): number[] {
  return [
    CELL_AREA * left,
    top,
    CELL_AREA * right,
    top,
    CELL_AREA * right,
    bottom,
    CELL_AREA * left,
    bottom
  ];
}

function cellValue(column: number, row: number, withNodata: boolean) {
  return withNodata && column === 2 && row === 1 ? NODATA : 1 + row * DOMAIN.width + column;
}

function cellValidity(column: number, row: number, withNodata: boolean) {
  return withNodata && column === 1 && row === 2 ? 0 : 1;
}

async function runRasterPart(
  device: Device,
  tile: typeof DOMAIN,
  nodataFrames: readonly boolean[],
  loss?: Loss
) {
  const rig = createParityGraph(device);
  // Each core has its own affine and local cell IDs. Indexed coverage's internal candidate
  // tiles split work inside this graph and do not partition the input raster.
  const grid = {
    width: tile.width,
    height: tile.height,
    affine: [CELL_AREA, 0, CELL_AREA * tile.column, 0, 1, tile.row] as const,
    pixelInterpretation: 'area' as const
  };
  const cellCount = tile.width * tile.height;
  const length = loss === 'tuple' ? 1 : cellCount * ZONES.length;
  const floatZones = (name: string) => rig.output(name, ZONES.length, 'float32');
  const uintZones = (name: string) => rig.output(name, ZONES.length, 'uint32');
  const count = rig.output('count', 1, 'uint32');
  const requiredCount = rig.output('required', 1, 'uint32');
  const overflow = rig.output('overflow', 1, 'uint32');
  const candidateOverflow = rig.output('candidate-overflow', 1, 'uint32');
  const zoneValidity = uintZones('zone-validity');
  const coverage = {
    zoneIds: rig.output('zone-ids', length, 'uint32').view,
    cellIds: rig.output('cell-ids', length, 'uint32').view,
    fractions: rig.output('fractions', length, 'float32').view,
    zoneValidity: zoneValidity.view,
    status: {
      count: count.view,
      requiredCount: requiredCount.view,
      overflow: overflow.view,
      candidateOverflow: candidateOverflow.view
    }
  };
  const parameters = rig.input(
    'parameters',
    Array.from(getGPURasterFractionalCoverageParameterValues(grid)),
    'float32'
  ).view;
  rig.graph.add(
    new GPURasterFractionalCoverage({
      grid,
      parameters,
      candidateCapacity: loss === 'candidate' ? 1 : cellCount * ZONES.length,
      zones: {
        positions: rig.input(
          'polygon-positions',
          [ZONES[0].shell, ZONES[0].hole, ZONES[1].shell].flatMap(ringPositions),
          'float32x2'
        ).view,
        featureOffsets: rig.input('feature-offsets', [0, 1, 2], 'uint32').view,
        polygonOffsets: rig.input('polygon-offsets', [0, 2, 3], 'uint32').view,
        ringOffsets: rig.input('ring-offsets', [0, 4, 8, 12], 'uint32').view
      },
      output: coverage
    })
  );
  const values = rig.input('values', Array<number>(cellCount).fill(0), 'float32');
  const mask = rig.input('mask', Array<number>(cellCount).fill(0), 'uint32');
  const input = {
    id: 'values',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: values.view},
    validity: mask.view,
    noDataValue: NODATA
  };
  const totals = floatZones('extensive-totals');
  const extensiveValidity = uintZones('extensive-validity');
  const distributionMeans = floatZones('distribution-means');
  const weights = floatZones('weights');
  const covered = floatZones('covered');
  const validArea = floatZones('valid-area');
  const distributionValidity = uintZones('distribution-validity');
  const distributionStatus = uintZones('distribution-status');
  const common = {grid, input, zoneCount: ZONES.length, coverage, parameters};
  rig.graph.add(
    new GPURasterFractionalZonalStatistics({
      ...common,
      quantity: 'extensive',
      output: {
        totals: totals.view,
        mean: floatZones('extensive-means').view,
        coveredArea: floatZones('extensive-covered').view,
        validArea: floatZones('extensive-valid-area').view,
        validity: extensiveValidity.view
      }
    })
  );
  rig.graph.add(
    new GPURasterFractionalZonalDistribution({
      ...common,
      probabilities: rig.input('probability', [0.5], 'float32').view,
      output: {
        mean: distributionMeans.view,
        populationVariance: floatZones('population-variances').view,
        sampleVariance: floatZones('sample-variances').view,
        effectiveSampleSizes: floatZones('effective-support').view,
        weightSum: weights.view,
        squaredWeightSum: floatZones('squared-weights').view,
        coveredArea: covered.view,
        validArea: validArea.view,
        quantiles: floatZones('quantiles').view,
        quantileValidity: uintZones('quantile-validity').view,
        validity: distributionValidity.view,
        status: distributionStatus.view
      }
    })
  );
  const compiled = await rig.graph.compileAsync();
  try {
    const results = [];
    for (const withNodata of nodataFrames) {
      const tileValues = new Float32Array(cellCount);
      const tileValidity = new Uint32Array(cellCount);
      for (let cell = 0; cell < cellCount; cell++) {
        const column = tile.column + (cell % tile.width);
        const row = tile.row + Math.floor(cell / tile.width);
        tileValues[cell] = cellValue(column, row, withNodata);
        tileValidity[cell] = cellValidity(column, row, withNodata);
      }
      values.buffer.write(tileValues);
      mask.buffer.write(tileValidity);
      submitGraph(device, compiled, undefined);
      results.push({
        count: (await readUint32(count.buffer, 1))[0],
        requiredCount: (await readUint32(requiredCount.buffer, 1))[0],
        overflow: (await readUint32(overflow.buffer, 1))[0],
        candidateOverflow: (await readUint32(candidateOverflow.buffer, 1))[0],
        coverageValidity: await readUint32(zoneValidity.buffer, ZONES.length),
        totals: await readFloat32(totals.buffer, ZONES.length),
        extensiveValidity: await readUint32(extensiveValidity.buffer, ZONES.length),
        means: await readFloat32(distributionMeans.buffer, ZONES.length),
        weights: await readFloat32(weights.buffer, ZONES.length),
        covered: await readFloat32(covered.buffer, ZONES.length),
        validArea: await readFloat32(validArea.buffer, ZONES.length),
        distributionValidity: await readUint32(distributionValidity.buffer, ZONES.length),
        status: await readUint32(distributionStatus.buffer, ZONES.length)
      });
    }
    return results;
  } finally {
    compiled.destroy();
    rig.destroy();
  }
}

function rectangleFraction([left, top, right, bottom]: Rectangle, column: number, row: number) {
  return (
    Math.max(0, Math.min(right, column + 1) - Math.max(left, column)) *
    Math.max(0, Math.min(bottom, row + 1) - Math.max(top, row))
  );
}

/** Independent rectangle intersections give the expected area and weighted value sum. */
function expectedZone(zone: (typeof ZONES)[number], withNodata: boolean) {
  let covered = 0;
  let validArea = 0;
  let total = 0;
  for (let row = 0; row < DOMAIN.height; row++) {
    for (let column = 0; column < DOMAIN.width; column++) {
      const fraction =
        rectangleFraction(zone.shell, column, row) -
        ('hole' in zone ? rectangleFraction(zone.hole, column, row) : 0);
      covered += fraction * CELL_AREA;
      const value = cellValue(column, row, withNodata);
      if (value === NODATA || !cellValidity(column, row, withNodata)) continue;
      validArea += fraction * CELL_AREA;
      total += value * fraction;
    }
  }
  return {covered, validArea, total, mean: total / (validArea / CELL_AREA)};
}

it('R6.4 composes holed and overlapping zones across disjoint raster cores', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const nodataFrames = [false, true];
  const wholeFrames = await runRasterPart(device, DOMAIN, nodataFrames);
  const tiles = [];
  for (const tile of TILES) tiles.push(await runRasterPart(device, tile, nodataFrames));
  for (const [frame, withNodata] of nodataFrames.entries()) {
    const whole = wholeFrames[frame];
    const parts = tiles.map(part => part[frame]);
    for (const part of [whole, ...parts]) {
      expect(part.count).toBe(part.requiredCount);
      expect([part.overflow, part.candidateOverflow]).toEqual([0, 0]);
      expect(part.coverageValidity).toEqual([1, 1]);
      expect(part.status.map(status => status & STATUS.INCOMPLETE_COVERAGE)).toEqual([0, 0]);
    }
    expect(parts.reduce((count, part) => count + part.count, 0)).toBe(whole.count);
    for (const [zoneIndex, zone] of ZONES.entries()) {
      const expected = expectedZone(zone, withNodata);
      expect(whole.covered[zoneIndex]).toBeCloseTo(expected.covered, 5);
      expect(whole.validArea[zoneIndex]).toBeCloseTo(expected.validArea, 5);
      expect(whole.totals[zoneIndex]).toBeCloseTo(expected.total, 4);
      expect(whole.means[zoneIndex]).toBeCloseTo(expected.mean, 5);
      expect([whole.extensiveValidity[zoneIndex], whole.distributionValidity[zoneIndex]]).toEqual([
        1, 1
      ]);
      for (const ordered of [parts, parts.slice().reverse()]) {
        const sum = (column: 'covered' | 'validArea' | 'totals' | 'weights') =>
          ordered.reduce((total, part) => total + part[column][zoneIndex], 0);
        const weightedValue = ordered.reduce(
          (total, part) =>
            total +
            (part.weights[zoneIndex] > 0 ? part.weights[zoneIndex] * part.means[zoneIndex] : 0),
          0
        );
        expect(sum('covered')).toBeCloseTo(whole.covered[zoneIndex], 5);
        expect(sum('validArea')).toBeCloseTo(whole.validArea[zoneIndex], 5);
        expect(sum('totals')).toBeCloseTo(whole.totals[zoneIndex], 4);
        expect(weightedValue / sum('weights')).toBeCloseTo(whole.means[zoneIndex], 5);
      }
    }
  }

  for (const loss of ['candidate', 'tuple'] as const) {
    const [whole] = await runRasterPart(device, DOMAIN, [true], loss);
    const [failedTile] = await runRasterPart(device, TILES[0], [true], loss);
    const parts = [failedTile, ...tiles.slice(1).map(part => part[1])];
    for (const ordered of [parts, parts.slice().reverse()]) {
      expect(Number(ordered.some(part => part.overflow !== 0))).toBe(whole.overflow);
      expect(Number(ordered.some(part => part.candidateOverflow !== 0))).toBe(
        whole.candidateOverflow
      );
      for (let zone = 0; zone < ZONES.length; zone++) {
        expect(
          ordered.reduce(
            (status, part) => status | (part.status[zone] & STATUS.INCOMPLETE_COVERAGE),
            0
          )
        ).toBe(whole.status[zone] & STATUS.INCOMPLETE_COVERAGE);
      }
    }
    for (const part of [whole, failedTile]) {
      expect([part.overflow, part.candidateOverflow]).toEqual(loss === 'tuple' ? [1, 0] : [0, 1]);
      expect(part.requiredCount).toBeGreaterThan(part.count);
      if (loss === 'candidate') {
        expect(part.requiredCount).toBe(0xffffffff);
        expect(part.coverageValidity).toEqual([0, 0]);
      }
      expect(part.status.map(status => status & STATUS.INCOMPLETE_COVERAGE)).toEqual([1, 1]);
      expect(part.extensiveValidity).toEqual([0, 0]);
      expect(part.distributionValidity).toEqual([0, 0]);
      for (const column of [part.covered, part.validArea, part.totals, part.means]) {
        expect(column).toEqual([NaN, NaN]);
      }
    }
  }
}, 120000);
