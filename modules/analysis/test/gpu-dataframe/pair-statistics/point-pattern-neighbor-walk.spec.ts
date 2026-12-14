// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createLegacyPointPatternIndicesForTesting,
  GPUPointPatternIndices
} from '../../../src/dataframe-analysis/pair-statistics/gpu-point-pattern-indices';
import {
  getGPUPointPatternIndicesParameterValues,
  GPU_CLARK_EVANS_LENGTH,
  GPU_POINT_PATTERN_INDICES_PARAMETER_LENGTH,
  GPU_QUADRAT_STATISTICS_LENGTH
} from '../../../src/dataframe-analysis/pair-statistics/point-pattern-indices-parameters';
import {requireTestDevice} from '../../utils/require-test-device';
import {createPairStatisticsHarness} from './pair-statistics-harness';
import {
  getPointPatternNeighborsByEnumeration,
  MISSING_NEIGHBOR,
  POINT_PATTERN_OVERFLOW_BOUNDS,
  POINT_PATTERN_OVERFLOW_POSITIONS,
  POINT_PATTERN_WALK_BOUNDS,
  POINT_PATTERN_WALK_MASK,
  POINT_PATTERN_WALK_POSITIONS
} from './point-pattern-neighbor-walk-reference';

const GRID_SIZE = [8, 4] as const;
const FLOAT_OUTPUTS = ['distances', 'clarkEvans', 'quadratAreas', 'quadratStatistics'] as const;

function getIndexBinding(graph: GPUCommandGraph, nodeId: string, name: string) {
  const binding = getWGSLKernelNodeRecord(graph, nodeId)?.bindings.find(
    candidate => candidate.name === name
  );
  if (!binding) throw new Error(`Missing ${name} binding on ${nodeId}`);
  return {name, view: binding.view, type: 'u32', access: 'read'} as const;
}

/** Instruments the emitted walk in the test graph. Neither counter exists in production WGSL. */
function countWalkVisits(graph: GPUCommandGraph, nodeId: string, visits: GraphDataView) {
  const nearest = getWGSLKernelNodeRecord(graph, nodeId);
  if (!nearest) throw new Error(`Missing nearest-neighbor kernel ${nodeId}`);
  const replacements = [
    ['let lattice = readLattice();', 'var visitedRings = 0u;\n  var visitedRows = 0u;'],
    ['ringIndex++) {', 'visitedRings += 1u;'],
    ['let rowBase = u32(cellRow) * lattice.columns;', 'visitedRows += 1u;'],
    [
      'ids[idsOffset + focus] = nearestId;',
      `visits[visitsOffset + 2u * focus] = visitedRings;
  visits[visitsOffset + 2u * focus + 1u] = visitedRows;`
    ]
  ];
  let body = nearest.body;
  for (const [anchor, addition] of replacements) {
    if (!body.includes(anchor)) throw new Error(`Missing visit counter location ${anchor}`);
    body = body.replace(anchor, `${anchor}\n  ${addition}`);
  }
  return createWGSLKernelNode(graph, {
    id: nodeId,
    operation: nearest.operation,
    variant: nearest.variant,
    declarations: nearest.declarations,
    invocationCount: nearest.invocationCount,
    workgroupSize: nearest.workgroupSize[0],
    bindings: [
      ...nearest.bindings,
      {name: 'visits', view: visits, type: 'u32', access: 'read_write'}
    ],
    body
  });
}

function createWalkHarness(
  device: Device,
  positions: Float32Array,
  mask: Uint32Array | undefined,
  options: {legacyIndex?: boolean; gridSize?: readonly [number, number]; countVisits?: boolean} = {}
) {
  const {legacyIndex, gridSize = GRID_SIZE, countVisits} = options;
  const rowCount = positions.length / 2;
  const offsetCount = gridSize[0] * gridSize[1] + 1;
  const indexLength = rowCount + offsetCount;
  const floatWordCount = rowCount + GPU_CLARK_EVANS_LENGTH + 4 + GPU_QUADRAT_STATISTICS_LENGTH;
  return createPairStatisticsHarness(device, {
    positions,
    mask,
    parameterLength: GPU_POINT_PATTERN_INDICES_PARAMETER_LENGTH,
    outputs: {
      ids: {format: 'uint32', length: rowCount},
      distances: {format: 'float32', length: rowCount},
      clarkEvans: {format: 'float32', length: GPU_CLARK_EVANS_LENGTH},
      quadratCounts: {format: 'uint32', length: 4},
      quadratAreas: {format: 'float32', length: 4},
      quadratStatistics: {format: 'float32', length: GPU_QUADRAT_STATISTICS_LENGTH},
      floatWords: {format: 'uint32', length: floatWordCount},
      visits: {format: 'uint32', length: 2 * rowCount},
      indexEvidence: {format: 'uint32', length: indexLength + (legacyIndex ? 0 : 2)}
    },
    createContributor: views => {
      const props = {
        positions: views.positions,
        mask: views.mask,
        parameters: views.parameters,
        gridSize,
        quadratGrid: [2, 2] as const,
        output: {
          nearestNeighborIds: views.outputs.ids as GraphDataView<'uint32'>,
          nearestNeighborDistances: views.outputs.distances as GraphDataView<'float32'>,
          clarkEvans: views.outputs.clarkEvans as GraphDataView<'float32'>,
          quadratCounts: views.outputs.quadratCounts as GraphDataView<'uint32'>,
          quadratAreas: views.outputs.quadratAreas as GraphDataView<'float32'>,
          quadratStatistics: views.outputs.quadratStatistics as GraphDataView<'float32'>
        }
      };
      const contributor = legacyIndex
        ? createLegacyPointPatternIndicesForTesting(props)
        : new GPUPointPatternIndices(props);
      return {
        getCommandNodes: graph => {
          recordWGSLKernelNodes(graph);
          const nodes = contributor.getCommandNodes(graph);
          const nearestId = `${contributor.id}-nearest`;
          const cellTotalId = `${contributor.id}-cell-total`;
          let nextWord = 0;
          const copyFloatWords = FLOAT_OUTPUTS.map(name => {
            const firstWord = nextWord;
            nextWord += views.outputs[name].length;
            return `if (index >= ${firstWord}u && index < ${nextWord}u) {
    words[wordsOffset + index] = ${name}[${name}Offset + index - ${firstWord}u];
  }`;
          }).join('\n  ');
          return [
            ...(countVisits
              ? nodes.map(node =>
                  node.id === nearestId
                    ? countWalkVisits(graph, nearestId, views.outputs.visits)
                    : node
                )
              : nodes),
            createWGSLKernelNode(graph, {
              id: 'observe-point-pattern-float-words',
              operation: 'PointPatternIndexTest',
              invocationCount: floatWordCount,
              bindings: [
                ...FLOAT_OUTPUTS.map(name => ({
                  name,
                  view: views.outputs[name],
                  type: 'u32' as const,
                  access: 'read' as const
                })),
                {name: 'words', view: views.outputs.floatWords, type: 'u32', access: 'read_write'}
              ],
              body: copyFloatWords
            }),
            createWGSLKernelNode(graph, {
              id: 'observe-point-pattern-index',
              operation: 'PointPatternIndexTest',
              invocationCount: indexLength,
              bindings: [
                getIndexBinding(graph, nearestId, 'sortedRows'),
                getIndexBinding(graph, nearestId, 'cellOffsets'),
                ...(legacyIndex
                  ? []
                  : [
                      getIndexBinding(graph, cellTotalId, 'gridCount'),
                      getIndexBinding(graph, cellTotalId, 'gridOverflow')
                    ]),
                {
                  name: 'evidence',
                  view: views.outputs.indexEvidence,
                  type: 'u32',
                  access: 'read_write'
                }
              ],
              body: `if (index < ${rowCount}u) {
    evidence[evidenceOffset + index] = sortedRows[sortedRowsOffset + index];
  } else {
    evidence[evidenceOffset + index] = cellOffsets[cellOffsetsOffset + index - ${rowCount}u];
  }
  ${
    legacyIndex
      ? ''
      : `if (index == 0u) {
    evidence[evidenceOffset + ${indexLength}u] = gridCount[gridCountOffset];
    evidence[evidenceOffset + ${indexLength + 1}u] = gridOverflow[gridOverflowOffset];
  }`
  }`
            })
          ];
        }
      };
    }
  });
}

type WalkResult = Awaited<ReturnType<ReturnType<typeof createWalkHarness>['run']>>;

function expectLegacyParity(actual: WalkResult, legacy: WalkResult, count: number) {
  expect(actual.ids).toEqual(legacy.ids);
  expect(actual.quadratCounts).toEqual(legacy.quadratCounts);
  expect(actual.floatWords).toEqual(legacy.floatWords);
  expect(actual.indexEvidence.slice(0, -2)).toEqual(legacy.indexEvidence);
  expect(actual.indexEvidence.slice(-3)).toEqual([count, count, 0]);
}

it('shared point-pattern traversal preserves row order, ties and statistics on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = POINT_PATTERN_WALK_POSITIONS;
  const mask = POINT_PATTERN_WALK_MASK;
  const bounds = POINT_PATTERN_WALK_BOUNDS;
  const rowCount = positions.length / 2;
  const oracle = getPointPatternNeighborsByEnumeration(positions, bounds, mask);
  const indexed = createWalkHarness(device, positions, mask);
  try {
    const legacy = createWalkHarness(device, positions, mask, {legacyIndex: true});
    try {
      const parameters = (indexCellSizeHint: number) =>
        getGPUPointPatternIndicesParameterValues({
          bounds,
          indexCellSizeHint,
          clarkEvansCorrection: 'none'
        });
      const invalid = parameters(2);
      invalid[4] = 0;
      const fine = {
        values: parameters(2),
        cells: [0, 0, 1, 4, 4, 14],
        order: [1, 2, 0, 4, 8, 5, 3, 6, 7]
      };
      const frames = [
        fine,
        {
          values: parameters(1e20),
          cells: [0, 0, 0, 0, 0, 0],
          order: [0, 1, 2, 4, 5, 8, 3, 6, 7]
        },
        {values: invalid, cells: [], order: [0, 1, 2, 3, 4, 5, 6, 7, 8]},
        fine
      ];
      for (const {values, cells, order} of frames) {
        const actual = await indexed.run(values);
        expectLegacyParity(actual, await legacy.run(values), cells.length);
        expect(actual.indexEvidence.slice(0, rowCount)).toEqual(order);
        expect(actual.indexEvidence.slice(rowCount, -2)).toEqual(
          Array.from(
            {length: GRID_SIZE[0] * GRID_SIZE[1] + 1},
            (_, cell) => cells.filter(key => key < cell).length
          )
        );
        expect(actual.clarkEvans[0]).toBe(cells.length);
        if (cells.length) {
          expect(actual.ids).toEqual(oracle.neighborIds);
          expect(actual.distances).toEqual(oracle.neighborDistances);
          expect(actual.quadratCounts).toEqual([3, 2, 0, 1]);
          expect(actual.clarkEvans[1]).toBeCloseTo(7 / 6, 6);
        } else {
          expect(actual.ids).toEqual(Array.from({length: rowCount}, () => MISSING_NEIGHBOR));
          expect(actual.distances.every(Number.isNaN)).toBe(true);
          expect(actual.quadratCounts).toEqual([0, 0, 0, 0]);
        }
      }
    } finally {
      legacy.destroy();
    }
  } finally {
    indexed.destroy();
  }
});

it('overflowing candidate distances retain the legacy missing-neighbor result', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = POINT_PATTERN_OVERFLOW_POSITIONS;
  const bounds = POINT_PATTERN_OVERFLOW_BOUNDS;
  const oracle = getPointPatternNeighborsByEnumeration(positions, bounds);
  const indexed = createWalkHarness(device, positions, undefined);
  try {
    const legacy = createWalkHarness(device, positions, undefined, {legacyIndex: true});
    try {
      const parameters = getGPUPointPatternIndicesParameterValues({
        // Collapse the lattice so the overflowing candidates reach the distance guard.
        bounds,
        indexCellSizeHint: 1e20,
        clarkEvansCorrection: 'none'
      });
      const actual = await indexed.run(parameters);
      expectLegacyParity(actual, await legacy.run(parameters), oracle.includedRows.length);
      expect(actual.ids).toEqual(oracle.neighborIds);
      oracle.neighborDistances.forEach((distance, row) => {
        if (Number.isNaN(distance)) {
          expect(actual.distances[row]).toBeNaN();
        } else {
          expect(Math.abs(actual.distances[row] - distance) / distance).toBeLessThan(1e-6);
        }
      });
      expect(actual.clarkEvans[1]).toBeNaN();
      const guarded = await indexed.run(
        getGPUPointPatternIndicesParameterValues({
          bounds: [bounds[0], -1, bounds[2], 1],
          indexCellSizeHint: 1e20,
          clarkEvansCorrection: 'guard',
          guardDistance: 0.5
        })
      );
      // The isolated row is on the boundary. The eligible focus rows have distances 1, 1
      // and the distance from 2e19 to 3e19. They still produce an observed mean.
      expect(guarded.clarkEvans[0]).toBe(5);
      expect(Math.abs(guarded.clarkEvans[1] / (1e19 / 3) - 1)).toBeLessThan(1e-6);
      const recovered = await indexed.run(
        getGPUPointPatternIndicesParameterValues({
          bounds: [-1, -1, 2, 1],
          indexCellSizeHint: 1e20,
          clarkEvansCorrection: 'none'
        })
      );
      expect(recovered.clarkEvans.slice(0, 2)).toEqual([2, 1]);
    } finally {
      legacy.destroy();
    }
  } finally {
    indexed.destroy();
  }
});

it('skips rows without ring cells when the side columns leave a thin grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // A small version of the long, single-column case. Neither point can prune before ring 63.
  const harness = createWalkHarness(device, Float32Array.of(0, 0, 0, 63), undefined, {
    gridSize: [1, 64],
    countVisits: true
  });
  try {
    const actual = await harness.run(
      getGPUPointPatternIndicesParameterValues({
        bounds: [0, 0, 1, 64],
        indexCellSizeHint: 1,
        clarkEvansCorrection: 'none'
      })
    );
    expect(actual.ids).toEqual([1, 0]);
    for (const distance of actual.distances) expect(distance).toBeCloseTo(63, 4);
    // One row per ring, in each direction. The old walk entered 2,080 rows per point.
    expect(actual.visits).toEqual([64, 64, 64, 64]);
  } finally {
    harness.destroy();
  }
});

it('prunes distant occupied rings once a close neighbor is known', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createWalkHarness(
    device,
    Float32Array.of(0, 0, 1, 0, 40, 0, 48, 0, 63, 0),
    undefined,
    {
      gridSize: [64, 1],
      countVisits: true
    }
  );
  try {
    const actual = await harness.run(
      getGPUPointPatternIndicesParameterValues({
        bounds: [0, 0, 63, 1],
        indexCellSizeHint: 2,
        clarkEvansCorrection: 'none'
      })
    );
    expect(actual.ids).toEqual([1, 0, 3, 2, 3]);
    [1, 1, 8, 8, 15].forEach((distance, row) => {
      expect(actual.distances[row]).toBeCloseTo(distance, 5);
    });
    // Row 0 has a neighbor in its own cell. Exhaustive traversal visits 32 rings.
    expect(actual.visits.slice(0, 2)).toEqual([1, 1]);
  } finally {
    harness.destroy();
  }
});

it('retains count and withholds measured Clark–Evans fields above the finite distance ceiling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createWalkHarness(device, Float32Array.of(0, 0, 1.8e19, 0), undefined);
  try {
    for (const clarkEvansCorrection of ['none', 'donnelly', 'guard'] as const) {
      const actual = await harness.run(
        getGPUPointPatternIndicesParameterValues({
          bounds: [-2, -1e-10, 2e19, 1e-10],
          indexCellSizeHint: 1e20,
          clarkEvansCorrection,
          guardDistance: 5e-11
        })
      );
      expect(actual.ids).toEqual([MISSING_NEIGHBOR, MISSING_NEIGHBOR]);
      expect(actual.distances.every(Number.isNaN)).toBe(true);
      const [count, observed, expected, ratio, standardError, zScore, pValue] = actual.clarkEvans;
      expect(count).toBe(2);
      for (const value of [observed, ratio, zScore, pValue]) expect(value).toBeNaN();
      expect(Number.isFinite(expected) && expected > 0).toBe(true);
      expect(Number.isFinite(standardError) && standardError > 0).toBe(true);
    }
  } finally {
    harness.destroy();
  }
});

it('rejects an overflowing diagonal sum while keeping large eligible diagonals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const component of [1.2e19, 1.25e19, 1.4e19]) {
    const positions = Float32Array.of(0, 0, component, component);
    const bounds = [0, 0, component, component] as const;
    const oracle = getPointPatternNeighborsByEnumeration(positions, bounds);
    const harness = createWalkHarness(device, positions, undefined);
    try {
      const actual = await harness.run(
        getGPUPointPatternIndicesParameterValues({
          bounds,
          indexCellSizeHint: 1e20,
          clarkEvansCorrection: 'none'
        })
      );
      // The squared sums are about 2.88e38, 3.125e38 and 3.92e38 respectively.
      expect(actual.ids).toEqual(
        component === 1.2e19 ? [1, 0] : [MISSING_NEIGHBOR, MISSING_NEIGHBOR]
      );
      expect(actual.ids).toEqual(oracle.neighborIds);
      if (component === 1.2e19) {
        expect(Math.abs(actual.distances[0] / oracle.neighborDistances[0] - 1)).toBeLessThan(1e-6);
      } else {
        expect(actual.distances.every(Number.isNaN)).toBe(true);
      }
    } finally {
      harness.destroy();
    }
  }
});
