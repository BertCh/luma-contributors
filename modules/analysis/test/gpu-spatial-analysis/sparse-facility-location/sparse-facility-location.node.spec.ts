// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  GPUSparseFacilityLocation,
  getGPUSparseFacilityLocationParameterValues,
  type GPUSparseFacilityLocationProps
} from '../../../src/gpu-spatial-analysis/sparse-facility-location/index';
import {
  FACILITY_CUTOFF_WGSL,
  FACILITY_DISTANCE_WGSL,
  getFacilityLatticeWGSL
} from '../../../src/gpu-spatial-analysis/sparse-facility-location/sparse-facility-grid';
import {FACILITY_SUM_PUBLICATION_WGSL} from '../../../src/gpu-spatial-analysis/sparse-facility-location/sparse-facility-exact-sum';
import {getFacilityScoreWGSL} from '../../../src/gpu-spatial-analysis/sparse-facility-location/sparse-facility-score';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {makeFacilityOutput} from './sparse-facility-output-fixture';
import {
  ALL_SERVED_MEDIAN_SCENE,
  buildCoverage,
  COVERAGE_PLANTED_SCENE,
  exactFacilitySolution,
  flattenCoverage,
  GRID_HALO_SCENE,
  IDENTICAL_COVERAGE_SCENE,
  localFacilitySolution,
  makeScene,
  MEDIAN_PLANTED_SCENE,
  measureFacilityGap,
  REACH_LOSS_SCENE,
  RESTART_SCENE,
  SWAP_TIE_SCENE,
  TIE_SCENE,
  TINY_DISTANCE_SCENE
} from './sparse-facility-reference';

function makeProps(candidateCount = 8, demandCount = 10, capacity = 40) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${name}-${serial++}`, format, length);
  const props: GPUSparseFacilityLocationProps = {
    id: 'sparse-facility-test',
    candidatePositions: view('candidates', 'float32x2', candidateCount),
    demandPositions: view('demands', 'float32x2', demandCount),
    demandWeights: view('weights', 'float32', demandCount),
    parameters: view('parameters', 'float32', 5),
    gridSize: [8, 4],
    objective: 'p-median',
    maximumFacilityCount: 3,
    maximumIterations: 2,
    output: makeFacilityOutput(view, candidateCount, demandCount, capacity)
  };
  return {device, graph, view, props};
}

describe('GPUSparseFacilityLocation construction', () => {
  it('names unsupported modes, contexts, formats, sizes, budgets and seed layouts', () => {
    const {device, props, view} = makeProps();
    const failures: [Partial<GPUSparseFacilityLocationProps>, RegExp][] = [
      [
        {objective: 'set-covering' as GPUSparseFacilityLocationProps['objective']},
        /objective must be maximum-coverage or p-median/
      ],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /does not support longitude-latitude coordinates/
      ],
      [
        {
          candidatePositions: view(
            'bad-candidates',
            'float32',
            8
          ) as unknown as GraphDataView<'float32x2'>
        },
        /candidatePositions must be packed.*float32x2/
      ],
      [
        {candidatePositions: view('empty-candidates', 'float32x2', 0)},
        /candidatePositions rows.*1.*1048576/
      ],
      [{demandPositions: view('empty-demand', 'float32x2', 0)}, /demandPositions rows.*1.*1048576/],
      [{demandWeights: view('short-weights', 'float32', 9)}, /demandWeights must have 10 rows/],
      [{parameters: view('short-parameters', 'float32', 4)}, /parameters must have 5 rows/],
      [{gridSize: [0, 4]}, /gridSize columns.*1.*1048576/],
      [{gridSize: [8, 0]}, /gridSize rows.*1.*1048576/],
      [{gridSize: [1025, 1024]}, /gridSize cells.*1048576/],
      [{maximumFacilityCount: 9}, /maximumFacilityCount.*1.*8/],
      [{maximumIterations: 1001}, /maximumIterations.*0.*1000/],
      [{startCount: 9}, /startCount.*1.*8/],
      [{startCount: 2}, /seed must be a one-row uint32 view/],
      [{startCount: 2, seed: view('wide-seed', 'uint32', 2)}, /seed must have 1 rows/],
      [
        {startCount: 8, seed: view('seed', 'uint32', 1), maximumIterations: 1000},
        /estimated command node count.*32768/
      ]
    ];
    try {
      for (const [change, message] of failures) {
        expect(() => new GPUSparseFacilityLocation({...props, ...change})).toThrow(
          new RegExp(`^sparse-facility-test ${message.source}`)
        );
      }
    } finally {
      device.destroy();
    }
  });

  it('names short outputs, invalid status destinations and aliases', () => {
    const {device, props, view} = makeProps();
    const {output} = props;
    const withCoverage = (change: Partial<typeof output.coverage>) => ({
      ...output,
      coverage: {...output.coverage, ...change}
    });
    const failures: [typeof output, RegExp][] = [
      [
        withCoverage({demandRows: view('empty-edges', 'uint32', 0)}),
        /output.coverage.demandRows capacity.*1.*16777216/
      ],
      [
        withCoverage({offsets: view('short-offsets', 'uint32', 8)}),
        /output.coverage.offsets must have 9 rows/
      ],
      [
        withCoverage({weights: view('short-edge-weights', 'float32', 39)}),
        /output.coverage.weights must have 40 rows/
      ],
      [
        withCoverage({distances: view('short-distances', 'float32', 39)}),
        /output.coverage.distances must have 40 rows/
      ],
      [
        {...output, selectedFacilities: view('short-selection', 'uint32', 7)},
        /output.selectedFacilities must have 8 rows/
      ],
      [
        {...output, assignments: view('short-assignment', 'uint32', 9)},
        /output.assignments must have 10 rows/
      ],
      [
        {...output, assignedCosts: view('short-costs', 'float32', 9)},
        /output.assignedCosts must have 10 rows/
      ],
      [
        {...output, objective: view('wide-objective', 'float32', 2)},
        /output.objective must have 1 rows/
      ],
      [
        {...output, coveredWeight: view('wide-weight', 'float32', 2)},
        /output.coveredWeight must have 1 rows/
      ],
      [
        {...output, status: {...output.status, complete: view('wide-status', 'uint32', 2)}},
        /output.status.complete must have 1 rows/
      ],
      [
        {
          ...output,
          status: Object.assign({...output.status}, {overflow: view('unwritten', 'uint32', 1)})
        },
        /output.status.overflow has no writer/
      ],
      [
        withCoverage({
          status: Object.assign(
            {...output.coverage.status},
            {converged: view('unwritten', 'uint32', 1)}
          )
        }),
        /output.coverage.status.converged has no writer/
      ],
      [
        {...output, assignedCosts: props.demandWeights},
        /outputs must not share buffers with inputs.*output.assignedCosts.*demandWeights/
      ],
      [
        {...output, coveredWeight: output.objective},
        /output.coveredWeight must use a distinct output buffer from output.objective/
      ]
    ];
    try {
      for (const [changedOutput, message] of failures) {
        expect(() => new GPUSparseFacilityLocation({...props, output: changedOutput})).toThrow(
          new RegExp(`^sparse-facility-test ${message.source}`)
        );
      }
    } finally {
      device.destroy();
    }
  });

  it('names missing or malformed nested output maps and grid tuples', () => {
    const {device, props} = makeProps();
    const {output} = props;
    const invalid: [Record<string, unknown>, string][] = [
      [{output: undefined}, 'output'],
      [{output: {...output, coverage: undefined}}, 'output.coverage'],
      [{output: {...output, coverage: []}}, 'output.coverage'],
      [{output: {...output, status: null}}, 'output.status'],
      [
        {output: {...output, coverage: {...output.coverage, status: undefined}}},
        'output.coverage.status'
      ],
      [{gridSize: undefined}, 'gridSize'],
      [{gridSize: [8]}, 'gridSize'],
      [{gridSize: [8, 4, 1]}, 'gridSize']
    ];
    try {
      for (const [change, path] of invalid) {
        expect(() => new GPUSparseFacilityLocation({...props, ...change})).toThrow(
          expect.objectContaining({
            name: 'AnalysisValidationError',
            contributor: 'sparse-facility-test',
            path
          })
        );
      }
    } finally {
      device.destroy();
    }
  });

  it('caps candidate pair scratch before declaring commands', () => {
    const {device, props} = makeProps(262145, 1, 2);
    try {
      expect(() => new GPUSparseFacilityLocation({...props, maximumFacilityCount: 64})).toThrow(
        /sparse-facility-test maximumFacilityCount \* candidatePositions rows.*16777216/
      );
    } finally {
      device.destroy();
    }
  });

  it('preflights ownership and low-device limits before a corrected same-ID retry', () => {
    const {device, graph, props} = makeProps(1, 100, 1);
    const foreign = makeProps(1, 100, 1);
    try {
      const small = {...props, maximumFacilityCount: 1, gridSize: [1, 1] as const};
      const foreignInput = new GPUSparseFacilityLocation({
        ...small,
        demandWeights: foreign.props.demandWeights
      });
      expect(() => foreignInput.getCommandNodes(graph)).toThrow(
        /^sparse-facility-test views must belong to the target graph/
      );
      Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 1024});
      const oversizedGrid = new GPUSparseFacilityLocation({...small, gridSize: [256, 1]});
      expect(() => oversizedGrid.getCommandNodes(graph)).toThrow(
        /^sparse-facility-test gridSize cells.*255/
      );
      // The previous neighbor planner needed 1,200 bytes for this exact workload.
      expect(() => graph.add(new GPUSparseFacilityLocation(small))).not.toThrow();
    } finally {
      device.destroy();
      foreign.device.destroy();
    }
  });

  it('packs float32 bounds and rejects collapsed spans and out-of-range cutoffs', () => {
    expect(
      getGPUSparseFacilityLocationParameterValues({
        bounds: [-1, -2, 3, 4],
        cutoffDistance: 5
      })
    ).toEqual(Float32Array.of(-1, -2, 3, 4, 5));
    expect(() =>
      getGPUSparseFacilityLocationParameterValues({
        bounds: [2 ** 28, 0, 2 ** 28 + 1, 1],
        cutoffDistance: 1
      })
    ).toThrow(/^GPUSparseFacilityLocation bounds must have finite float32 endpoints/);
    for (const bounds of [
      [0, 0, 2 ** -140, 1],
      [-(2 ** -127), 0, 2 ** -127, 1]
    ] as const) {
      expect(() =>
        getGPUSparseFacilityLocationParameterValues({bounds, cutoffDistance: 1})
      ).toThrow(
        /^GPUSparseFacilityLocation bounds must have finite float32 endpoints and finite float32 spans of at least 2\^-126/
      );
    }
    expect(
      getGPUSparseFacilityLocationParameterValues({
        bounds: [0, 0, 2 ** -126, 1],
        cutoffDistance: 1
      })[2]
    ).toBe(2 ** -126);
    for (const cutoffDistance of [0, 2 ** -64, 2 ** 40, Infinity, NaN]) {
      expect(() =>
        getGPUSparseFacilityLocationParameterValues({
          bounds: [0, 0, 1, 1],
          cutoffDistance
        })
      ).toThrow(/^GPUSparseFacilityLocation cutoffDistance must be from/);
    }
  });

  it.each([
    'maximum-coverage',
    'p-median'
  ] as const)('records %s WGSL with GPU-gated swaps and stable sparse indexing', objective => {
    const {device, graph, props, view} = makeProps();
    try {
      const producer = new GPUSparseFacilityLocation({
        ...props,
        objective,
        startCount: 2,
        seed: view('seed', 'uint32', 1)
      });
      const nodes = producer.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
      expect(new Set(nodes.map(node => node.id)).size).toBe(nodes.length);
      expect(
        nodes.filter(node => node.id.includes('-swap-') && Boolean(node.condition)).length
      ).toBeGreaterThan(0);
      const sources = getGPUCommandNodeKernelSources(nodes);
      expect(sources.some(({source}) => source.includes('upperBoundOffsets'))).toBe(true);
      expect(sources.some(({source}) => source.includes('atomicMin(&assignments'))).toBe(true);
      expect(nodes.some(node => node.id.endsWith('verify-changed-rows') && node.condition)).toBe(
        true
      );
      expect(sources.some(({source}) => source.includes('coverageEnd - coverageBegin'))).toBe(true);
      for (const axis of ['demand', 'facility']) {
        expect(
          nodes.some(({id}) => id.includes(`sort-by-${axis}-radix-`) && id.endsWith('-scatter'))
        ).toBe(true);
      }
      for (const {id, source} of sources) {
        expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
        expect(() => new WgslReflect(source), id).not.toThrow();
      }
    } finally {
      device.destroy();
    }
  });

  it('snapshots nested output ports and bounds graph size for 10,000 candidates and demands', () => {
    const {device, graph, props, view} = makeProps(10_000, 10_000, 12_000);
    try {
      props.maximumFacilityCount = 2;
      props.gridSize = [10_000, 1];
      const producer = new GPUSparseFacilityLocation(props);
      const capturedDistances = props.output.coverage.distances;
      props.maximumIterations = 7;
      props.output.coverage.distances = view('replacement', 'float32', 12_000);
      expect(producer.props.output.coverage.distances).toBe(capturedDistances);
      expect(producer.maximumIterations).toBe(2);
      const nodes = producer.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
      const sources = getGPUCommandNodeKernelSources(nodes);
      for (const suffix of [
        'long-row-tiles',
        'score-pairs',
        'removal-scores',
        'removal-scores-combine',
        'verify-changed-rows',
        'verify-changed-rows-combine',
        'exact-score',
        'exact-score-combine'
      ]) {
        const kernel = sources.find(({id}) => id.endsWith(suffix));
        expect(kernel, suffix).toBeDefined();
        expect(() => new WgslReflect(kernel!.source), suffix).not.toThrow();
      }
      for (const suffix of ['count-edges', 'emit-edges']) {
        const source = sources.find(({id}) => id.endsWith(suffix))!.source;
        expect(source).toMatch(
          /canReachFacilityBounds\(candidate, lattice.minimum, lattice.maximum, lattice.cutoff\)\) \{\s+let column = getCellColumn/
        );
      }
      expect(producer.estimatedCommandNodeCount).toBeLessThan(400);
    } finally {
      device.destroy();
    }
  });
});

describe('independent small facility-location oracles', () => {
  it('builds inclusive weighted CSR, leaves demand uncovered and fills exactly k on a tie', () => {
    const csr = flattenCoverage(buildCoverage(TIE_SCENE), TIE_SCENE.weights);
    expect(csr).toEqual({
      offsets: [0, 1, 2, 2],
      demandRows: [0, 0],
      distances: [1, 1],
      edgeWeights: [5, 5]
    });
    expect(localFacilitySolution(TIE_SCENE, 'maximum-coverage', 4)).toMatchObject({
      selected: [0, 1],
      assignments: [0, 0xffffffff],
      assignedCosts: [1, Infinity],
      coveredWeight: 5,
      objective: 5,
      iterationCount: 0,
      converged: true
    });
  });

  it('applies a genuine improving coverage swap and records the exact gap with and without it', () => {
    const exact = exactFacilitySolution(COVERAGE_PLANTED_SCENE, 'maximum-coverage');
    const greedy = localFacilitySolution(COVERAGE_PLANTED_SCENE, 'maximum-coverage', 0);
    const local = localFacilitySolution(COVERAGE_PLANTED_SCENE, 'maximum-coverage', 4);
    expect(greedy).toMatchObject({selected: [2, 3, 6], objective: 37, iterationLimitReached: true});
    expect(local).toMatchObject({
      selected: [1, 3, 6],
      objective: 41,
      iterationCount: 1,
      converged: true
    });
    expect(
      measureFacilityGap(COVERAGE_PLANTED_SCENE, 'maximum-coverage', greedy.selected, exact)
        .coveredWeightGap
    ).toBe(4);
    expect(
      measureFacilityGap(COVERAGE_PLANTED_SCENE, 'maximum-coverage', local.selected, exact)
        .coveredWeightGap
    ).toBe(0);
  });

  it('improves weighted distance while preserving reached weight and measures the exact gap', () => {
    const exact = exactFacilitySolution(MEDIAN_PLANTED_SCENE, 'p-median');
    const greedy = localFacilitySolution(MEDIAN_PLANTED_SCENE, 'p-median', 0);
    const local = localFacilitySolution(MEDIAN_PLANTED_SCENE, 'p-median', 4);
    expect(greedy).toMatchObject({selected: [0, 3, 7], objective: 84, coveredWeight: 27});
    expect(local).toMatchObject({
      selected: [0, 2, 7],
      objective: 78,
      coveredWeight: 27,
      iterationCount: 1
    });
    expect(measureFacilityGap(MEDIAN_PLANTED_SCENE, 'p-median', greedy.selected, exact)).toEqual({
      coveredWeightGap: 0,
      weightedDistanceGap: 6
    });
    expect(measureFacilityGap(MEDIAN_PLANTED_SCENE, 'p-median', local.selected, exact)).toEqual({
      coveredWeightGap: 0,
      weightedDistanceGap: 0
    });
  });

  it('breaks a swap tie by lower removal before lower addition and publishes the budget exit', () => {
    expect(localFacilitySolution(SWAP_TIE_SCENE, 'maximum-coverage', 0).selected).toEqual([
      1, 2, 5
    ]);
    expect(localFacilitySolution(SWAP_TIE_SCENE, 'maximum-coverage', 1)).toMatchObject({
      selected: [2, 3, 5],
      objective: 26,
      iterationCount: 1,
      converged: false,
      iterationLimitReached: true
    });
  });

  it('uses a seeded first pick to escape a no-improvement baseline and closes a gap of three', () => {
    const exact = exactFacilitySolution(RESTART_SCENE, 'maximum-coverage');
    const baseline = localFacilitySolution(RESTART_SCENE, 'maximum-coverage', 4);
    const restarted = localFacilitySolution(RESTART_SCENE, 'maximum-coverage', 4, 2, 3);
    expect(baseline).toMatchObject({selected: [2, 5, 6], objective: 28, iterationCount: 0});
    expect(restarted).toMatchObject({selected: [0, 3, 6], objective: 31});
    expect(
      measureFacilityGap(RESTART_SCENE, 'maximum-coverage', baseline.selected, exact)
        .coveredWeightGap
    ).toBe(3);
    expect(
      measureFacilityGap(RESTART_SCENE, 'maximum-coverage', restarted.selected, exact)
        .coveredWeightGap
    ).toBe(0);
  });

  it('preserves served weight before considering the cutoff p-median cost', () => {
    expect(localFacilitySolution(REACH_LOSS_SCENE, 'p-median', 4)).toMatchObject({
      selected: [0],
      coveredWeight: 1,
      objective: 1,
      iterationCount: 0,
      converged: true
    });
  });

  it('applies no swap between identical weighted coverage lists', () => {
    expect(localFacilitySolution(IDENTICAL_COVERAGE_SCENE, 'maximum-coverage', 4)).toMatchObject({
      selected: [0],
      coveredWeight: 2 ** 24 + 93,
      iterationCount: 0,
      converged: true,
      iterationLimitReached: false
    });
  });

  it('hand-checks the in-cutoff edge across the rounded grid boundary and the tiny nonzero cost', () => {
    expect(Math.fround(GRID_HALO_SCENE.candidates[0] + 524288)).toBe(524287.96875);
    expect(Math.fround(GRID_HALO_SCENE.demands[0] + 524288)).toBe(524289);
    expect(buildCoverage(GRID_HALO_SCENE)).toEqual([[{demand: 0, distance: 0.98828125}]]);
    expect(buildCoverage(TINY_DISTANCE_SCENE)).toEqual([
      [{demand: 0, distance: 2 ** -80}],
      [{demand: 0, distance: 0}]
    ]);
    expect(exactFacilitySolution(TINY_DISTANCE_SCENE, 'p-median').selected).toEqual([1]);
  });

  it('measures the selected facility even when the published weight rounds to the optimum', () => {
    const unit = 2 ** -23;
    const suboptimal = makeScene([0, 10], [0, 0, 10], [1, 1 - unit / 2, 2], 1, 1);
    expect(Math.fround(2 - unit / 2)).toBe(2);
    expect(measureFacilityGap(suboptimal, 'maximum-coverage', [0])).toEqual({
      coveredWeightGap: unit / 2,
      weightedDistanceGap: undefined
    });
    const optimal = makeScene([0, 10], [0, 1, 10], [1, 1 + unit, 2], 1, 1);
    expect(Math.fround(2 + unit)).toBe(2);
    expect(measureFacilityGap(optimal, 'p-median', [0])).toEqual({
      coveredWeightGap: 0,
      weightedDistanceGap: 0
    });
  });

  it('matches hand-computed classical weighted p-median with every demand served', () => {
    const result = localFacilitySolution(ALL_SERVED_MEDIAN_SCENE, 'p-median', 4);
    expect(result).toMatchObject({
      selected: [1],
      coveredWeight: 4,
      objective: 12,
      assignments: [1, 1, 1],
      assignedCosts: [4, 1, 6]
    });
    expect(measureFacilityGap(ALL_SERVED_MEDIAN_SCENE, 'p-median', result.selected)).toEqual({
      coveredWeightGap: 0,
      weightedDistanceGap: 0
    });
  });
});

it('executes the WGSL score arithmetic across cancellation, exact equality and the full weight range', () => {
  const input = Float32Array.of(2 ** 39, 2 ** -80, 1, 2 ** 24, 3);
  const result = new Int32Array(5);
  const shader = `
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read_write> results: array<i32>;
${getFacilityScoreWGSL(true)}
@compute @workgroup_size(1)
fn main() {
  var zero: FacilityScore;
  let unreachable = getUnreachableCost();
  let demotion = accumulateFacilityChange(zero, inputs[2], unreachable, inputs[2]);
  results[0] = compareFacilityScore(demotion, zero);
  let equalWeightBetterCost = accumulateFacilityChange(zero, inputs[1], 0.0, inputs[2]);
  results[1] = compareFacilityScore(equalWeightBetterCost, zero);

  var removals: FacilityScore;
  var additions: FacilityScore;
  removals = accumulateFacilityChange(removals, inputs[2], unreachable, inputs[3]);
  for (var repeat = 0u; repeat < 31u; repeat++) {
    removals = accumulateFacilityChange(removals, inputs[2], unreachable, inputs[4]);
    additions = accumulateFacilityChange(additions, unreachable, inputs[2], inputs[4]);
  }
  additions = accumulateFacilityChange(additions, unreachable, inputs[2], inputs[3]);
  results[2] = compareFacilityScore(addFacilityScore(removals, additions), zero);

  let large = encodeFacilityMagnitude(inputs[0]);
  let tiny = encodeFacilityMagnitude(inputs[1]);
  var empty: FacilitySum;
  results[3] = compareFacilitySum(subtractFacilitySum(addFacilitySum(large, tiny), large), empty);
  results[4] = compareFacilitySum(subtractFacilitySum(subtractFacilitySum(large, tiny), large), empty);
}`;
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups('main', 1, {
    0: {0: input, 1: result}
  });
  expect(Array.from(result)).toEqual([-1, 1, 0, 1, -1]);
});

it('executes the WGSL cell rounding and scaled distance on the two precision regressions', () => {
  const parameters = Float32Array.of(-524288, -1, 524288, 1, 0.99);
  const coordinates = Float32Array.of(
    GRID_HALO_SCENE.candidates[0],
    GRID_HALO_SCENE.demands[0],
    2 ** -80
  );
  const result = new Float32Array(5);
  // WgslExec cannot lay out booleans inside the local Lattice struct. Exercise the actual
  // scalar cell and distance helpers here. The headless spec covers the complete lattice.
  const shader = `
@group(0) @binding(0) var<storage, read> parameters: array<f32>;
@group(0) @binding(1) var<storage, read> coordinates: array<f32>;
@group(0) @binding(2) var<storage, read_write> results: array<f32>;
const parametersOffset: u32 = 0u;
${getFacilityLatticeWGSL([1048576, 1])}
${FACILITY_DISTANCE_WGSL}
@compute @workgroup_size(1)
fn main() {
  let lower = parameters[0];
  let upper = parameters[2];
  let width = 2.0 * parameters[4];
  let candidateColumn = getFacilityCell(coordinates[0], lower, upper, width, COLUMNS);
  let demandColumn = getFacilityCell(coordinates[1], lower, upper, width, COLUMNS);
  let normalized = getGridCellUnitCoordinate(demandColumn, COLUMNS);
  results[0] = f32(candidateColumn);
  results[1] = f32(demandColumn);
  results[2] = floor(normalized * f32(COLUMNS));
  results[3] = getFacilityDistance(vec2f(coordinates[0], 0.0), vec2f(coordinates[1], 0.0));
  results[4] = getFacilityDistance(vec2f(0.0), vec2f(coordinates[2], 0.0));
}`;
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups('main', 1, {
    0: {0: parameters, 1: coordinates, 2: result}
  });
  expect(result[0]).toBeGreaterThan(200_000);
  expect(Math.abs(result[0] - result[1])).toBeLessThanOrEqual(2);
  expect(result[2]).toBe(result[1]);
  expect(result[3]).toBe(0.98828125);
  expect(result[4]).toBe(2 ** -80);
});

it('compares exact greedy gains and rounds the winning magnitude only once', () => {
  const unit = 2 ** -23;
  const input = Float32Array.of(1 + unit, 1.5 + 3 * unit, 1.5 + 2 * unit, 1.5, 2 ** -80);
  const comparisons = new Int32Array(3);
  const totals = new Float32Array(5);
  const shader = `
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read_write> comparisons: array<i32>;
@group(0) @binding(2) var<storage, read_write> totals: array<f32>;
${getFacilityScoreWGSL(true)}
${FACILITY_SUM_PUBLICATION_WGSL}
@compute @workgroup_size(1)
fn main() {
  var zero: FacilityScore;
  let missing = getUnreachableCost();
  let baseline = accumulateFacilityChange(zero, missing, 0.0, 2.0);
  let one = accumulateFacilityChange(zero, missing, 0.0, 1.0);
  let nearTie = accumulateFacilityChange(one, missing, 0.0, inputs[0]);
  comparisons[0] = compareFacilityScore(nearTie, baseline);
  let farther = accumulateFacilityChange(zero, missing, inputs[1], inputs[3]);
  let closer = accumulateFacilityChange(zero, missing, inputs[2], inputs[3]);
  comparisons[1] = compareFacilityScore(closer, farther);
  let move = accumulateFacilityChange(zero, inputs[1], inputs[2], inputs[3]);
  comparisons[2] = compareFacilityScore(move, zero);
  var ordered = one;
  var reordered: FacilityScore;
  for (var row = 0u; row < 4u; row++) {
    ordered = accumulateFacilityChange(ordered, missing, 0.0, inputs[0]);
    reordered = accumulateFacilityChange(reordered, missing, 0.0, inputs[0]);
  }
  reordered = addFacilityScore(reordered, one);
  totals[0] = bitcast<f32>(roundFacilityMagnitude(ordered.reach));
  totals[1] = bitcast<f32>(roundFacilityMagnitude(reordered.reach));
  totals[2] = bitcast<f32>(roundFacilityMagnitude(nearTie.reach));
  totals[3] = bitcast<f32>(roundFacilityMagnitude(encodeFacilityProduct(inputs[2], inputs[3])));
  totals[4] = bitcast<f32>(roundFacilityMagnitude(encodeFacilityProduct(inputs[4], inputs[4])));
}`;
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups('main', 1, {
    0: {0: input, 1: comparisons, 2: totals}
  });
  expect(Math.fround(input[1] * input[3])).toBe(Math.fround(input[2] * input[3]));
  expect(Array.from(comparisons)).toEqual([1, 1, 1]);
  expect(Array.from(totals)).toEqual([
    5 + 4 * unit,
    5 + 4 * unit,
    2,
    Math.fround(input[2] * input[3]),
    0
  ]);
});

it('includes the exact cutoff, excludes rounded-to-cutoff misses and prunes unreachable outside sites', () => {
  const input = Float32Array.of(13, 84, 85, 2 ** -18, 2 ** -63);
  const result = new Uint32Array(6);
  const shader = `
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read_write> results: array<u32>;
${FACILITY_CUTOFF_WGSL}
@compute @workgroup_size(1)
fn main() {
  let origin = vec2f(0.0);
  let cutoff = inputs[2];
  let boundary = vec2f(inputs[0], inputs[1]);
  results[0] = u32(isWithinFacilityCutoff(origin, boundary, cutoff));
  results[1] = u32(isWithinFacilityCutoff(vec2f(-inputs[3], 0.0), vec2f(cutoff, 0.0), cutoff));
  results[2] = u32(isWithinFacilityCutoff(origin, vec2f(cutoff, inputs[3]), cutoff));
  results[3] = u32(canReachFacilityBounds(vec2f(-cutoff, 0.0), origin, vec2f(1.0), cutoff));
  results[4] = u32(canReachFacilityBounds(vec2f(-cutoff, -cutoff), origin, vec2f(1.0), cutoff));
  results[5] = u32(isWithinFacilityCutoff(origin, vec2f(inputs[4] * 0.75), inputs[4]));
}`;
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups('main', 1, {
    0: {0: input, 1: result}
  });
  expect(Array.from(result)).toEqual([1, 0, 0, 1, 0, 0]);
});
