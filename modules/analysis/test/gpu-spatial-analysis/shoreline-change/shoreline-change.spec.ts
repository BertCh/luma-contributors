// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  addShorelineChangeRecipe,
  getGPUShorelineChangeParameterValues
} from '../../../src/gpu-spatial-analysis/shoreline-change/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  DSAS_STYLE_SHORES,
  EAST_FACING_OVERLAP,
  EXTREME_REGRESSION_SHORES,
  OBLIQUE_CROSSING,
  PUBLISHED_DSAS_SHORES,
  referenceShorelineChange,
  REPEATED_BASELINE_SHORES,
  TRANSLATING_SHORES,
  TWO_DATE_SHORES,
  type ShorelineScenario
} from './shoreline-change-oracle';

type Format = 'uint32' | 'float32' | 'float32x2' | 'float32x4';
const COMPONENTS: Record<Format, number> = {uint32: 1, float32: 1, float32x2: 2, float32x4: 4};

type Capacities = {
  pairCapacity?: number;
  baselineLeafCapacity?: number;
  baselineCandidateCapacity?: number;
};

function createFixture(device: Device, scenario: ShorelineScenario, capacities: Capacities = {}) {
  const buffers: Buffer[] = [];
  try {
    return buildFixture(device, scenario, capacities, buffers);
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

function buildFixture(
  device: Device,
  scenario: ShorelineScenario,
  {pairCapacity = 64, baselineLeafCapacity, baselineCandidateCapacity = 64}: Capacities,
  buffers: Buffer[]
) {
  const graph = new GPUCommandGraph(device, {id: 'shoreline-change-test'});
  function input<ViewFormat extends Format>(
    id: string,
    format: ViewFormat,
    data: Float32Array | Uint32Array
  ) {
    const buffer = createInputBuffer(device, data);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format)};
  }
  function output<ViewFormat extends Format>(id: string, format: ViewFormat, count: number) {
    const buffer = createOutputBuffer(device, count * COMPONENTS[format]);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format)};
  }
  function packLines(id: string, lines: ShorelineScenario['baseline']) {
    const lineOffsets = [0];
    const positions: number[] = [];
    for (const line of lines) {
      for (const point of line) positions.push(...point);
      lineOffsets.push(positions.length / 2);
    }
    return {
      positions: input(`${id}-positions`, 'float32x2', new Float32Array(positions)).view,
      lineOffsets: input(`${id}-offsets`, 'uint32', new Uint32Array(lineOffsets)).view
    };
  }

  const transectCount = scenario.transectIds.length;
  const crossingCount = transectCount * scenario.years.length;
  const baseline = packLines('baseline', scenario.baseline);
  const shorelines = packLines('shorelines', scenario.shorelines.flat());
  const featureOffsets = [0];
  for (const shoreline of scenario.shorelines) {
    featureOffsets.push(featureOffsets[featureOffsets.length - 1] + shoreline.length);
  }
  const groups = scenario.shorelines.every(parts => parts.length === 1)
    ? undefined
    : input('shoreline-features', 'uint32', new Uint32Array(featureOffsets)).view;
  const radius = input('radius', 'float32', new Float32Array([scenario.radius]));
  const parameters = input('parameters', 'float32', getGPUShorelineChangeParameterValues(scenario));
  const queryPositions = input(
    'query-positions',
    'float32x2',
    new Float32Array(scenario.queryPositions.flat())
  );
  const transectIds = input('transect-ids', 'uint32', new Uint32Array(scenario.transectIds));
  const dates = input(
    'dates',
    'float32',
    Float32Array.from(scenario.years, year => year * 31_557_600)
  );
  const positionalUncertainty = input(
    'positional-uncertainty',
    'float32',
    new Float32Array(scenario.positionalUncertainty)
  );
  const positions = output('transect-positions', 'float32x2', transectCount * 2);
  const lineOffsets = output('transect-offsets', 'uint32', transectCount + 1);
  const transectValidity = output('transect-validity', 'uint32', transectCount);
  const distances = output('distances', 'float32', crossingCount);
  const validity = output('validity', 'uint32', crossingCount);
  const endpointRate = output('endpoint-rate', 'float32x4', transectCount);
  const regressionRate = output('regression-rate', 'float32x4', transectCount);
  const validCount = output('valid-count', 'uint32', transectCount);
  const complete = output('complete', 'uint32', 1);
  const requiredCandidateCount = output('required-candidate-count', 'uint32', 1);
  const diagnostics = output('stage-diagnostics', 'uint32', 3);

  const result = addShorelineChangeRecipe(graph, {
    baseline,
    shorelines: {...shorelines, featureOffsets: groups},
    queryPositions: queryPositions.view,
    transectIds: transectIds.view,
    radius: radius.view,
    baselineLeafCapacity,
    baselineCandidateCapacity,
    pairCapacity,
    parameters: parameters.view,
    dates: dates.view,
    positionalUncertainty: positionalUncertainty.view,
    temporalContext: {
      unit: 'second',
      encoding: 'float32-relative',
      epoch: 0n,
      axis: {kind: 'irregular'}
    },
    output: {
      transects: {
        positions: positions.view,
        lineOffsets: lineOffsets.view,
        validity: transectValidity.view
      },
      distances: distances.view,
      validity: validity.view,
      endpointRate: endpointRate.view,
      regressionRate: regressionRate.view,
      validCount: validCount.view,
      status: {complete: complete.view, requiredCandidateCount: requiredCandidateCount.view}
    }
  });
  const getStage = (name: string) =>
    result.status.stages.find(stage => stage.stage === name)!.status;
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'read-stage-diagnostics',
      operation: 'ShorelineChangeTest',
      bindings: [
        {
          name: 'baselineOverflow',
          type: 'u32',
          access: 'read',
          view: getStage('baseline-referencing').candidateOverflow!
        },
        {
          name: 'intersectionOverflow',
          type: 'u32',
          access: 'read',
          view: getStage('shoreline-intersection').overflow!
        },
        {
          name: 'unresolvedCoordinates',
          type: 'u32',
          access: 'read',
          view: getStage('crossing-selection').unresolvedCount!
        },
        {name: 'diagnostics', type: 'u32', access: 'read_write', view: diagnostics.view}
      ],
      invocationCount: 1,
      body: /* wgsl */ `
diagnostics[diagnosticsOffset] = baselineOverflow[baselineOverflowOffset];
diagnostics[diagnosticsOffset + 1u] = intersectionOverflow[intersectionOverflowOffset];
diagnostics[diagnosticsOffset + 2u] = unresolvedCoordinates[unresolvedCoordinatesOffset];
`
    })
  );
  const compiled = graph.compile();
  return {
    result,
    dates,
    transectIds,
    radius,
    parameters,
    positionalUncertainty,
    async run() {
      submitGraph(device, compiled);
      return {
        positions: await readFloat32(positions.buffer),
        lineOffsets: await readUint32(lineOffsets.buffer),
        transectValidity: await readUint32(transectValidity.buffer),
        distances: await readFloat32(distances.buffer),
        validity: await readUint32(validity.buffer),
        endpointRate: await readFloat32(endpointRate.buffer),
        regressionRate: await readFloat32(regressionRate.buffer),
        validCount: await readUint32(validCount.buffer),
        complete: await readUint32(complete.buffer),
        requiredCandidateCount: await readUint32(requiredCandidateCount.buffer),
        diagnostics: await readUint32(diagnostics.buffer)
      };
    },
    destroy() {
      compiled.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function expectFloats(actual: number[], expected: number[], tolerance: number): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index], `lane ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `lane ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `lane ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

function compareResult(
  actual: Awaited<ReturnType<ReturnType<typeof createFixture>['run']>>,
  scenario: ShorelineScenario
) {
  const expected = referenceShorelineChange(scenario);
  expect(actual.complete).toEqual([1]);
  expect(actual.diagnostics).toEqual([0, 0, 0]);
  expect(actual.lineOffsets).toEqual(
    Array.from({length: expected.length + 1}, (_, row) => 2 * row)
  );
  expect(actual.transectValidity).toEqual(expected.map(row => row.transectValidity));
  expect(actual.validity).toEqual(expected.flatMap(row => row.validity));
  expect(actual.validCount).toEqual(expected.map(row => row.validCount));
  expectFloats(
    actual.positions,
    expected.flatMap(row => row.positions),
    2e-5
  );
  expectFloats(
    actual.distances,
    expected.flatMap(row => row.distances),
    2e-5
  );
  expectFloats(
    actual.endpointRate,
    expected.flatMap(row => row.endpointRate),
    3e-5
  );
  expectFloats(
    actual.regressionRate,
    expected.flatMap(row => row.regressionRate),
    3e-5
  );
}

it.each([
  {name: 'translating multipart lines and a missing transect', scenario: TRANSLATING_SHORES},
  {name: 'the DSAS-style fit with nonzero residuals', scenario: DSAS_STYLE_SHORES},
  {name: 'repeated and nonfinite baseline vertices', scenario: REPEATED_BASELINE_SHORES}
])('matches the binary64 reference for $name', async ({scenario}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, scenario);
  try {
    expect(fixture.result.outputs.transects.sourceIds).toBe(fixture.transectIds.view);
    expect(fixture.result.outputs.dates).toBe(fixture.dates.view);
    compareResult(await fixture.run(), scenario);
  } finally {
    fixture.destroy();
  }
});

it('clears results when parameters fail and recomputes intervals without rebuilding the graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, DSAS_STYLE_SHORES);
  try {
    compareResult(await fixture.run(), DSAS_STYLE_SHORES);
    fixture.radius.buffer.write(new Float32Array([-1]));
    const rejected = await fixture.run();
    expect(rejected.complete).toEqual([0]);
    expect(rejected.validity).toEqual([0, 0, 0, 0]);
    expect(rejected.validCount).toEqual([0]);
    expectFloats(rejected.distances, [NaN, NaN, NaN, NaN], 0);
    expectFloats(rejected.endpointRate, [NaN, NaN, NaN, NaN], 0);
    expectFloats(rejected.regressionRate, [NaN, NaN, NaN, NaN], 0);

    fixture.radius.buffer.write(new Float32Array([DSAS_STYLE_SHORES.radius]));
    const changed = {
      ...DSAS_STYLE_SHORES,
      confidenceLevel: 0.9,
      positionalUncertainty: [NaN, 3, 10, 7]
    };
    fixture.parameters.buffer.write(getGPUShorelineChangeParameterValues(changed));
    fixture.positionalUncertainty.buffer.write(new Float32Array(changed.positionalUncertainty));
    compareResult(await fixture.run(), changed);

    const twoDates = {...changed, years: [6, 0, NaN, NaN]};
    fixture.dates.buffer.write(Float32Array.from(twoDates.years, year => year * 31_557_600));
    compareResult(await fixture.run(), twoDates);

    const tiedDates = {...DSAS_STYLE_SHORES, confidenceLevel: 0.9, years: [6, 0, 6, NaN]};
    fixture.dates.buffer.write(Float32Array.from(tiedDates.years, year => year * 31_557_600));
    fixture.positionalUncertainty.buffer.write(new Float32Array(tiedDates.positionalUncertainty));
    compareResult(await fixture.run(), tiedDates);
  } finally {
    fixture.destroy();
  }
});

type FixtureResult = Awaited<ReturnType<ReturnType<typeof createFixture>['run']>>;

function expectWithheld(actual: FixtureResult) {
  expect(actual.complete).toEqual([0]);
  expect(actual.validity.every(value => value === 0)).toBe(true);
  expect(actual.validCount.every(value => value === 0)).toBe(true);
  expect(actual.distances.every(Number.isNaN)).toBe(true);
  expect(actual.endpointRate.every(Number.isNaN)).toBe(true);
  expect(actual.regressionRate.every(Number.isNaN)).toBe(true);
}

const twoStations: ShorelineScenario = {
  ...DSAS_STYLE_SHORES,
  queryPositions: [
    [4, 0],
    [6, 0]
  ],
  transectIds: [165, 166]
};

it.each([
  {
    name: 'baseline candidate list',
    scenario: twoStations,
    capacities: {baselineCandidateCapacity: 1},
    diagnostics: [1, 0, 0],
    requiredCandidateCount: 2
  },
  {
    name: 'baseline BVH leaves',
    scenario: TRANSLATING_SHORES,
    capacities: {baselineLeafCapacity: 2},
    diagnostics: [1, 0, 0],
    requiredCandidateCount: undefined
  },
  {
    name: 'intersection pairs',
    scenario: DSAS_STYLE_SHORES,
    capacities: {pairCapacity: 1},
    diagnostics: [0, 1, 0],
    requiredCandidateCount: 1
  }
])('isolates capacity loss in $name and recovers with a larger budget', async testCase => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, testCase.scenario, testCase.capacities);
  try {
    const actual = await fixture.run();
    expectWithheld(actual);
    expect(actual.diagnostics).toEqual(testCase.diagnostics);
    if (testCase.requiredCandidateCount !== undefined) {
      expect(actual.requiredCandidateCount).toEqual([testCase.requiredCandidateCount]);
    }
  } finally {
    fixture.destroy();
  }
  const control = createFixture(device, testCase.scenario);
  try {
    compareResult(await control.run(), testCase.scenario);
  } finally {
    control.destroy();
  }
});

it('withholds the ill-conditioned proper crossing with a binary64 distance of 5/3', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, OBLIQUE_CROSSING);
  try {
    expect(referenceShorelineChange(OBLIQUE_CROSSING)[0].distances[0]).toBeCloseTo(5 / 3, 9);
    const actual = await fixture.run();
    expectFloats(actual.positions, [0, 0, 3, 4], 1e-6);
    expectWithheld(actual);
    expect(actual.diagnostics).toEqual([0, 0, 1]);
  } finally {
    fixture.destroy();
  }
});

it('selects the high-coordinate end of an east-facing collinear overlap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, EAST_FACING_OVERLAP);
  try {
    const actual = await fixture.run();
    compareResult(actual, EAST_FACING_OVERLAP);
    expect(actual.distances).toEqual([2]);
  } finally {
    fixture.destroy();
  }
});

it('retains EPR and withholds LRR when replay leaves two dated observations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, TWO_DATE_SHORES);
  try {
    const control = await fixture.run();
    expect(control.regressionRate[0]).toBeCloseTo(2, 5);
    fixture.dates.buffer.write(new Float32Array([0, 2 * 31_557_600, NaN]));
    const actual = await fixture.run();
    expect(actual.complete).toEqual([1]);
    expect(actual.validCount).toEqual([2]);
    expectFloats(actual.endpointRate, [2, 2.5, -0.5, 4.5], 1e-6);
    expectFloats(actual.regressionRate, [NaN, NaN, NaN, NaN], 0);
  } finally {
    fixture.destroy();
  }
});

it('matches published USGS rates from twelve labeled survey observations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, PUBLISHED_DSAS_SHORES);
  try {
    const actual = await fixture.run();
    compareResult(actual, PUBLISHED_DSAS_SHORES);
    expect(actual.validCount).toEqual([12]);
    expect(actual.endpointRate[0].toFixed(2)).toBe('1.09');
    expect(actual.regressionRate[0].toFixed(2)).toBe('1.34');
    // The labeled observations give 0.49 at two decimals. The guide's Figure 44 prints 0.50.
    expect(actual.regressionRate[1].toFixed(2)).toBe('0.49');
  } finally {
    fixture.destroy();
  }
});

it('keeps a finite slope when the residual sum of squares exceeds the documented float32 range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, EXTREME_REGRESSION_SHORES);
  try {
    expect(
      referenceShorelineChange(EXTREME_REGRESSION_SHORES)[0].regressionRate[1] / 1e20
    ).toBeCloseTo(7.34, 2);
    const actual = await fixture.run();
    expect(actual.complete).toEqual([1]);
    expect(actual.validCount).toEqual([3]);
    expectFloats(actual.regressionRate, [0, NaN, NaN, NaN], 1e14);
  } finally {
    fixture.destroy();
  }
});

it.each([
  'declaration',
  'compilation'
] as const)('destroys fixture buffers after a %s failure', async phase => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const allocations = vi.spyOn(device, 'createBuffer');
  const compilation = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementationOnce(() => {
    throw new Error('forced fixture compilation failure');
  });
  try {
    const capacities = phase === 'declaration' ? {baselineCandidateCapacity: 0} : {};
    expect(() => createFixture(device, DSAS_STYLE_SHORES, capacities)).toThrow(
      phase === 'declaration' ? 'baselineCandidateCapacity' : 'forced fixture compilation failure'
    );
    const created = allocations.mock.results.flatMap(result =>
      result.type === 'return' ? [result.value] : []
    );
    expect(created.length).toBeGreaterThan(0);
    expect(created.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    compilation.mockRestore();
    allocations.mockRestore();
  }
});
