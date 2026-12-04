// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSplineTrajectoryFit,
  getGPUSplineTrajectoryFitParameterValues,
  type GPUSplineTrajectoryFitProps,
  type GPUSplineTrajectoryFitStatus
} from '../../../src/raster-analysis/cost-distance/spline-trajectory/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  CORRIDOR_CONTROLS,
  CORRIDOR_GRID,
  CORRIDOR_ORIGIN,
  evaluateDenseSpline,
  fitDenseSpline,
  getCorridorField,
  getDenseSplineObjective,
  getDenseSplineResidual
} from './spline-trajectory-oracle';

const STATUS_NAMES = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'unresolvedCount',
  'complete',
  'approximation'
] as const;

function makeProps(
  graph: GPUCommandGraph,
  controlCount = 4,
  samplesPerSpan = 8
): GPUSplineTrajectoryFitProps {
  const sampleCount = (controlCount - 3) * samplesPerSpan + 1;
  const outputVector = (name: string) => createTransientView(graph, name, 'float32x2', sampleCount);
  const status = Object.fromEntries(
    STATUS_NAMES.map(name => [name, createTransientView(graph, name, 'uint32', 1)])
  ) as GPUSplineTrajectoryFitStatus;
  return {
    id: 'spline-test',
    grid: CORRIDOR_GRID,
    localOrigin: CORRIDOR_ORIGIN,
    clearance: {
      id: 'clearance',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'clearance', 'float32', 70)},
      validity: createTransientView(graph, 'clearance-validity', 'uint32', 70)
    },
    clearanceStatus: {complete: createTransientView(graph, 'input-complete', 'uint32', 1)},
    initialControlPoints: createTransientView(graph, 'initial', 'float32x2', controlCount),
    parameters: createTransientView(graph, 'parameters', 'float32', 8),
    samplesPerSpan,
    maximumIterations: 2,
    output: {
      controlPoints: createTransientView(graph, 'fitted-controls', 'float32x2', controlCount),
      positions: outputVector('positions'),
      derivatives: outputVector('derivatives'),
      secondDerivatives: outputVector('second-derivatives'),
      constraintResiduals: createTransientView(graph, 'residuals', 'float32', sampleCount),
      validity: createTransientView(graph, 'validity', 'uint32', sampleCount),
      status
    }
  };
}

it('checks the dense oracle against the cubic Bézier special case and its first smoothness step', () => {
  expect(evaluateDenseSpline(CORRIDOR_CONTROLS, 0)).toEqual({
    position: [0.5, 2.5],
    derivative: [3, -6],
    secondDerivative: [0, 12]
  });
  expect(evaluateDenseSpline(CORRIDOR_CONTROLS, 0.5)).toEqual({
    position: [2, 1],
    derivative: [3, 0],
    secondDerivative: [0, 12]
  });
  expect(evaluateDenseSpline(CORRIDOR_CONTROLS, 1)).toEqual({
    position: [3.5, 2.5],
    derivative: [3, 6],
    secondDerivative: [0, 12]
  });
  expect(getDenseSplineResidual(CORRIDOR_CONTROLS, 0.5, getCorridorField(), 1.5)).toBe(1);
  const settings = {minimumClearance: 1.5, smoothnessWeight: 0.025, stepSize: 0.25, tolerance: 0};
  const flat = getCorridorField(new Float32Array(70).fill(4));
  expect(getDenseSplineObjective(CORRIDOR_CONTROLS, flat, settings, 8)).toBeCloseTo(1.8, 12);
  const fitted = fitDenseSpline(CORRIDOR_CONTROLS, flat, settings, 8, 1);
  expect(fitted.controls[3]).toBeCloseTo(0.725, 12);
  expect(fitted.controls[5]).toBeCloseTo(0.725, 12);
  expect(fitted.samples[4].position[1]).toBeCloseTo(1.16875, 12);
  expect(fitted.iterationCount).toBe(1);
  expect(fitted.converged).toBe(false);
});

it('packs independent cell-center bounds in the signed local affine and validates parameter settings', () => {
  const settings = {
    localOrigin: CORRIDOR_ORIGIN,
    minimumClearance: 1.5,
    smoothnessWeight: 0.125,
    stepSize: 0.25,
    tolerance: 0
  };
  const destination = new Float32Array(9).fill(17);
  expect(getGPUSplineTrajectoryFitParameterValues(settings, CORRIDOR_GRID, destination)).toBe(
    destination
  );
  expect(Array.from(destination)).toEqual([0.5, 6.5, 9.5, 0.5, 1.5, 0.125, 0.25, 0, 17]);
  expect(
    Array.from(
      getGPUSplineTrajectoryFitParameterValues(settings, {
        ...CORRIDOR_GRID,
        pixelInterpretation: 'point'
      }).slice(0, 4)
    )
  ).toEqual([0, 7, 9, 1]);
  for (const reversed of [false, true]) {
    const first = Number(reversed);
    const last = Number(!reversed);
    expect(
      Array.from(
        getGPUSplineTrajectoryFitParameterValues(
          {minimumClearance: 1},
          {
            width: 42,
            height: 2,
            affine: [(last - first) / 41, 0, first, 0, 1, 0],
            pixelInterpretation: 'point'
          }
        ).slice(0, 4)
      )
    ).toEqual([first, 0, last, 1]);
  }
  expect(() =>
    getGPUSplineTrajectoryFitParameterValues(settings, CORRIDOR_GRID, new Float32Array(7))
  ).toThrow(/^spline-trajectory-fit target must hold 8/);
  for (const [name, value] of [
    ['minimumClearance', 0],
    ['smoothnessWeight', -1],
    ['stepSize', Infinity],
    ['tolerance', NaN]
  ] as const) {
    expect(() =>
      getGPUSplineTrajectoryFitParameterValues({...settings, [name]: value}, CORRIDOR_GRID)
    ).toThrow(new RegExp(`^spline-trajectory-fit ${name} must be a finite number in`));
  }
});

it('refuses unbounded shapes, incompatible coordinates, or malformed packed inputs', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph);
  const reject = (patch: Partial<GPUSplineTrajectoryFitProps>, message: RegExp) =>
    expect(() => new GPUSplineTrajectoryFit({...props, ...patch})).toThrow(message);
  expect(() => new GPUSplineTrajectoryFit(null as unknown as GPUSplineTrajectoryFitProps)).toThrow(
    /^spline-trajectory-fit props must be a record/
  );
  for (const value of [null, undefined]) {
    reject(
      {grid: value as unknown as typeof props.grid},
      /^spline-test grid must be a raster metadata record/
    );
    reject(
      {clearance: value as unknown as typeof props.clearance},
      /^spline-test clearance must be a float32 buffer band/
    );
    reject(
      {output: value as unknown as typeof props.output},
      /^spline-test output must be a record of caller-owned/
    );
  }
  reject(
    {grid: {...props.grid, affine: undefined as unknown as typeof props.grid.affine}},
    /^spline-test grid.affine must contain six finite/
  );
  reject(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    /^spline-test spatialContext does not support longitude-latitude/
  );
  reject({cellSizeMode: 'web-mercator'}, /^spline-test cellSizeMode must be uniform/);
  reject({grid: {...CORRIDOR_GRID, width: 1}}, /^spline-test grid.width must be an integer in/);
  reject({grid: {...CORRIDOR_GRID, height: 1}}, /^spline-test grid.height must be an integer in/);
  reject(
    {grid: {...CORRIDOR_GRID, width: 4096, height: 2048}},
    /^spline-test grid cells must be an integer in/
  );
  reject(
    {grid: {...CORRIDOR_GRID, affine: [1, 0.5, 100, 0, -1, 207]}},
    /^spline-test grid.affine must be axis-aligned/
  );
  reject(
    {grid: {...CORRIDOR_GRID, affine: [1, 0, NaN, 0, -1, 207]}},
    /^spline-test grid.affine must contain six finite/
  );
  reject(
    {grid: {...CORRIDOR_GRID, affine: [0, 0, 100, 0, -1, 207]}},
    /^spline-test grid.affine must be invertible/
  );
  reject(
    {grid: {...CORRIDOR_GRID, affine: [1 / 1024, 0, 100, 0, -1, 207]}},
    /^spline-test grid.affine column cell size must be a finite number in/
  );
  reject(
    {localOrigin: [1e7, 0]},
    /^spline-test grid.affine column center magnitude relative to localOrigin must be a finite number in/
  );
  reject({localOrigin: [NaN, 0]}, /^spline-test localOrigin must contain two finite/);
  reject({samplesPerSpan: 17}, /^spline-test samplesPerSpan must be an integer in \[1, 16\]/);
  reject(
    {maximumIterations: -1},
    /^spline-test maximumIterations must be an integer in \[0, 128\]/
  );
  reject(
    {initialControlPoints: createTransientView(graph, 'too-few-controls', 'float32x2', 3)},
    /^spline-test initialControlPoints.length must be an integer in \[4, 32\]/
  );
  reject(
    {initialControlPoints: createTransientView(graph, 'too-many-controls', 'float32x2', 33)},
    /^spline-test initialControlPoints.length must be an integer in \[4, 32\]/
  );
  reject(
    {initialControlPoints: props.parameters as unknown as typeof props.initialControlPoints},
    /^spline-test initialControlPoints must be packed.*float32x2/
  );
  reject(
    {parameters: props.initialControlPoints as unknown as typeof props.parameters},
    /^spline-test parameters must be packed.*float32/
  );
  reject(
    {parameters: createTransientView(graph, 'short-parameters', 'float32', 7)},
    /^spline-test parameters.length must be an integer in/
  );
  reject(
    {clearance: {...props.clearance, format: 'uint32'} as unknown as typeof props.clearance},
    /^spline-test clearance must be a float32 buffer band/
  );
  reject(
    {clearance: {...props.clearance, scale: 2}},
    /^spline-test clearance scale and offset must be 1 and 0/
  );
  reject(
    {clearance: {...props.clearance, noDataValue: -99}},
    /^spline-test clearance.noDataValue must be omitted/
  );
  reject(
    {clearance: {...props.clearance, storage: {kind: 'buffer', values: props.parameters}}},
    /^spline-test clearance.storage.values must have 70 rows/
  );
  reject(
    {clearance: {...props.clearance, validity: props.output.status.complete}},
    /^spline-test clearance.validity must have 70 rows/
  );
  reject(
    {clearanceStatus: null as unknown as typeof props.clearanceStatus},
    /^spline-test clearanceStatus must contain only complete/
  );
  reject(
    {clearanceStatus: {...props.clearanceStatus, complete: props.output.validity}},
    /^spline-test clearanceStatus.complete must have 1 rows/
  );
  reject(
    {
      clearanceStatus: {
        ...props.clearanceStatus,
        approximation: props.output.status.approximation
      } as typeof props.clearanceStatus
    },
    /^spline-test clearanceStatus must contain only complete/
  );
});

it('requires an interior objective sample for a four-control fit and permits endpoint-only assessment', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph, 4, 1);
  expect(() => new GPUSplineTrajectoryFit({...props, maximumIterations: 1})).toThrow(
    /^spline-test samplesPerSpan must be at least 2 for four initialControlPoints and positive maximumIterations/
  );
  expect(new GPUSplineTrajectoryFit({...props, maximumIterations: 0}).sampleCount).toBe(2);
  const settings = {
    minimumClearance: 1.5,
    smoothnessWeight: 0,
    stepSize: 0.125,
    tolerance: 0
  };
  const field = getCorridorField();
  expect(() => fitDenseSpline(CORRIDOR_CONTROLS, field, settings, 1, 1)).toThrow(
    /^samplesPerSpan must include an interior observation/
  );
  // Only the midpoint has deficit 1. Its interior basis weights are 3/8, so each
  // interior y moves by stepSize * (3/8) / 3 with no smoothness contribution.
  const fitted = fitDenseSpline(CORRIDOR_CONTROLS, field, settings, 2, 1);
  expect(fitted.controls[3]).toBe(0.515625);
  expect(fitted.controls[5]).toBe(0.515625);
});

it('validates each caller-owned output and rejects storage aliases', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph);
  const {output} = props;
  const wrong = createTransientView(graph, 'wrong-format', 'sint32', 1);
  const shortVector = createTransientView(graph, 'short-vector', 'float32x2', 1);
  const shortScalar = createTransientView(graph, 'short-scalar', 'float32', 1);
  const reject = (patch: Partial<typeof output>, message: RegExp) =>
    expect(() => new GPUSplineTrajectoryFit({...props, output: {...output, ...patch}})).toThrow(
      message
    );
  for (const [name, length, value] of [
    ['controlPoints', 4, shortVector],
    ['positions', 9, shortVector],
    ['derivatives', 9, shortVector],
    ['secondDerivatives', 9, shortVector],
    ['constraintResiduals', 9, shortScalar],
    ['validity', 9, output.status.complete]
  ] as const) {
    reject({[name]: value}, new RegExp(`^spline-test output.${name} must have ${length} rows`));
    reject({[name]: wrong}, new RegExp(`^spline-test output.${name} must be packed`));
  }
  for (const name of STATUS_NAMES) {
    reject(
      {status: {...output.status, [name]: output.validity}},
      new RegExp(`^spline-test output.status.${name} must have 1 rows`)
    );
    reject(
      {status: {...output.status, [name]: wrong}},
      new RegExp(`^spline-test output.status.${name} must be packed`)
    );
  }
  reject(
    {status: null as unknown as typeof output.status},
    /^spline-test output.status must contain/
  );
  reject(
    {status: {...output.status, overflow: output.status.complete} as typeof output.status},
    /^spline-test output.status supports only/
  );
  reject(
    {controlPoints: props.initialControlPoints},
    /^spline-test outputs must not share buffers with inputs: controlPoints conflicts with initialControlPoints/
  );
  reject({derivatives: output.positions}, /^spline-test .*overlap/);
});

it('captures validated views, bounds reduction levels, and declares two indirect dispatches per round', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph, 32, 16);
  const originalClearance = props.clearance.storage.values;
  const originalComplete = props.output.status.complete;
  const approximation = props.output.status.approximation;
  const contributor = new GPUSplineTrajectoryFit(props);

  props.maximumIterations = 0;
  props.clearance.storage.values = props.parameters;
  props.output.status.complete = props.output.status.approximation;
  const nodes = contributor.getCommandNodes(graph);
  expect(contributor.sampleCount).toBe(465);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const gatedNodes = nodes.filter(node => node.condition?.source === 'gpu');
  expect(gatedNodes).toHaveLength(4);
  const clearanceResources = nodes.find(
    node => node.id === 'spline-test-assess-clearance'
  )?.resources;
  expect(
    clearanceResources?.some(
      resource =>
        'buffer' in resource &&
        resource.buffer === originalClearance &&
        resource.usage === 'storage-read'
    )
  ).toBe(true);
  const statusResources = nodes.find(node => node.id === 'spline-test-publish-status')?.resources;
  expect(
    statusResources?.some(
      resource =>
        'buffer' in resource &&
        resource.buffer === originalComplete &&
        resource.usage === 'storage-read-write'
    )
  ).toBe(true);
  expect(
    statusResources?.filter(resource => 'buffer' in resource && resource.buffer === approximation)
  ).toHaveLength(1);
  const sources = getGPUCommandNodeKernelSources(nodes);
  const samples = sources.find(kernel => kernel.id.includes('assess-clearance'));
  expect(samples?.constants['SAMPLES_PER_SPAN']).toBe(16);
  expect(samples?.source).toContain('fn intervalIsClear');
  expect(samples?.source).toContain('clearanceValidityOffset');
  const gather = sources.find(kernel => kernel.id.includes('project-controls'));
  expect(gather?.source).toContain('atomicOr(&state[stateOffset + MOVED], 1u)');
  for (const kernel of sources) {
    expect(getStorageBindingCount(kernel.source)).toBeLessThanOrEqual(8);
    if (kernel.operation === 'GPUSplineTrajectoryFit') {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
  }
  expect(() => contributor.getCommandNodes(new GPUCommandGraph(createNullWebGPUDevice()))).toThrow(
    /^spline-test views must belong to the target graph/
  );
});
