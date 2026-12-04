// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, type GPUCPUVector} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  computeSinkhornDivergenceOnCPU,
  CPUSinkhornDivergenceOperation
} from '../../../src/gpu-spatial-analysis/optimal-transport/cpu-sinkhorn-divergence-operation';
import {GPUSinkhornDivergence} from '../../../src/gpu-spatial-analysis/optimal-transport/gpu-sinkhorn-divergence';
import {
  GPUSinkhornDivergenceOperation,
  type SinkhornDivergenceOperationProps
} from '../../../src/gpu-spatial-analysis/optimal-transport/gpu-sinkhorn-divergence-operation';
import {getGPUSinkhornDivergenceParameterValues} from '../../../src/gpu-spatial-analysis/optimal-transport/sinkhorn-divergence-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {createOperationTestViewGetter} from '../../utils/statistics-dynamics-operation-test-utils';
import {
  CROSS_PLAN_FRAMES,
  makeCrossPlanProps,
  MASKED_LOG,
  PROVISIONAL_FRAME,
  uniformCrossPlanReference
} from './sinkhorn-cross-plan-reference';

function makeCallbackVector(values: Float32Array | Uint32Array): GPUCPUVector {
  const length = values.length;
  return {
    format: values instanceof Uint32Array ? 'uint32' : 'float32',
    length,
    chunks: [{values, length}],
    pack: () => values
  };
}

it('captures the raster shape and all five named destinations for lowering', () => {
  const props = makeCrossPlanProps();
  props.grid.height = 3;
  const {crossPlan} = props.output;
  const originalPlan = {...crossPlan};
  const epsilonName = vi.fn(() => originalPlan.epsilon);
  Object.defineProperty(crossPlan, 'epsilon', {configurable: true, get: epsilonName});
  const operation = new GPUSinkhornDivergenceOperation(props);
  props.grid.width = 5;
  props.grid.affine[0] = 19;
  crossPlan.sourceLogMass = 'new-log-mass-destination';
  Object.defineProperty(crossPlan, 'epsilon', {value: 'new-epsilon-destination'});
  expect(epsilonName).toHaveBeenCalledOnce();
  expect(operation.getOutput('divergence')).toEqual({
    value: 'divergence',
    format: 'float32',
    length: 1
  });
  expect(operation.getOutput('components')).toEqual({
    value: 'components',
    format: 'float32',
    length: 3
  });
  expect(operation.getOutput('marginalError')).toEqual({
    value: 'marginal-error',
    format: 'float32',
    length: 1
  });
  expect(operation.getOutput('converged')).toEqual({
    value: 'converged',
    format: 'uint32',
    length: 1
  });
  for (const [port, value] of Object.entries(originalPlan)) {
    expect(operation.getOutput(port)).toEqual({
      value,
      format: 'float32',
      length: port === 'epsilon' ? 1 : 6
    });
  }

  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const getView = createOperationTestViewGetter(graph, {
      ...operation.outputs,
      source: {format: 'float32', length: 6},
      target: {format: 'float32', length: 6},
      parameters: {format: 'float32', length: 6}
    });
    const solver = operation.createContributor(getView) as GPUSinkhornDivergence;
    expect(solver.props.grid).toMatchObject({width: 2, height: 3, affine: [2, 0, 0, 0, -1, 0]});
    for (const port of Object.keys(originalPlan) as (keyof typeof originalPlan)[]) {
      expect(solver.output.crossPlan?.[port]).toBe(getView(port, 'float32'));
    }
    expect(epsilonName).toHaveBeenCalledOnce();
  } finally {
    operation.destroy();
    device.destroy();
  }
});

it('declares no factor values when the cross-plan group is omitted', () => {
  const props: SinkhornDivergenceOperationProps = makeCrossPlanProps();
  delete props.output.crossPlan;
  const operation = new GPUSinkhornDivergenceOperation(props);
  expect(Object.keys(operation.outputs)).toEqual([
    'divergence',
    'components',
    'marginalError',
    'converged',
    'iterationLimitReached',
    'iterationCount',
    'invalidCount',
    'approximation'
  ]);
  operation.destroy();
});

for (const Operation of [GPUSinkhornDivergenceOperation, CPUSinkhornDivergenceOperation]) {
  it(`${Operation.name} refuses malformed or conflicting cross-plan destinations`, () => {
    const props = makeCrossPlanProps();
    const {crossPlan} = props.output;
    for (const port of Object.keys(crossPlan) as (keyof typeof crossPlan)[]) {
      const incompletePlan: Partial<typeof crossPlan> = {...crossPlan};
      delete incompletePlan[port];
      expect(
        () =>
          new Operation({
            ...props,
            output: {...props.output, crossPlan: incompletePlan as typeof crossPlan}
          })
      ).toThrow(`sinkhorn-cross-plan outputs.${port}.value must be a non-empty graph value name`);
    }
    expect(
      () =>
        new Operation({
          ...props,
          output: {...props.output, crossPlan: null as unknown as typeof crossPlan}
        })
    ).toThrow('sinkhorn-cross-plan output.crossPlan must provide five graph value names');
    expect(
      () =>
        new Operation({...props, output: {...props.output, crossPlan: {...crossPlan, epsilon: ''}}})
    ).toThrow('sinkhorn-cross-plan outputs.epsilon.value must be a non-empty graph value name');
    for (const usedName of [props.parameters, crossPlan.sourceLogMass, props.output.divergence]) {
      expect(
        () =>
          new Operation({
            ...props,
            output: {...props.output, crossPlan: {...crossPlan, epsilon: usedName}}
          })
      ).toThrow(
        `sinkhorn-cross-plan outputs.epsilon must name a graph value ("${usedName}") that no other port uses`
      );
    }
    expect(() => new Operation({...props, grid: {...props.grid, width: 0}})).toThrow(
      'sinkhorn-cross-plan grid dimensions must be positive integers'
    );
  });
}

it('preserves direct constructor checks on resolved factor views', () => {
  const device = createNullWebGPUDevice();
  const operation = new GPUSinkhornDivergenceOperation(makeCrossPlanProps());
  try {
    const descriptors = {
      ...operation.outputs,
      source: {format: 'float32', length: 2},
      target: {format: 'float32', length: 2},
      parameters: {format: 'float32', length: 6}
    } as const;
    for (const port of Object.keys(makeCrossPlanProps().output.crossPlan)) {
      const rows = port === 'epsilon' ? 1 : 2;
      const getView = createOperationTestViewGetter(new GPUCommandGraph(device), {
        ...descriptors,
        [port]: {format: 'float32', length: rows + 1}
      });
      expect(() => operation.createContributor(getView)).toThrow(
        `sinkhorn-cross-plan output.crossPlan.${port} must have ${rows} rows`
      );
    }
    const getView = createOperationTestViewGetter(new GPUCommandGraph(device), {
      ...descriptors,
      epsilon: {format: 'uint32', length: 1}
    });
    expect(() => operation.createContributor(getView)).toThrow(
      'sinkhorn-cross-plan output.crossPlan.epsilon must be packed, uint32-aligned float32 GPU data'
    );
  } finally {
    operation.destroy();
    device.destroy();
  }
});

it('applies the GPU grid-side limit before declaring any grid-sized factor ports', () => {
  const props = makeCrossPlanProps();
  const grid = {...props.grid, width: 2049};
  expect(() => new GPUSinkhornDivergenceOperation({...props, grid})).toThrow(
    'sinkhorn-cross-plan grid.width and grid.height must be at most 2048'
  );
  const operation = new CPUSinkhornDivergenceOperation({...props, grid});
  expect(operation.outputs[props.output.crossPlan.sourceLogMass]).toMatchObject({
    length: 2049,
    format: 'float32'
  });
});

it('refuses malformed CPU inputs before allocating grid-sized factors', () => {
  const props = makeCrossPlanProps();
  const width = 2049;
  const operation = new CPUSinkhornDivergenceOperation({...props, grid: {...props.grid, width}});
  const inputMass = makeCallbackVector(new Float32Array(width));
  const shortMass = makeCallbackVector(Float32Array.of(1));
  const wrongFormat = makeCallbackVector(Uint32Array.of(1));
  const parameters = makeCallbackVector(CROSS_PLAN_FRAMES[0].parameters);
  const shortParameters = makeCallbackVector(Float32Array.of(1));
  const float32Array = globalThis.Float32Array;
  vi.stubGlobal(
    'Float32Array',
    new Proxy(float32Array, {
      construct(target, argumentsList) {
        if (typeof argumentsList[0] === 'number' && argumentsList[0] >= width) {
          throw new Error('allocated before validating CPU inputs');
        }
        return Reflect.construct(target, argumentsList);
      }
    })
  );
  try {
    expect(() =>
      operation.execute({inputs: {source: wrongFormat, target: inputMass, parameters}})
    ).toThrow('sinkhorn-cross-plan input "source" must be float32, not uint32');
    expect(() =>
      operation.execute({inputs: {source: shortMass, target: inputMass, parameters}})
    ).toThrow('source length must equal grid.width * grid.height');
    expect(() =>
      operation.execute({inputs: {source: inputMass, target: shortMass, parameters}})
    ).toThrow('target length must equal grid.width * grid.height');
    expect(() =>
      operation.execute({
        inputs: {source: inputMass, target: inputMass, parameters: shortParameters}
      })
    ).toThrow('parameters must hold the Sinkhorn parameter layout');
  } finally {
    vi.unstubAllGlobals();
  }
});

it('resolves the named spatial context at construction on both backends', () => {
  const props = makeCrossPlanProps();
  for (const Operation of [GPUSinkhornDivergenceOperation, CPUSinkhornDivergenceOperation]) {
    expect(
      () => new Operation({...props, spatialContext: {coordinateSpace: 'planar', metric: 'none'}})
    ).toThrow('sinkhorn-cross-plan planar positions need the native metric');
  }
});

it('derives the symmetric split from half-mass marginals and Gibbs odds', () => {
  const [first, second, third, fourth] = uniformCrossPlanReference(2);
  expect(first).toBeCloseTo(0.4403985389889412, 14);
  expect(second).toBeCloseTo(0.0596014610110588, 14);
  expect(first + second).toBeCloseTo(0.5, 14);
  expect(first + third).toBeCloseTo(0.5, 14);
  expect(first).toBe(fourth);
  expect(second).toBe(third);
});

it('exposes the optional asymmetric provisional coupling from the public CPU solver', () => {
  const frame = PROVISIONAL_FRAME;
  const options = {...makeCrossPlanProps(), maximumIterations: 1};
  const ordinary = computeSinkhornDivergenceOnCPU(
    frame.source,
    frame.target,
    frame.parameters,
    options
  );
  const {crossPlan, ...diagnostics} = computeSinkhornDivergenceOnCPU(
    frame.source,
    frame.target,
    frame.parameters,
    {...options, includeCrossPlan: true}
  );
  expect(ordinary).not.toHaveProperty('crossPlan');
  expect(diagnostics).toEqual(ordinary);
  expect(ordinary.converged[0]).toBe(0);
  expect(ordinary.iterationLimitReached[0]).toBe(1);
  expect(crossPlan?.epsilon[0]).toBe(2);
  if (!crossPlan) throw new Error('Expected cross factors');
  const atoms = frame.atomMass.map((expected, index) => {
    const sourceRow = Math.floor(index / 2);
    const targetRow = index % 2;
    const cost = sourceRow === targetRow ? 0 : 4;
    const value = Math.exp(
      crossPlan.sourceLogMass[sourceRow] +
        crossPlan.targetLogMass[targetRow] +
        (crossPlan.sourcePotential[sourceRow] + crossPlan.targetPotential[targetRow] - cost) /
          crossPlan.epsilon[0]
    );
    expect(value).toBeCloseTo(expected, 6);
    return value;
  });
  const targetResidual =
    Math.abs(atoms[0] + atoms[2] - 0.75) + Math.abs(atoms[1] + atoms[3] - 0.25);
  expect(targetResidual).toBeGreaterThan(0.2);
  expect(targetResidual).toBeCloseTo(frame.targetResidual, 6);
});

it('withholds rounded CPU factors when the float64 potential exceeds float32 range', async () => {
  const props = makeCrossPlanProps();
  const cellWidth = 2 ** 64;
  props.grid.affine[0] = cellWidth;
  const source = Float32Array.of(1, 0);
  const target = Float32Array.of(1, 1);
  const parameters = getGPUSinkhornDivergenceParameterValues({
    cellWidth,
    cellHeight: 1,
    epsilon: 2 ** 124
  });
  // A singleton source fixes the far target potential at the squared separation, 2^128.
  const legacy = computeSinkhornDivergenceOnCPU(source, target, parameters, props);
  const {crossPlan, ...diagnostics} = computeSinkhornDivergenceOnCPU(source, target, parameters, {
    ...props,
    includeCrossPlan: true
  });
  expect(legacy.converged[0]).toBe(1);
  expect(legacy.iterationLimitReached[0]).toBe(0);
  expect(Number.isFinite(legacy.divergence[0])).toBe(true);
  expect(diagnostics).toEqual(legacy);
  expect(crossPlan).toEqual({
    sourceLogMass: Float32Array.of(NaN, NaN),
    targetLogMass: Float32Array.of(NaN, NaN),
    sourcePotential: Float32Array.of(NaN, NaN),
    targetPotential: Float32Array.of(NaN, NaN),
    epsilon: Float32Array.of(NaN)
  });
  const output = await new CPUSinkhornDivergenceOperation(props).execute({
    inputs: {
      source: makeCallbackVector(source),
      target: makeCallbackVector(target),
      parameters: makeCallbackVector(parameters)
    }
  });
  for (const [port, name] of Object.entries(props.output.crossPlan)) {
    expect(output[name]).toEqual(crossPlan?.[port as keyof NonNullable<typeof crossPlan>]);
  }
  expect(output[props.output.status.converged]).toEqual(legacy.converged);
});

it('publishes CPU factors for a point-mass displacement and NaN for unusable masses', async () => {
  const device = createNullWebGPUDevice();
  const props = makeCrossPlanProps();
  const {crossPlan} = props.output;
  try {
    for (const frame of [CROSS_PLAN_FRAMES[3], CROSS_PLAN_FRAMES[2]]) {
      const result = await runOperationGraph(device, {
        inputs: {
          [props.source]: {format: 'float32', values: frame.source},
          [props.target]: {format: 'float32', values: frame.target},
          [props.parameters]: {format: 'float32', values: frame.parameters}
        },
        outputs: Object.values(crossPlan),
        operations: [new CPUSinkhornDivergenceOperation(props)]
      });
      if (Number.isNaN(frame.liveEpsilon)) {
        for (const name of Object.values(crossPlan)) {
          expect(Array.from(result[name])).toEqual(name === crossPlan.epsilon ? [NaN] : [NaN, NaN]);
        }
      } else {
        // Singletons force the unique coupling. With source f initialized to zero, the
        // target update gives g = [4, 0] and the source update gives f = [-4, 0].
        expect(Array.from(result[crossPlan.epsilon])).toEqual([1]);
        expect(Array.from(result[crossPlan.sourceLogMass])).toEqual([MASKED_LOG, 0]);
        expect(Array.from(result[crossPlan.targetLogMass])).toEqual([0, MASKED_LOG]);
        expect(result[crossPlan.sourcePotential][0]).toBe(-4);
        expect(result[crossPlan.targetPotential][0]).toBe(4);
        expect(Math.abs(result[crossPlan.sourcePotential][1])).toBe(0);
        expect(Math.abs(result[crossPlan.targetPotential][1])).toBe(0);
      }
    }
  } finally {
    device.destroy();
  }
});
