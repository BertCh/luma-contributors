// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  GPUGraph,
  gpuGraph,
  type GPUGraphVectorFormat,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  CPUVector,
  GPUVector,
  getGPUVectorFormatInfo,
  makeCPUVectorFromGPUVector,
  makeGPUVectorFromCPUVector
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/index';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput,
  type GPUContributorOperationViewGetter
} from '../../../src/analysis-core/operations/gpu-contributor-operation';
import {CPUSinkhornDivergenceOperation} from '../../../src/gpu-spatial-analysis/optimal-transport/cpu-sinkhorn-divergence-operation';
import {GPUSinkhornDivergence} from '../../../src/gpu-spatial-analysis/optimal-transport/gpu-sinkhorn-divergence';
import {
  GPUSinkhornDivergenceOperation,
  type SinkhornDivergenceOperationProps
} from '../../../src/gpu-spatial-analysis/optimal-transport/gpu-sinkhorn-divergence-operation';
import {GPUTransportMorph} from '../../../src/gpu-spatial-analysis/transport-morph/gpu-transport-morph';
import {getGPUTransportMorphParameterValues} from '../../../src/gpu-spatial-analysis/transport-morph/transport-morph-parameters';
import {makeGPURasterBand} from '../../../src/raster-analysis/raster-grid/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {getCPUVectorRows, makeCPUVector} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeMorphOutput} from '../transport-morph/transport-morph-test-views';
import {
  CROSS_PLAN_FRAMES,
  makeCrossPlanProps,
  MASKED_LOG,
  PROVISIONAL_FRAME
} from './sinkhorn-cross-plan-reference';

const SOLVER = makeCrossPlanProps();
const {crossPlan: CROSS_PLAN, status: SOLVER_STATUS} = SOLVER.output;
const MORPH_PARAMETERS = getGPUTransportMorphParameterValues({time: 0.5, grid: SOLVER.grid});
const MORPH_INPUTS = Object.fromEntries(
  [
    ...Object.values(CROSS_PLAN),
    SOLVER_STATUS.converged,
    SOLVER_STATUS.invalidCount,
    SOLVER.parameters,
    'morph-parameters'
  ].map(value => [value, value])
);
const MORPH_OUTPUTS = {
  positions: ['float32x2', 4],
  mass: ['float32', 4],
  'source-rows': ['uint32', 4],
  'target-rows': ['uint32', 4],
  barycentric: ['float32x2', 2],
  projected: ['float32x2', 2],
  validity: ['uint32', 2],
  'mass-diagnostics': ['float32x4', 1],
  density: ['float32', 2],
  'raster-validity': ['uint32', 2],
  count: ['uint32', 1],
  'required-count': ['uint32', 1],
  overflow: ['uint32', 1],
  'invalid-count': ['uint32', 1],
  complete: ['uint32', 1],
  approximation: ['uint32', 1]
} as const;
const LEGACY_OUTPUT_NAMES: readonly string[] = [
  SOLVER.output.divergence,
  SOLVER.output.components,
  SOLVER.output.marginalError,
  ...Object.values(SOLVER_STATUS)
];
const CROSS_PLAN_OUTPUT_NAMES = new Set<string>(Object.values(CROSS_PLAN));
const OUTPUT_NAMES = [
  ...LEGACY_OUTPUT_NAMES,
  ...CROSS_PLAN_OUTPUT_NAMES,
  ...Object.keys(MORPH_OUTPUTS)
];

type Frame = (typeof CROSS_PLAN_FRAMES)[number];
type Rows = Record<string, number[]>;

function makeFrameInputs(frame: Frame, includeMorph: boolean): Record<string, CPUVector> {
  const inputs = {
    [SOLVER.source]: makeCPUVector('float32', frame.source),
    [SOLVER.target]: makeCPUVector('float32', frame.target),
    [SOLVER.parameters]: makeCPUVector('float32', frame.parameters)
  };
  if (includeMorph) inputs['morph-parameters'] = makeCPUVector('float32', MORPH_PARAMETERS);
  return inputs;
}

function declareInputs(graph: GPUGraph, inputs: Record<string, CPUVector>) {
  for (const [name, vector] of Object.entries(inputs)) {
    graph.addInput(name, gpuGraph.vector('float32', {length: vector.length}));
  }
}

function createMorph(getView: GPUContributorOperationViewGetter) {
  const {grid, transportRadius} = SOLVER;
  return new GPUTransportMorph({
    input: {
      kind: 'sinkhorn-grid',
      grid,
      transportRadius,
      source: makeGPURasterBand(getView(CROSS_PLAN.sourceLogMass, 'float32'), grid),
      target: makeGPURasterBand(getView(CROSS_PLAN.targetLogMass, 'float32'), grid),
      sourcePotential: getView(CROSS_PLAN.sourcePotential, 'float32'),
      targetPotential: getView(CROSS_PLAN.targetPotential, 'float32'),
      epsilon: getView(CROSS_PLAN.epsilon, 'float32'),
      sinkhornParameters: getView(SOLVER.parameters, 'float32'),
      converged: getView(SOLVER_STATUS.converged, 'uint32'),
      invalidCount: getView(SOLVER_STATUS.invalidCount, 'uint32')
    },
    parameters: getView('morph-parameters', 'float32'),
    output: makeMorphOutput((name, format) => getView(name, format), 4, 2, true)
  });
}

function createMorphOperation() {
  const outputs: Record<string, GPUContributorOperationOutput> = Object.fromEntries(
    Object.entries(MORPH_OUTPUTS).map(([value, [format, length]]) => [
      value,
      {value, format, length}
    ])
  );
  return new GPUContributorOperation({
    id: 'transport-morph',
    inputs: MORPH_INPUTS,
    outputs,
    createContributor: createMorph
  });
}

async function getNamedFrames(
  device: Device,
  Operation:
    | typeof GPUSinkhornDivergenceOperation
    | typeof CPUSinkhornDivergenceOperation = GPUSinkhornDivergenceOperation
): Promise<Rows[]> {
  const graph = new GPUGraph();
  declareInputs(graph, makeFrameInputs(CROSS_PLAN_FRAMES[0], true));
  const spatialContext: GPUSpatialContext = {coordinateSpace: 'planar', metric: 'native'};
  const solver = new Operation({...SOLVER, spatialContext});
  const morph = createMorphOperation();
  graph.add(solver);
  graph.add(morph);
  const compiled = graph.compile(device, {
    outputs: OUTPUT_NAMES,
    outputLocations: Object.fromEntries(OUTPUT_NAMES.map(name => [name, 'cpu' as const]))
  });
  try {
    const run = async (frame: Frame): Promise<Rows> => {
      const result = await compiled.run({inputs: makeFrameInputs(frame, true)});
      return Object.fromEntries(
        OUTPUT_NAMES.map(name => {
          const output = result[name];
          if (!(output instanceof CPUVector)) throw new Error(`Expected a CPU vector for ${name}`);
          return [name, Array.from(getCPUVectorRows(output))];
        })
      );
    };
    const frames: Rows[] = [];
    for (const frame of CROSS_PLAN_FRAMES) {
      const rows = await run(frame);
      if (frames.length === 0) {
        spatialContext.metric = 'none';
        expect(await run(frame)).toEqual(rows);
      }
      frames.push(rows);
    }
    return frames;
  } finally {
    compiled.destroy();
    if (solver instanceof GPUSinkhornDivergenceOperation) solver.destroy();
    morph.destroy();
  }
}

async function getResidentFrames(
  device: Device,
  frames: readonly Frame[],
  props: SinkhornDivergenceOperationProps
): Promise<{rows: Rows; legacyWords: Rows}[]> {
  const includeMorph = props.output.crossPlan !== undefined;
  const graph = new GPUGraph();
  declareInputs(graph, makeFrameInputs(frames[0], includeMorph));
  const solver = new GPUSinkhornDivergenceOperation(props);
  graph.add(solver);
  const morph = includeMorph ? createMorphOperation() : undefined;
  if (morph) graph.add(morph);
  // Compile one GPU command graph per submission. Factors have only internal consumers.
  const outputNames = includeMorph
    ? [...LEGACY_OUTPUT_NAMES, ...Object.keys(MORPH_OUTPUTS)]
    : LEGACY_OUTPUT_NAMES;
  const compiled = graph.compile(device, {outputs: outputNames});
  try {
    const results: {rows: Rows; legacyWords: Rows}[] = [];
    for (const frame of frames) {
      const inputs: Record<string, GPUVector> = {};
      try {
        for (const [name, vector] of Object.entries(makeFrameInputs(frame, includeMorph))) {
          inputs[name] = makeGPUVectorFromCPUVector(device, vector);
        }
        const execution = compiled.prepare({inputs});
        try {
          const encoder = device.createCommandEncoder();
          try {
            execution.encode(encoder);
            device.submit(encoder.finish());
          } finally {
            encoder.destroy();
          }
          const rows: Rows = {};
          const legacyWords: Rows = {};
          for (const name of outputNames) {
            const vector = execution.outputs[name];
            if (!(vector instanceof GPUVector))
              throw new Error(`Expected a GPU vector for ${name}`);
            const values = getCPUVectorRows(await makeCPUVectorFromGPUVector(vector));
            rows[name] = Array.from(values);
            if (LEGACY_OUTPUT_NAMES.includes(name)) {
              legacyWords[name] = Array.from(
                new Uint32Array(values.buffer, values.byteOffset, values.length)
              );
            }
          }
          results.push({rows, legacyWords});
        } finally {
          execution.destroy();
          for (const vector of Object.values(execution.outputs))
            if ('destroy' in vector) vector.destroy();
        }
      } finally {
        for (const vector of Object.values(inputs)) vector.destroy();
      }
    }
    return results;
  } finally {
    compiled.destroy();
    solver.destroy();
    morph?.destroy();
  }
}

async function getDirectFrames(device: Device): Promise<Rows[]> {
  const graph = new GPUCommandGraph(device);
  const inputs: Buffer[] = [];
  const outputs = new Map<string, {buffer: Buffer; read: typeof readFloat32}>();
  const views = new Map<string, GraphDataView>();
  function input(name: string, values: Float32Array) {
    const buffer = createInputBuffer(device, values);
    inputs.push(buffer);
    const view = importGraphBuffer(graph, name, buffer, 'float32', values.length);
    views.set(name, view);
    return {buffer, view};
  }
  function output<Format extends GPUGraphVectorFormat>(
    name: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(device, length * getGPUVectorFormatInfo(format).components);
    outputs.set(name, {buffer, read: format === 'uint32' ? readUint32 : readFloat32});
    const view = importGraphBuffer(graph, name, buffer, format, length);
    views.set(name, view);
    return view;
  }
  try {
    const source = input(SOLVER.source, CROSS_PLAN_FRAMES[0].source);
    const target = input(SOLVER.target, CROSS_PLAN_FRAMES[0].target);
    const parameters = input(SOLVER.parameters, CROSS_PLAN_FRAMES[0].parameters);
    input('morph-parameters', MORPH_PARAMETERS);
    graph.add(
      new GPUSinkhornDivergence({
        ...SOLVER,
        source: source.view,
        target: target.view,
        parameters: parameters.view,
        output: {
          divergence: output(SOLVER.output.divergence, 'float32', 1),
          components: output(SOLVER.output.components, 'float32', 3),
          marginalError: output(SOLVER.output.marginalError, 'float32', 1),
          crossPlan: {
            sourceLogMass: output(CROSS_PLAN.sourceLogMass, 'float32', 2),
            targetLogMass: output(CROSS_PLAN.targetLogMass, 'float32', 2),
            sourcePotential: output(CROSS_PLAN.sourcePotential, 'float32', 2),
            targetPotential: output(CROSS_PLAN.targetPotential, 'float32', 2),
            epsilon: output(CROSS_PLAN.epsilon, 'float32', 1)
          },
          status: {
            converged: output(SOLVER_STATUS.converged, 'uint32', 1),
            iterationLimitReached: output(SOLVER_STATUS.iterationLimitReached, 'uint32', 1),
            iterationCount: output(SOLVER_STATUS.iterationCount, 'uint32', 1),
            invalidCount: output(SOLVER_STATUS.invalidCount, 'uint32', 1),
            approximation: output(SOLVER_STATUS.approximation, 'uint32', 1)
          }
        }
      })
    );
    for (const [name, [format, length]] of Object.entries(MORPH_OUTPUTS)) {
      output(name, format, length);
    }
    graph.add(
      createMorph(<Format extends GPUGraphVectorFormat>(port: string) => {
        const view = views.get(port);
        if (!view) throw new Error(`Missing direct view for ${port}`);
        return view as GraphDataView<Format>;
      })
    );
    const compiled = graph.compile();
    try {
      const frames: Rows[] = [];
      for (const frame of CROSS_PLAN_FRAMES) {
        source.buffer.write(frame.source);
        target.buffer.write(frame.target);
        parameters.buffer.write(frame.parameters);
        submitGraph(device, compiled, undefined);
        const entries = await Promise.all(
          Array.from(outputs, async ([name, {buffer, read}]) => [name, await read(buffer)] as const)
        );
        frames.push(Object.fromEntries(entries));
      }
      return frames;
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of inputs) buffer.destroy();
    for (const {buffer} of outputs.values()) buffer.destroy();
  }
}

function expectClose(actual: readonly number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    expect(Number.isFinite(actual[index])).toBe(true);
    expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(2e-6);
  }
}

function expectFrame(rows: Rows, frame: Frame) {
  const count = frame.atomMass.length;
  expect(rows[CROSS_PLAN.epsilon]).toEqual([frame.liveEpsilon]);
  expect(rows[SOLVER_STATUS.converged]).toEqual([frame.converged]);
  expect(rows[SOLVER_STATUS.iterationLimitReached]).toEqual([frame.limited]);
  expect(rows[SOLVER_STATUS.iterationCount]).toEqual([count === 0 ? 0 : 2]);
  expect(rows[SOLVER_STATUS.invalidCount]).toEqual([frame.invalidCount]);
  expect(rows[SOLVER_STATUS.approximation]).toEqual([0]);
  expect(rows['count']).toEqual([count]);
  expect(rows['required-count']).toEqual([count]);
  expect(rows['overflow']).toEqual([0]);
  expect(rows['complete']).toEqual([frame.complete]);
  expect(rows['approximation']).toEqual([1]);
  expect(rows['source-rows'].slice(0, count)).toEqual(frame.sourceRows);
  expect(rows['target-rows'].slice(0, count)).toEqual(frame.targetRows);
  expectClose(rows['positions'].slice(0, 2 * count), frame.positions);
  expectClose(rows['mass'].slice(0, count), frame.atomMass);
  if (count === 0) {
    for (const name of Object.values(CROSS_PLAN)) {
      expect(rows[name]).toEqual(name === CROSS_PLAN.epsilon ? [NaN] : [NaN, NaN]);
    }
    expect(rows['raster-validity']).toEqual([0, 0]);
  } else {
    expectClose(rows['mass-diagnostics'], [1, 0, 0, 1]);
    expect(rows['invalid-count']).toEqual([frame.invalidCount]);
    if (count === 1) {
      expect(rows[CROSS_PLAN.sourceLogMass]).toEqual([MASKED_LOG, 0]);
      expect(rows[CROSS_PLAN.targetLogMass]).toEqual([0, MASKED_LOG]);
      expectClose(rows[SOLVER.output.divergence], [4]);
      expectClose(rows[SOLVER.output.components], [4, 0, 0]);
      expectClose(rows[SOLVER.output.marginalError], [0]);
    } else {
      const logHalf = Math.log(0.5);
      expectClose(rows[CROSS_PLAN.sourceLogMass], [logHalf, logHalf]);
      expectClose(rows[CROSS_PLAN.targetLogMass], [logHalf, logHalf]);
      if (frame.converged) {
        // At fixed epsilon both initial target potentials are -epsilon log(K * a), and
        // the next source update leaves its initial zero potentials unchanged.
        const targetPotential = -Math.log(0.5 * (1 + Math.exp(-4)));
        expectClose(rows[CROSS_PLAN.sourcePotential], [0, 0]);
        expectClose(rows[CROSS_PLAN.targetPotential], [targetPotential, targetPotential]);
        expectClose(rows[SOLVER.output.divergence], [0]);
        expectClose(rows[SOLVER.output.components], [
          targetPotential,
          targetPotential,
          targetPotential
        ]);
        expectClose(rows[SOLVER.output.marginalError], [0]);
      }
    }
  }
}

it('matches live factors from named and direct GPU composition on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const direct = await getDirectFrames(device);
  const named = await getNamedFrames(device);
  const resident = await getResidentFrames(device, CROSS_PLAN_FRAMES, SOLVER);
  const legacy = await getResidentFrames(device, CROSS_PLAN_FRAMES, {
    ...SOLVER,
    output: {...SOLVER.output, crossPlan: undefined}
  });
  for (const [index, frame] of CROSS_PLAN_FRAMES.entries()) {
    expectFrame(named[index], frame);
    const count = frame.atomMass.length;
    for (const name of OUTPUT_NAMES) {
      const length =
        name === 'positions'
          ? 2 * count
          : ['mass', 'source-rows', 'target-rows'].includes(name)
            ? count
            : direct[index][name].length;
      expect(named[index][name].slice(0, length), `${frame.name}: ${name}`).toEqual(
        direct[index][name].slice(0, length)
      );
      if (!CROSS_PLAN_OUTPUT_NAMES.has(name)) {
        expect(
          resident[index].rows[name].slice(0, length),
          `${frame.name}, same submission: ${name}`
        ).toEqual(direct[index][name].slice(0, length));
      }
    }
    expect(resident[index].legacyWords, frame.name).toEqual(legacy[index].legacyWords);
  }
});

it('publishes the asymmetric provisional coupling after one GPU iteration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [{rows}] = await getResidentFrames(device, [PROVISIONAL_FRAME], {
    ...SOLVER,
    maximumIterations: 1
  });
  expect(rows[SOLVER_STATUS.converged]).toEqual([0]);
  expect(rows[SOLVER_STATUS.iterationLimitReached]).toEqual([1]);
  expect(rows[SOLVER_STATUS.iterationCount]).toEqual([1]);
  expect(rows['complete']).toEqual([0]);
  expect(rows['count']).toEqual([4]);
  expect(rows['source-rows']).toEqual(PROVISIONAL_FRAME.sourceRows);
  expect(rows['target-rows']).toEqual(PROVISIONAL_FRAME.targetRows);
  expectClose(rows['positions'], PROVISIONAL_FRAME.positions);
  expectClose(rows['mass'], PROVISIONAL_FRAME.atomMass);
  const masses = rows['mass'];
  const targetResidual =
    Math.abs(masses[0] + masses[2] - 0.75) + Math.abs(masses[1] + masses[3] - 0.25);
  expect(targetResidual).toBeGreaterThan(0.2);
  expectClose(rows['mass-diagnostics'], [1, 0, PROVISIONAL_FRAME.targetResidual, 1]);
  expectClose([targetResidual], [PROVISIONAL_FRAME.targetResidual]);
});

it('feeds the named morph operation from CPU Sinkhorn', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const named = await getNamedFrames(device, CPUSinkhornDivergenceOperation);
  for (const [index, frame] of CROSS_PLAN_FRAMES.entries()) expectFrame(named[index], frame);
});
