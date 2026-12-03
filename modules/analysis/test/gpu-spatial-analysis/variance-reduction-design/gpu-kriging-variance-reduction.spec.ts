// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  CPUKrigingVarianceReductionOperation,
  GPUKrigingVarianceReduction,
  GPUKrigingVarianceReductionOperation,
  getGPUKrigingVarianceReductionParameterValues,
  GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH,
  type KrigingVarianceReductionOperationProps
} from '../../../src/gpu-spatial-analysis/variance-reduction-design/index';
import {GPULocalKriging} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {
  DUPLICATE_DESIGN,
  KNOWN_TARGET_DESIGN,
  LARGE_NOISE_DESIGN,
  LARGE_SILL_TAIL_DESIGN,
  NEAR_DUPLICATE_DESIGN,
  NOISY_DESIGN,
  SMALL_PIVOT_DESIGN,
  refactorVarianceDesign,
  type VarianceDesign
} from './variance-reduction-reference';

const UNWRITTEN_GAIN = -777;
const UNWRITTEN_ROW = 123456;
const MISSING_ROW = 0xffffffff;

function createDesignGraph(device: Device, design: VarianceDesign) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];

  function bind<Format extends 'float32x2' | 'float32' | 'uint32'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array,
    components = 1
  ) {
    const buffer = createOutputBuffer(device, values.length);
    buffers.push(buffer);
    if (values.length) buffer.write(values);
    const view = importGraphBuffer(graph, id, buffer, format, values.length / components);
    return {buffer, view};
  }

  const observations = bind(
    'observations',
    'float32x2',
    Float32Array.from(design.observations.flat()),
    2
  );
  const candidates = bind(
    'candidates',
    'float32x2',
    Float32Array.from(design.candidates.flat()),
    2
  );
  const targets = bind('targets', 'float32x2', Float32Array.from(design.targets.flat()), 2);
  const scores = bind(
    'scores',
    'float32',
    new Float32Array(design.candidates.length + 1).fill(UNWRITTEN_GAIN)
  );
  const selected = bind(
    'selected',
    'uint32',
    new Uint32Array(design.maximumIterations + 1).fill(UNWRITTEN_ROW)
  );
  const gains = bind(
    'gains',
    'float32',
    new Float32Array(design.maximumIterations + 1).fill(UNWRITTEN_GAIN)
  );
  const validity = bind('validity', 'uint32', new Uint32Array(1));
  const iterations = bind('iteration-count', 'uint32', new Uint32Array(1));
  const converged = bind('converged', 'uint32', new Uint32Array(1));
  const limit = bind('iteration-limit', 'uint32', new Uint32Array(1));
  const parameters = new GPUParameterBuffer(device, {
    id: 'variance-reduction-parameters',
    format: 'float32',
    length: GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH,
    values: packDesignParameters(design)
  });

  try {
    graph.add(
      new GPUKrigingVarianceReduction({
        observationPositions: observations.view,
        candidatePositions: candidates.view,
        targetPositions: targets.view,
        parameters: parameters.importToGraph(graph),
        maximumIterations: design.maximumIterations,
        output: {
          varianceReduction: scores.view,
          selectedCandidateRows: selected.view,
          selectedVarianceReduction: gains.view,
          validity: validity.view,
          status: {
            iterationCount: iterations.view,
            converged: converged.view,
            iterationLimitReached: limit.view
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      observations: observations.buffer,
      parameters,
      async submit() {
        submitGraph(device, compiled, undefined);
        return {
          scores: await readFloat32(scores.buffer),
          selected: await readUint32(selected.buffer),
          gains: await readFloat32(gains.buffer),
          validity: (await readUint32(validity.buffer))[0],
          iterations: (await readUint32(iterations.buffer))[0],
          converged: (await readUint32(converged.buffer))[0],
          limit: (await readUint32(limit.buffer))[0]
        };
      },
      destroy() {
        compiled.destroy();
        parameters.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

function compareWithReference(
  result: Awaited<ReturnType<ReturnType<typeof createDesignGraph>['submit']>>,
  design: VarianceDesign
) {
  const expected = refactorVarianceDesign(design);
  for (const [index, gain] of expected.initialGains.entries()) {
    expect(Number.isFinite(result.scores[index])).toBe(true);
    expect(Math.abs(result.scores[index] - gain)).toBeLessThanOrEqual(2e-5 * Math.max(1, gain));
  }
  for (const [index, gain] of expected.selectedGains.entries()) {
    expect(Number.isFinite(result.gains[index])).toBe(true);
    expect(Math.abs(result.gains[index] - gain)).toBeLessThanOrEqual(2e-5 * Math.max(1, gain));
  }
  const unused = design.maximumIterations - expected.selectedRows.length;
  expect(result.selected).toEqual([
    ...expected.selectedRows,
    ...new Array(unused).fill(MISSING_ROW),
    UNWRITTEN_ROW
  ]);
  expect(result.gains.slice(expected.selectedRows.length, design.maximumIterations)).toEqual(
    new Array(unused).fill(NaN)
  );
  expect(result.gains[design.maximumIterations]).toBe(UNWRITTEN_GAIN);
  expect(result.scores[design.candidates.length]).toBe(UNWRITTEN_GAIN);
  expect(result.validity).toBe(1);
  expect(result.iterations).toBe(expected.selectedRows.length);
  expect(result.converged).toBe(Number(expected.converged));
  expect(result.limit).toBe(Number(!expected.converged));
}

function packDesignParameters(design: VarianceDesign): Float32Array {
  return getGPUKrigingVarianceReductionParameterValues(
    {...design, model: design.model ?? 'gaussian'},
    design.measurementErrorVariance
  );
}

it.each([
  {name: 'noiseless duplicates and a far candidate', design: DUPLICATE_DESIGN},
  {name: 'a change in ranking beyond exact duplicates', design: NEAR_DUPLICATE_DESIGN},
  {name: 'independent repeat measurement error', design: NOISY_DESIGN},
  {name: 'a known target beside a nearly singular observation pair', design: KNOWN_TARGET_DESIGN},
  {
    name: 'a process nugget at an already observed coordinate',
    design: {...NOISY_DESIGN, nugget: 1, measurementErrorVariance: 0}
  },
  {
    name: 'a one-pick budget with unresolved gain',
    design: {...DUPLICATE_DESIGN, maximumIterations: 1}
  },
  {
    name: 'zero picks and no prior observations',
    design: {...NOISY_DESIGN, observations: [], maximumIterations: 0}
  }
])('matches full float64 refactorization with $name', async ({design}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createDesignGraph(device, design);
  try {
    compareWithReference(await fixture.submit(), design);
  } finally {
    fixture.destroy();
  }
});

it('reports an unresolved near-observation candidate without certifying convergence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createDesignGraph(device, SMALL_PIVOT_DESIGN);
  try {
    expect(refactorVarianceDesign(SMALL_PIVOT_DESIGN).initialGains[0]).toBeCloseTo(0.335, 3);
    const result = await fixture.submit();
    expect(result.scores[0]).toBeNaN();
    expect(result.selected[0]).toBe(MISSING_ROW);
    expect(result.gains[0]).toBeNaN();
    expect([result.validity, result.iterations, result.converged, result.limit]).toEqual([
      0, 0, 0, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {design: LARGE_NOISE_DESIGN, expected: 1e30 / (1e38 + 1e15)},
  {design: LARGE_SILL_TAIL_DESIGN, expected: 1e25 * Math.exp(-54)}
])('preserves a positive score and pick when normalization makes the covariance tiny', async ({
  design,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createDesignGraph(device, design);
  try {
    const result = await fixture.submit();
    compareWithReference(result, design);
    for (const gain of [result.scores[0], result.gains[0]]) {
      expect(gain).toBeGreaterThan(0);
      expect(Math.abs(gain / expected - 1)).toBeLessThan(2e-5);
    }
    expect(result.selected[0]).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it.each([
  'spherical',
  'exponential',
  'matern-3/2',
  'matern-5/2'
] as const)('scores a distinct target with the %s covariance model', async model => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const design: VarianceDesign = {
    ...LARGE_SILL_TAIL_DESIGN,
    model,
    sill: 2,
    candidates:
      model === 'spherical'
        ? [
            [0.5, 0],
            [1.5, 0]
          ]
        : [[0.5, 0]]
  };
  const fixture = createDesignGraph(device, design);
  try {
    compareWithReference(await fixture.submit(), design);
  } finally {
    fixture.destroy();
  }
});

async function predictVariance(
  device: Device,
  design: VarianceDesign,
  sites: VarianceDesign['observations']
): Promise<number> {
  const graph = new GPUCommandGraph(device);
  const positions = createInputBuffer(device, Float32Array.from(sites.flat()));
  const observations = createInputBuffer(
    device,
    Float32Array.from(sites.flatMap(() => [0, design.measurementErrorVariance ?? 0, 0, 1]))
  );
  const supports = createInputBuffer(device, Float32Array.from(design.targets.flat()));
  const values = createOutputBuffer(device, 4);
  const status = createOutputBuffer(device, 1);
  try {
    graph.add(
      new GPULocalKriging({
        positions: importGraphBuffer(graph, 'positions', positions, 'float32x2', sites.length),
        observations: importGraphBuffer(
          graph,
          'observations',
          observations,
          'float32x4',
          sites.length
        ),
        supports: importGraphBuffer(graph, 'supports', supports, 'float32x2', 1),
        output: {
          values: importGraphBuffer(graph, 'values', values, 'float32x4', 1),
          status: importGraphBuffer(graph, 'status', status, 'uint32', 1)
        },
        mode: 'simple',
        neighborCount: sites.length,
        covariance: {...design, model: design.model ?? 'gaussian'}
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readUint32(status)).toEqual([0]);
      return (await readFloat32(values))[1];
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [positions, observations, supports, values, status]) buffer.destroy();
  }
}

const PROCESS_NUGGET_DESIGN = {
  ...NOISY_DESIGN,
  candidates: [
    [0, 0],
    [0.5, 0]
  ],
  targets: [[0.5, 0]],
  nugget: 1,
  measurementErrorVariance: 0,
  maximumIterations: 1
} as const satisfies VarianceDesign;

it.each([
  {name: 'a process nugget', design: PROCESS_NUGGET_DESIGN, picked: 1},
  {name: 'a noisy repeat', design: {...NOISY_DESIGN, maximumIterations: 1}, picked: 0}
])('matches GPULocalKriging before-and-after variance for $name', async ({design, picked}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createDesignGraph(device, design);
  try {
    const result = await fixture.submit();
    compareWithReference(result, design);
    const before = await predictVariance(device, design, design.observations);
    const after = await predictVariance(device, design, [
      ...design.observations,
      design.candidates[picked]
    ]);
    expect(result.selected[0]).toBe(picked);
    if (design.measurementErrorVariance === 0) expect(result.scores[0]).toBe(0);
    expect(result.gains[0]).toBeCloseTo(before - after, 5);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {name: 'a valid design', design: DUPLICATE_DESIGN},
  {
    name: 'singular observations',
    design: {
      ...DUPLICATE_DESIGN,
      observations: [
        [0, 0],
        [0, 0]
      ]
    } as VarianceDesign
  }
])('runs GPU and CPU operation forms on the same graph values for $name', async ({design}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props: KrigingVarianceReductionOperationProps = {
    observationPositions: 'observations',
    candidatePositions: 'candidates',
    targetPositions: 'targets',
    parameters: 'parameters',
    observationCount: design.observations.length,
    candidateCount: design.candidates.length,
    targetCount: design.targets.length,
    maximumIterations: design.maximumIterations,
    output: {
      varianceReduction: 'initial-gains',
      selectedCandidateRows: 'selected',
      selectedVarianceReduction: 'selected-gains',
      validity: 'validity',
      status: {iterationCount: 'iterations', converged: 'converged', iterationLimitReached: 'limit'}
    }
  };
  const inputs: Record<string, OperationGraphInput> = {
    observations: {format: 'float32x2', values: Float32Array.from(design.observations.flat())},
    candidates: {format: 'float32x2', values: Float32Array.from(design.candidates.flat())},
    targets: {format: 'float32x2', values: Float32Array.from(design.targets.flat())},
    parameters: {
      format: 'float32',
      values: packDesignParameters(design)
    }
  };
  const outputs = [
    'initial-gains',
    'selected',
    'selected-gains',
    'validity',
    'iterations',
    'converged',
    'limit'
  ];
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new CPUKrigingVarianceReductionOperation(props)]
  });
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new GPUKrigingVarianceReductionOperation(props)]
  });
  for (const output of outputs) {
    const expected = Array.from(cpu[output], value =>
      cpu[output] instanceof Float32Array && Number.isFinite(value)
        ? expect.closeTo(value, 4)
        : value
    );
    expect(Array.from(gpu[output]), output).toEqual(expected);
  }
});

it('replays updated covariance and rewrites results after bad observations or singular conditioning', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createDesignGraph(device, DUPLICATE_DESIGN);
  const noisy = {
    ...DUPLICATE_DESIGN,
    nugget: 0.25,
    measurementErrorVariance: 0.5,
    sill: 2,
    range: 1
  };
  const writeModel = (design: VarianceDesign) =>
    fixture.parameters.write(packDesignParameters(design));

  try {
    compareWithReference(await fixture.submit(), DUPLICATE_DESIGN);
    writeModel(noisy);
    compareWithReference(await fixture.submit(), noisy);
    writeModel(DUPLICATE_DESIGN);
    for (const invalidObservations of [
      [0, 0, NaN, 1],
      [0, 0, 0, 0]
    ]) {
      fixture.observations.write(Float32Array.from(invalidObservations));
      const result = await fixture.submit();
      expect(result.scores).toEqual([
        ...new Array(DUPLICATE_DESIGN.candidates.length).fill(NaN),
        UNWRITTEN_GAIN
      ]);
      expect(result.selected).toEqual([
        ...new Array(DUPLICATE_DESIGN.maximumIterations).fill(MISSING_ROW),
        UNWRITTEN_ROW
      ]);
      expect(result.gains).toEqual([
        ...new Array(DUPLICATE_DESIGN.maximumIterations).fill(NaN),
        UNWRITTEN_GAIN
      ]);
      expect([result.validity, result.iterations, result.converged, result.limit]).toEqual([
        0, 0, 0, 0
      ]);
    }
    fixture.observations.write(Float32Array.from(DUPLICATE_DESIGN.observations.flat()));
    compareWithReference(await fixture.submit(), DUPLICATE_DESIGN);
  } finally {
    fixture.destroy();
  }
});
