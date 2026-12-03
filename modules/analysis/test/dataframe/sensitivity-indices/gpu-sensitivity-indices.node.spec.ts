// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  createGPUSensitivityMorrisDesign,
  createGPUSensitivitySaltelliDesign,
  getGPUSensitivityMorrisParameterValues,
  getGPUSensitivitySobolParameterValues,
  GPUSensitivityIndices,
  runGPUSensitivityDesign,
  type GPUSensitivityMorrisProps,
  type GPUSensitivitySaltelliDesignProps,
  type GPUSensitivitySobolProps
} from '../../../src/dataframe-analysis/sensitivity-indices/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  createOutputBuffer,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateDesign,
  evaluateIshigami,
  getReferenceBootstrapRows,
  referenceMorris,
  referenceSobol,
  referenceSobolWithRows
} from './sensitivity-reference';

const SEED = [189, 77] as const;

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  const view = <Format extends 'float32' | 'uint32' | 'sint32'>(format: Format, length: number) =>
    createTransientView(graph, `fixture-${nextView++}`, format, length);
  const sobol: GPUSensitivitySobolProps = {
    method: 'sobol',
    baseSampleCount: 71,
    resampleCount: 5,
    parameterCount: 2,
    columnCount: 2,
    modelOutputs: view('float32', 71 * 4 * 2),
    parameters: view('uint32', 2),
    output: {
      firstOrder: view('float32', 4),
      totalOrder: view('float32', 4),
      firstOrderConfidence: view('float32', 4),
      totalOrderConfidence: view('float32', 4),
      confidenceValidity: view('uint32', 4),
      validity: view('uint32', 4),
      status: {complete: view('uint32', 1)}
    }
  };
  const morris: GPUSensitivityMorrisProps = {
    method: 'morris',
    trajectoryCount: 71,
    parameterCount: 2,
    columnCount: 2,
    modelOutputs: view('float32', 71 * 3 * 2),
    parameters: view('float32', 1),
    steps: view('sint32', 71 * 2),
    output: {
      mu: view('float32', 4),
      muStar: view('float32', 4),
      sigma: view('float32', 4),
      validity: view('uint32', 4),
      status: {complete: view('uint32', 1)}
    }
  };
  return {device, graph, view, sobol, morris};
}

it('refuses invalid construction counts, packed layouts, destinations and aliases', () => {
  const {device, graph, view, sobol, morris} = makeFixture();
  try {
    const {output} = sobol;
    const checkSobol = (overrides: object, diagnostic: string) =>
      expect(() => Reflect.construct(GPUSensitivityIndices, [{...sobol, ...overrides}])).toThrow(
        `GPUSensitivityIndices ${diagnostic}`
      );
    checkSobol({method: 'other'}, 'method must be sobol or morris');
    checkSobol({parameterCount: 65}, 'parameterCount must be an integer in [1, 64]');
    checkSobol({columnCount: 0}, 'columnCount must be an integer in [1, 262144]');
    checkSobol(
      {parameterCount: 2, columnCount: 262_144},
      'parameterCount * columnCount must be at most 262144'
    );
    checkSobol({baseSampleCount: 1}, 'baseSampleCount must be an integer in [2, 262144]');
    checkSobol({resampleCount: 257}, 'resampleCount must be an integer in [0, 256]');
    checkSobol({resampleCount: 1}, 'resampleCount must be zero or at least two');
    checkSobol(
      {baseSampleCount: 262_144, columnCount: 17},
      'sampleCount * columnCount must be at most 16777216'
    );
    checkSobol(
      {baseSampleCount: 262_144, resampleCount: 256},
      'reduction contribution count must be at most 33554432'
    );
    checkSobol({parameters: view('uint32', 1)}, 'parameters must have 2 rows');
    checkSobol(
      {parameters: view('float32', 2)},
      'parameters must be packed, uint32-aligned uint32 GPU data'
    );
    checkSobol({modelOutputs: view('float32', 1)}, 'modelOutputs must have 568 rows');
    checkSobol(
      {modelOutputs: view('uint32', 568)},
      'modelOutputs must be packed, uint32-aligned float32 GPU data'
    );
    checkSobol({output: null}, 'output must contain Sobol destinations');
    checkSobol({output: {...output, firstOrder: undefined}}, 'output.firstOrder must be a view');
    checkSobol(
      {output: {...output, confidenceValidity: view('float32', 4)}},
      'output.confidenceValidity must be packed'
    );
    checkSobol({output: {...output, status: null}}, 'output.status must contain complete');
    checkSobol(
      {output: {...output, status: {complete: view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    );
    checkSobol(
      {output: {...output, status: {...output.status, overflow: view('uint32', 1)}}},
      'output.status.overflow has no writer'
    );
    expect(
      () =>
        new GPUSensitivityIndices({...sobol, output: {...output, totalOrder: output.firstOrder}})
    ).toThrow(/GPUSensitivityIndices.*aligned binding byte ranges must not overlap/);
    const prefix = graph.createDataView(sobol.modelOutputs.buffer, {format: 'float32', length: 4});
    expect(
      () => new GPUSensitivityIndices({...sobol, output: {...output, totalOrder: prefix}})
    ).toThrow(/GPUSensitivityIndices.*output.totalOrder conflicts with modelOutputs/);

    const flagsBuffer = view('uint32', 65).buffer;
    const flags = graph.createDataView(flagsBuffer, {format: 'uint32', length: 4});
    const completion = graph.createDataView(flagsBuffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    checkSobol(
      {
        output: {...output, confidenceValidity: flags, status: {complete: completion}}
      },
      'output.status.complete must not share a buffer with read-only output.confidenceValidity'
    );

    const sharedPointValidity = {
      ...sobol,
      output: {...output, validity: flags, status: {complete: completion}}
    };
    expect(() => new GPUSensitivityIndices(sharedPointValidity)).not.toThrow();
    checkSobol(
      {...sharedPointValidity, resampleCount: 0},
      'output.status.complete must not share a buffer with read-only output.validity'
    );

    const checkMorris = (overrides: object, diagnostic: string) =>
      expect(() => Reflect.construct(GPUSensitivityIndices, [{...morris, ...overrides}])).toThrow(
        `GPUSensitivityIndices ${diagnostic}`
      );
    checkMorris({trajectoryCount: 1}, 'trajectoryCount must be an integer in [2, 262144]');
    checkMorris(
      {parameters: view('uint32', 1)},
      'parameters must be packed, uint32-aligned float32 GPU data'
    );
    checkMorris(
      {steps: view('uint32', 142)},
      'steps must be packed, uint32-aligned sint32 GPU data'
    );
    checkMorris({steps: view('sint32', 2)}, 'steps must have 142 rows');
    checkMorris({output: null}, 'output must contain Morris destinations');
    checkMorris(
      {output: {...morris.output, sigma: view('float32', 2)}},
      'output.sigma must have 4 rows'
    );
  } finally {
    device.destroy();
  }
});

it('requires one graph handle for disjoint Sobol outputs in the same physical buffer', () => {
  const {device, graph, sobol} = makeFixture();
  const descriptor = {byteLength: 512, usage: Buffer.STORAGE};
  const buffer = device.createBuffer(descriptor);
  try {
    const firstHandle = graph.importBuffer({...descriptor, id: 'sobol-first-import'}, buffer);
    const secondHandle = graph.importBuffer({...descriptor, id: 'sobol-second-import'}, buffer);
    const firstOrder = graph.createDataView(firstHandle, {format: 'float32', length: 4});
    const construct = (handle: typeof firstHandle) =>
      new GPUSensitivityIndices({
        ...sobol,
        output: {
          ...sobol.output,
          firstOrder,
          totalOrder: graph.createDataView(handle, {format: 'float32', length: 4, byteOffset: 256})
        }
      });
    expect(() => construct(secondHandle)).toThrow(
      'GPUSensitivityIndices output.totalOrder and output.firstOrder must use one graph handle for the same writable physical buffer'
    );
    expect(() => construct(firstHandle)).not.toThrow();
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('captures graph topology and declares bounded WGSL for both methods and interval modes', () => {
  const {device, graph, sobol, morris} = makeFixture();
  try {
    const initialOutput = sobol.output.firstOrder;
    const withIntervals = new GPUSensitivityIndices(sobol);
    const withoutIntervals = new GPUSensitivityIndices({
      ...sobol,
      resampleCount: 0,
      id: 'no-intervals'
    });
    const screening = new GPUSensitivityIndices({...morris, id: 'screening'});
    sobol.resampleCount = 0;
    sobol.columnCount = 33;
    sobol.output.firstOrder = morris.output.mu;
    for (const contributor of [withIntervals, withoutIntervals, screening]) {
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const kernels = getParsedKernelSources(nodes).configurations;
      expect(kernels.length).toBe(nodes.length);
      for (const {id, source, constants} of kernels) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
      if (contributor === withIntervals) {
        expect(kernels.some(kernel => kernel.id.includes('bootstrap-draws'))).toBe(true);
        expect(kernels.some(kernel => kernel.id.includes('sobol-1'))).toBe(true);
        expect(
          nodes.some(node =>
            node.resources?.some(use => 'buffer' in use && use.buffer === initialOutput)
          )
        ).toBe(true);
      }
      if (contributor === withoutIntervals) {
        expect(kernels.some(kernel => kernel.id.includes('bootstrap-draws'))).toBe(false);
      }
    }
  } finally {
    device.destroy();
  }
});

it('bounds all 262144 result rows, including the upstream completion reduction', () => {
  const {device, graph, view, sobol} = makeFixture();
  try {
    const columnCount = 262_144;
    const contributor = new GPUSensitivityIndices({
      ...sobol,
      parameterCount: 1,
      baseSampleCount: 2,
      columnCount,
      resampleCount: 0,
      modelOutputs: view('float32', columnCount * 6),
      output: {
        firstOrder: view('float32', columnCount),
        totalOrder: view('float32', columnCount),
        firstOrderConfidence: view('float32', columnCount),
        totalOrderConfidence: view('float32', columnCount),
        confidenceValidity: view('uint32', columnCount),
        validity: view('uint32', columnCount),
        status: sobol.output.status
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    expect(
      nodes.filter(node => node.id?.startsWith('GPUSensitivityIndices-complete'))
    ).toHaveLength(4);
  } finally {
    device.destroy();
  }
});

it('generates deterministic, bounded independent Saltelli pairs and exact one-column hybrids', () => {
  const props: GPUSensitivitySaltelliDesignProps = {
    baseSampleCount: 6,
    bounds: [
      [-2, 3],
      [4, 8]
    ],
    seed: SEED
  };
  const design = createGPUSensitivitySaltelliDesign(props);
  expect(design.values).toEqual(createGPUSensitivitySaltelliDesign(props).values);
  expect(design.values).not.toEqual(
    createGPUSensitivitySaltelliDesign({...props, seed: [SEED[0], 78]}).values
  );
  expect(design.sampleCount).toBe(24);
  for (let baseRow = 0; baseRow < design.baseSampleCount; baseRow++) {
    const [
      firstStart,
      firstEnd,
      hybridStart,
      hybridEnd,
      otherStart,
      otherEnd,
      secondStart,
      secondEnd
    ] = design.values.subarray(baseRow * 8, baseRow * 8 + 8);
    expect([hybridStart, hybridEnd, otherStart, otherEnd]).toEqual([
      secondStart,
      firstEnd,
      firstStart,
      secondEnd
    ]);
    for (const value of [firstStart, secondStart]) {
      expect(value).toBeGreaterThanOrEqual(-2);
      expect(value).toBeLessThanOrEqual(3);
    }
    for (const value of [firstEnd, secondEnd]) {
      expect(value).toBeGreaterThanOrEqual(4);
      expect(value).toBeLessThanOrEqual(8);
    }
    expect(firstStart).not.toBe(secondStart);
  }
});

it('refuses malformed design inputs and enforces the batch budget before invoking the adapter', async () => {
  const props: GPUSensitivitySaltelliDesignProps = {
    baseSampleCount: 2,
    bounds: [[0, 1]],
    seed: SEED
  };
  expect(() => createGPUSensitivitySaltelliDesign({...props, bounds: []})).toThrow(
    'GPUSensitivityIndices bounds.length'
  );
  expect(() => createGPUSensitivitySaltelliDesign({...props, bounds: [[1, 0]]})).toThrow(
    'GPUSensitivityIndices bounds[0] must have minimum < maximum'
  );
  expect(() => createGPUSensitivitySaltelliDesign({...props, bounds: [[NaN, 0]]})).toThrow(
    'GPUSensitivityIndices bounds[0].minimum'
  );
  expect(() => createGPUSensitivitySaltelliDesign({...props, bounds: [[0, Infinity]]})).toThrow(
    'GPUSensitivityIndices bounds[0].maximum'
  );
  expect(() => createGPUSensitivitySaltelliDesign({...props, baseSampleCount: 1})).toThrow(
    'GPUSensitivityIndices baseSampleCount'
  );
  expect(() =>
    createGPUSensitivitySaltelliDesign({
      ...props,
      baseSampleCount: 262_144,
      bounds: Array(64).fill([0, 1])
    })
  ).toThrow('GPUSensitivityIndices design matrix element count');
  expect(() => getGPUSensitivitySobolParameterValues([-1, 0])).toThrow(
    'GPUSensitivityIndices seed[0]'
  );
  expect(() => getGPUSensitivitySobolParameterValues([0, 2 ** 32])).toThrow(
    'GPUSensitivityIndices seed[1]'
  );
  const morris = {bounds: props.bounds, seed: SEED, trajectoryCount: 3, levelCount: 4};
  expect(() => createGPUSensitivityMorrisDesign({...morris, trajectoryCount: 1})).toThrow(
    'GPUSensitivityIndices trajectoryCount'
  );
  expect(() => createGPUSensitivityMorrisDesign({...morris, levelCount: 1})).toThrow(
    'GPUSensitivityIndices levelCount must be an integer'
  );
  expect(() => createGPUSensitivityMorrisDesign({...morris, levelCount: 3})).toThrow(
    'GPUSensitivityIndices levelCount must be even'
  );
  expect(() => createGPUSensitivityMorrisDesign({...morris, delta: 0.5})).toThrow(
    'GPUSensitivityIndices delta must be in (0, 1]'
  );
  expect(() =>
    createGPUSensitivityMorrisDesign({
      ...morris,
      bounds: [[1, 1 + Number.EPSILON]],
      delta: 1 / 3
    })
  ).toThrow('GPUSensitivityIndices bounds[0] must distinguish a normalized delta step in float64');
  expect(() => getGPUSensitivityMorrisParameterValues(Number.MIN_VALUE)).toThrow(
    'GPUSensitivityIndices delta must be in (0, 1]'
  );

  const device = createNullWebGPUDevice();
  const design = createGPUSensitivitySaltelliDesign(props);
  const modelOutputs = createOutputBuffer(device, design.sampleCount);
  const adapter = {addNodes: vi.fn(), setParameters: vi.fn()};
  const run = {
    device,
    design,
    adapter,
    columnCount: 1,
    maximumSampleCount: design.sampleCount - 1,
    batchSize: 2,
    modelOutputs
  };
  try {
    await expect(runGPUSensitivityDesign(run)).rejects.toThrow(
      'GPUSensitivityIndices design.sampleCount must be an integer in [1, 5]'
    );
    await expect(runGPUSensitivityDesign({...run, batchSize: 0})).rejects.toThrow(
      'GPUSensitivityIndices batchSize must be an integer'
    );
    expect(adapter.addNodes).not.toHaveBeenCalled();
    expect(adapter.setParameters).not.toHaveBeenCalled();
  } finally {
    modelOutputs.destroy();
    device.destroy();
  }
});

it('rejects a Morris move that collapses only at interior float64 lattice levels', () => {
  expect(() =>
    createGPUSensitivityMorrisDesign({
      bounds: [[1, 1 + 3 * Number.EPSILON]],
      trajectoryCount: 32,
      levelCount: 6,
      delta: 0.2,
      seed: SEED
    })
  ).toThrow('GPUSensitivityIndices bounds[0] must distinguish each sampled delta step in float64');
});

it('matches a hand-derived full-column-centered Saltelli/Jansen example', () => {
  const design = {parameterCount: 1, baseSampleCount: 2, sampleCount: 6};
  const outputs = Float64Array.of(1, 3, 3, 2, 4, 4);
  const result = referenceSobol(design, outputs, 1, 0, SEED);
  expect(result.firstOrder[0]).toBeCloseTo(16 / 15, 12);
  expect(result.totalOrder[0]).toBeCloseTo(8 / 5, 12);
  expect(result.validity).toEqual([1]);
  expect(result.confidenceValidity).toEqual([0]);
  const shifted = referenceSobol(
    design,
    outputs.map(value => 3 * value + 100),
    1,
    0,
    SEED
  );
  expect(shifted.firstOrder[0]).toBeCloseTo(result.firstOrder[0], 12);
  expect(shifted.totalOrder[0]).toBeCloseTo(result.totalOrder[0], 12);
});

it('distinguishes Ishigami and a shifted linear response that depends on the fourth parameter', () => {
  const design = createGPUSensitivitySaltelliDesign({
    baseSampleCount: 16384,
    bounds: [
      [-Math.PI, Math.PI],
      [-Math.PI, Math.PI],
      [-Math.PI, Math.PI],
      [0, 1]
    ],
    seed: SEED
  });
  const outputs = Float32Array.from(
    evaluateDesign(design, 2, (parameters, column) =>
      column === 0 ? evaluateIshigami(parameters) : 1024 + 3 * parameters[3]
    )
  );
  const result = referenceSobol(design, outputs, 2, 8, SEED);
  // Ishigami (a=7, b=0.1): x3 appears only in its interaction with x1.
  const first = [0.313905, 0.442411, 0, 0];
  const total = [0.557589, 0.442411, 0.243684, 0];
  for (let parameter = 0; parameter < design.parameterCount; parameter++) {
    const index = 2 * parameter;
    const linear = Number(parameter === 3);
    expect(Math.abs(result.firstOrder[index] - first[parameter])).toBeLessThan(0.035);
    expect(Math.abs(result.totalOrder[index] - total[parameter])).toBeLessThan(0.035);
    expect(Math.abs(result.firstOrder[index + 1] - linear)).toBeLessThan(0.035);
    expect(Math.abs(result.totalOrder[index + 1] - linear)).toBeLessThan(0.035);
  }
  expect(result.firstOrder[6]).toBe(0);
  expect(result.totalOrder[6]).toBe(0);
  expect(result.confidenceValidity).toEqual(Array(8).fill(1));
});

it('includes a constant bootstrap draw in the SALib v1.6.0 half-widths', () => {
  const shape = {baseSampleCount: 2, parameterCount: 1, sampleCount: 6};
  const values = Float64Array.of(0, 0, 0, 1, 1.5, 1);
  // The first draw has zero pooled variance; the second reproduces the full design.
  const result = referenceSobolWithRows(shape, values, 1, [
    [0, 0],
    [0, 1]
  ]);
  expect(result.validity).toEqual([1]);
  expect(result.firstOrder[0]).toBeCloseTo(5 / 12, 12);
  expect(result.totalOrder[0]).toBeCloseTo(1 / 4, 12);
  expect(result.confidenceValidity).toEqual([1]);
  expect(result.firstOrderConfidence[0]).toBeCloseTo(
    (1.959963984540054 * 5) / (12 * Math.SQRT2),
    12
  );
  expect(result.totalOrderConfidence[0]).toBeCloseTo(1.959963984540054 / (4 * Math.SQRT2), 12);
  // The fixed seed in the headless replay must also exercise a repeated-row draw.
  expect(getReferenceBootstrapRows(2, 8, SEED).some(([first, second]) => first === second)).toBe(
    true
  );
});

it('returns SALib zeros for positive pooled variance below the normalized cutoff', () => {
  const shape = {baseSampleCount: 2, parameterCount: 2, sampleCount: 8};
  const values = Float64Array.of(0, 0, 2 ** 30, 0, 1, 1, 2 ** 30, 1);
  // Pooled variance is 1/4 before normalization and approximately 1.16e-18 after it.
  const result = referenceSobol(shape, values, 1, 0, SEED);
  expect(result.firstOrder).toEqual([0, 0]);
  expect(result.totalOrder).toEqual([0, 0]);
  expect(result.validity).toEqual([1, 1]);
});

it('builds reproducible one-at-a-time Morris paths and recovers signed delta-scaled linear effects', () => {
  const props = {
    bounds: [
      [-1, 3],
      [10, 12],
      [0, 10]
    ] as const,
    trajectoryCount: 9,
    levelCount: 6,
    delta: 0.4,
    seed: SEED
  };
  const design = createGPUSensitivityMorrisDesign(props);
  expect(createGPUSensitivityMorrisDesign(props)).toEqual(design);
  expect(createGPUSensitivityMorrisDesign({...props, seed: [190, 77]}).values).not.toEqual(
    design.values
  );
  expect(design.sampleCount).toBe(36);
  expect(design.delta).toBe(0.4);
  expect(design.steps.some(step => step < 0)).toBe(true);
  for (let trajectory = 0; trajectory < design.trajectoryCount; trajectory++) {
    const steps = design.steps.subarray(trajectory * 3, trajectory * 3 + 3);
    expect([...steps].map(Math.abs).sort()).toEqual([1, 2, 3]);
    for (let step = 1; step <= 3; step++) {
      const previous = (trajectory * 4 + step - 1) * 3;
      for (let parameter = 0; parameter < 3; parameter++) {
        const [minimum, maximum] = props.bounds[parameter];
        const change =
          design.values[previous + 3 + parameter] - design.values[previous + parameter];
        const code = steps[parameter];
        if (Math.abs(code) === step) {
          expect(design.values[previous + 3 + parameter]).not.toBe(
            design.values[previous + parameter]
          );
          expect(Math.sign(change)).toBe(Math.sign(code));
        }
        expect(change).toBeCloseTo(
          Math.abs(code) === step ? Math.sign(code) * design.delta * (maximum - minimum) : 0,
          12
        );
        const value = design.values[previous + 3 + parameter];
        expect(value).toBeGreaterThanOrEqual(minimum);
        expect(value).toBeLessThanOrEqual(maximum);
        const latticeCoordinate =
          ((value - minimum) * (design.levelCount - 1)) / (maximum - minimum);
        expect(latticeCoordinate).toBeCloseTo(Math.round(latticeCoordinate), 12);
      }
    }
  }
  const outputs = evaluateDesign(design, 1, values => -2 * values[0] + 3 * values[1]);
  const result = referenceMorris(design, outputs, 1);
  for (const [parameter, effect] of [-8, 6, 0].entries()) {
    expect(result.mu[parameter]).toBeCloseTo(effect, 12);
    expect(result.muStar[parameter]).toBeCloseTo(Math.abs(effect), 12);
    expect(result.sigma[parameter]).toBeCloseTo(0, 12);
  }
  expect(result.validity).toEqual([1, 1, 1]);
});
