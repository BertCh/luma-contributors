// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {TypedData} from 'wgsl_reflect';
import {
  getGPUFiniteSizeLyapunovExponentParameterValues as packParameters,
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_FIELD_AXIS,
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS,
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS,
  GPU_FINITE_SIZE_LYAPUNOV_STATUS as STATUS,
  GPUFiniteSizeLyapunovExponent,
  type GPUFiniteSizeLyapunovExponentProps,
  type GPUFiniteSizeLyapunovExponentSettings
} from '../../../src/gpu-spatial-analysis/finite-size-lyapunov';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {
  computeFiniteSizeLyapunovExponentReference,
  createDoubleGyreFixture,
  makeVelocityGrid
} from './finite-size-lyapunov-reference';
import {createFSLEReviewCases} from './finite-size-lyapunov-review-cases';

const SETTINGS: GPUFiniteSizeLyapunovExponentSettings = {
  fieldPlacement: {origin: [-4, 4], cellSize: [0.25, -0.25]},
  initialSeparation: 0.5,
  separationRatio: 2,
  timeBudget: 1.25
};

function createProps(device = createNullWebGPUDevice(), seedCount = 3) {
  const graph = new GPUCommandGraph(device, {id: 'fsle-test'});
  const view = <Format extends 'float32x2' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props: GPUFiniteSizeLyapunovExponentProps = {
    id: 'fsle',
    fieldWidth: 4,
    fieldHeight: 3,
    maximumSteps: 16,
    seeds: view('seeds', 'float32x2', seedCount),
    velocitiesStart: view('start', 'float32x2', 12),
    velocitiesEnd: view('end', 'float32x2', 12),
    validityStart: view('start-validity', 'uint32', 12),
    validityEnd: view('end-validity', 'uint32', 12),
    parameters: view('parameters', 'float32', 8),
    output: {
      fsle: view('exponent', 'float32', seedCount),
      status: view('outcome', 'uint32', seedCount)
    }
  };
  return {graph, props, view};
}

it('refuses invalid shapes, context and port layouts with named limits', () => {
  const {props, view} = createProps();
  const rejects = (options: Partial<GPUFiniteSizeLyapunovExponentProps>, message: RegExp) =>
    expect(() => new GPUFiniteSizeLyapunovExponent({...props, ...options})).toThrow(message);

  rejects({fieldWidth: 0}, /^fsle fieldWidth must be an integer in \[1, 65535\]/);
  rejects(
    {fieldHeight: GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_FIELD_AXIS + 1},
    /^fsle fieldHeight must be an integer in \[1, 65535\]/
  );
  rejects(
    {fieldWidth: 8192, fieldHeight: 4096},
    /^fsle fieldWidth \* fieldHeight must be at most 16777216/
  );
  for (const maximumSteps of [0, 0.5, GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS + 1]) {
    rejects({maximumSteps}, /^fsle maximumSteps must be an integer in \[1, 2048\]/);
  }
  rejects(
    {seeds: view('too-many-seeds', 'float32x2', GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS + 1)},
    /^fsle seeds.length must be at most 16777216/
  );
  rejects(
    {seeds: view('wrong-seed-format', 'uint32', 3) as never},
    /^fsle seeds must be packed, uint32-aligned float32x2/
  );
  rejects(
    {velocitiesStart: view('wrong-start-format', 'float32', 12) as never},
    /^fsle velocitiesStart must be packed, uint32-aligned float32x2/
  );
  rejects(
    {velocitiesStart: view('short-start', 'float32x2', 11)},
    /^fsle velocitiesStart must have 12 rows/
  );
  rejects(
    {velocitiesEnd: view('wrong-end-format', 'float32', 12) as never},
    /^fsle velocitiesEnd must be packed, uint32-aligned float32x2/
  );
  rejects(
    {velocitiesEnd: view('short-end', 'float32x2', 11)},
    /^fsle velocitiesEnd must have 12 rows/
  );
  rejects(
    {parameters: view('wrong-parameter-format', 'uint32', 8) as never},
    /^fsle parameters must be packed, uint32-aligned float32/
  );
  rejects(
    {parameters: view('short-parameters', 'float32', 7)},
    /^fsle parameters must have 8 rows/
  );
  rejects({velocitiesEnd: undefined}, /^fsle validityEnd requires velocitiesEnd/);
  for (const name of ['validityStart', 'validityEnd'] as const) {
    rejects(
      {[name]: view(`wrong-${name}-format`, 'float32', 12) as never},
      new RegExp(`^fsle ${name} must be packed, uint32-aligned uint32`)
    );
    rejects(
      {[name]: view(`short-${name}`, 'uint32', 11)},
      new RegExp(`^fsle ${name} must have 12 rows`)
    );
  }
  rejects({output: undefined as never}, /^fsle output must supply fsle and status views/);
  rejects(
    {output: {...props.output, fsle: view('wrong-fsle-format', 'uint32', 3) as never}},
    /^fsle output.fsle must be packed, uint32-aligned float32/
  );
  rejects(
    {output: {...props.output, status: view('wrong-status-format', 'float32', 3) as never}},
    /^fsle output.status must be packed, uint32-aligned uint32/
  );
  rejects(
    {output: {...props.output, fsle: view('short-fsle', 'float32', 2)}},
    /^fsle output.fsle must have 3 rows/
  );
  rejects(
    {output: {...props.output, status: view('short-status', 'uint32', 2)}},
    /^fsle output.status must have 3 rows/
  );
  rejects(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    /^fsle spatialContext does not support longitude-latitude coordinates/
  );
  rejects(
    {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
    /^fsle spatialContext planar positions need the native metric/
  );
  rejects(
    {
      temporalContext: {
        unit: 'second',
        epoch: 0n,
        axis: {kind: 'irregular'},
        encoding: 'int64-words'
      }
    },
    /^fsle temporalContext does not support int64-words times; it reads float32-relative/
  );
  rejects(
    {temporalContext: null as never},
    /^fsle temporalContext must declare float32-relative time/
  );
});

it('rejects input/output aliasing and overlapping writable bindings', () => {
  const {graph, props} = createProps();
  const alias = graph.createDataView(props.seeds.buffer, {format: 'float32', length: 3});
  expect(
    () => new GPUFiniteSizeLyapunovExponent({...props, output: {...props.output, fsle: alias}})
  ).toThrow(/^fsle outputs must not share buffers with inputs: output.fsle conflicts with seeds/);

  const sharedStatus = graph.createDataView(props.output.fsle.buffer, {
    format: 'uint32',
    length: 3
  });
  expect(
    () =>
      new GPUFiniteSizeLyapunovExponent({...props, output: {...props.output, status: sharedStatus}})
  ).toThrow(
    /^fsle output.fsle chunk 0 and output.status chunk 0 aligned binding byte ranges must not overlap/
  );
});

it('captures the view identities and step limit, and audits both generated kernels', () => {
  const {graph, props, view} = createProps();
  const contributor = new GPUFiniteSizeLyapunovExponent(props);
  props.maximumSteps = 2;
  props.output.status = view('mutated-status', 'uint32', 2);
  props.velocitiesEnd = undefined;
  props.validityEnd = undefined;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toEqual(['fsle-trace']);
  const captured = getParsedKernelSources(nodes);
  const [configuration] = captured.configurations;
  expect(configuration.source).toContain('const MAXIMUM_STEPS = 16u;');
  expect(configuration.source).toContain('const MAXIMUM_EVENT_INTERVALS = 256u;');
  expect(configuration.source).toContain('validityStart[validityStartOffset + index]');
  expect(configuration.source).toContain('validityEnd[validityEndOffset + index]');
  expect(configuration.source).toContain('fn sampleFieldEnd(');
  expect(configuration.source).toContain('status[statusOffset + index] = result.code;');
  expect(auditWGSLModule(configuration.source, configuration.constants)).toEqual([]);

  const steady = createProps();
  steady.props.velocitiesEnd = undefined;
  steady.props.validityEnd = undefined;
  steady.props.maximumSteps = GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS;
  const [steadyConfiguration] = getParsedKernelSources(
    new GPUFiniteSizeLyapunovExponent(steady.props).getCommandNodes(steady.graph)
  ).configurations;
  expect(steadyConfiguration.source).not.toContain('fn sampleFieldEnd(');
  expect(auditWGSLModule(steadyConfiguration.source, steadyConfiguration.constants)).toEqual([]);

  const empty = createProps(undefined, 0);
  expect(new GPUFiniteSizeLyapunovExponent(empty.props).getCommandNodes(empty.graph)).toEqual([]);
});

it('rejects foreign views and device-incompatible bindings before declaring nodes', () => {
  const {graph, props} = createProps();
  const foreign = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'foreign'});
  expect(() => new GPUFiniteSizeLyapunovExponent(props).getCommandNodes(foreign)).toThrow(
    /^fsle views must belong to the target graph/
  );

  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'limits', {
    value: {...device.limits, maxStorageBufferBindingSize: 64}
  });
  const limited = createProps(device);
  expect(() => new GPUFiniteSizeLyapunovExponent(limited.props).getCommandNodes(graph)).toThrow(
    /^fsle views must belong to the target graph/
  );
  expect(() =>
    new GPUFiniteSizeLyapunovExponent(limited.props).getCommandNodes(limited.graph)
  ).toThrow(/^fsle velocitiesStart chunk 0 .*limit 64/);
});

it('packs signed north-up cells and a binary64 local origin, and rejects invalid settings', () => {
  expect([
    ...packParameters({
      ...SETTINGS,
      fieldPlacement: {origin: [100_000_004, 200_000_004], cellSize: [0.25, -0.25]},
      localOrigin: [100_000_000, 200_000_000],
      snapshotDuration: 2
    })
  ]).toEqual([4, 4, 0.25, -0.25, 0.5, 2, 1.25, 2]);
  const rejects = (options: Partial<GPUFiniteSizeLyapunovExponentSettings>, message: RegExp) =>
    expect(() => packParameters({...SETTINGS, ...options})).toThrow(message);
  rejects(
    {fieldPlacement: {} as never},
    /^GPUFiniteSizeLyapunovExponent fieldPlacement must contain/
  );
  rejects(
    {fieldPlacement: {origin: [Infinity, 0], cellSize: [1, 1]}},
    /fieldPlacement origin\[0\] must be finite/
  );
  rejects({localOrigin: [Infinity, 0]}, /localOrigin must contain two finite/);
  rejects(
    {localOrigin: [10 ** 100, 0]},
    /^GPUFiniteSizeLyapunovExponent fieldPlacement origin\[0\] - localOrigin\[0\] must be a finite number/
  );
  rejects(
    {localOrigin: [0, 10 ** 100]},
    /^GPUFiniteSizeLyapunovExponent fieldPlacement origin\[1\] - localOrigin\[1\] must be a finite number/
  );
  for (const cellSize of [
    [0, -1],
    [1, Infinity]
  ] as const) {
    rejects(
      {fieldPlacement: {...SETTINGS.fieldPlacement, cellSize}},
      /cellSize\[\d\] must be signed normal float32/
    );
  }
  rejects({initialSeparation: 0}, /initialSeparation must be positive normal float32/);
  rejects(
    {separationRatio: 1 + 1e-10},
    /separationRatio must be finite and greater than 1 in float32/
  );
  rejects(
    {initialSeparation: 1e38, separationRatio: 10},
    /separationRatio \* initialSeparation must be finite/
  );
  rejects({timeBudget: -1}, /timeBudget must be zero or positive normal float32/);
  rejects({timeBudget: 1e-40}, /timeBudget must be zero or positive normal float32/);
  rejects({snapshotDuration: 0}, /snapshotDuration must be positive normal float32/);
  expect(() => packParameters(SETTINGS, new Float32Array(7))).toThrow(
    /^GPUFiniteSizeLyapunovExponent parameter target must contain at least 8/
  );
});

it('matches the analytic saddle exponent and gives a distinct flag to seeds that leave first', () => {
  const parameters = packParameters(SETTINGS);
  const rate = 0.8;
  const field = makeVelocityGrid(32, 32, parameters, (x, y) => [rate * x, -rate * y]);
  const result = computeFiniteSizeLyapunovExponentReference({
    field,
    parameters,
    seeds: Float32Array.of(0, 0, 0, 0.75, -2.75, 0, 4, 0),
    maximumSteps: 64
  });
  expect([...result.status]).toEqual([
    STATUS.reached,
    STATUS.reached,
    STATUS.leftDomain,
    STATUS.leftDomain
  ]);
  expect(result.fsle[0]).toBeCloseTo(rate, 4);
  expect(result.fsle[1]).toBeCloseTo(rate, 4);
  expect(result.fsle[2]).toBeNaN();
  expect(result.fsle[3]).toBeNaN();
});

it('orders a crossing and a domain exit inside the same coarse step', () => {
  const parameters = packParameters(SETTINGS);
  const field = makeVelocityGrid(32, 32, parameters, (x, y) => [x, -y]);
  const {fsle, status} = computeFiniteSizeLyapunovExponentReference({
    field,
    parameters,
    seeds: Float32Array.of(1.25, 0, 2, 0),
    maximumSteps: 1
  });
  expect([...status]).toEqual([STATUS.reached, STATUS.leftDomain]);
  // For a single midpoint trial the stretching factor is 1 + t + t²/2. Its first root at 2 is
  // sqrt(3) - 1, where the first seed's growing neighbour is inside at x = 3.5.
  expect(fsle[0]).toBeCloseTo(Math.log(2) / (Math.sqrt(3) - 1), 5);
  expect(fsle[1]).toBeNaN();
});

it('censors rigid translation at a positive or zero budget and preserves invalid footprints', () => {
  const seeds = Float32Array.of(0, 0, 3.75, 0);
  for (const timeBudget of [0, SETTINGS.timeBudget]) {
    const parameters = packParameters({...SETTINGS, timeBudget});
    const field = makeVelocityGrid(32, 32, parameters, () => [0.25, -0.25]);
    const result = computeFiniteSizeLyapunovExponentReference({
      seeds,
      field,
      parameters,
      maximumSteps: 16
    });
    expect([...result.status]).toEqual([STATUS.timeLimitReached, STATUS.leftDomain]);
    expect([...result.fsle].every(Number.isNaN)).toBe(true);
  }
});

it('finds a transverse ridge across three seeds in the frozen double gyre', () => {
  const fixture = createDoubleGyreFixture();
  const parameters = packParameters({
    fieldPlacement: {origin: [0, 1], cellSize: [1 / 48, -1 / 48]},
    initialSeparation: 0.015625,
    separationRatio: 1.25,
    timeBudget: 1.75
  });
  const result = computeFiniteSizeLyapunovExponentReference({...fixture, parameters});
  expect([...result.status]).toEqual([STATUS.reached, STATUS.reached, STATUS.reached]);
  const [west, ridge, east] = result.fsle;
  expect(ridge).toBeGreaterThan(Math.max(west, east) + 0.15);
  expect(west).toBeCloseTo(east, 4);
});

it('includes a threshold exactly at the final endpoint', () => {
  const parameters = packParameters({...SETTINGS, timeBudget: 0.5, separationRatio: 1.625});
  const field = makeVelocityGrid(32, 32, parameters, (x, y) => [x, -y]);
  const input = {field, seeds: Float32Array.of(0, 0), maximumSteps: 1};
  const exact = computeFiniteSizeLyapunovExponentReference({...input, parameters});
  expect(exact.status[0]).toBe(STATUS.reached);
  expect(exact.fsle[0]).toBeCloseTo(2 * Math.log(1.625), 6);

  const earlier = packParameters({...SETTINGS, timeBudget: 0.5 - 1 / 1024, separationRatio: 1.625});
  const censored = computeFiniteSizeLyapunovExponentReference({...input, parameters: earlier});
  expect(censored.status[0]).toBe(STATUS.timeLimitReached);
  expect(censored.fsle[0]).toBeNaN();
});

it('matches the closed form for a time-varying saddle with vertical stretching', () => {
  const parameters = packParameters({...SETTINGS, timeBudget: 2, snapshotDuration: 2});
  const field = makeVelocityGrid(32, 32, parameters, (x, y) => [-0.1 * x, 0.1 * y]);
  const endField = makeVelocityGrid(32, 32, parameters, (x, y) => [-1.3 * x, 1.3 * y]);
  const {fsle, status} = computeFiniteSizeLyapunovExponentReference({
    field,
    endField,
    parameters,
    seeds: Float32Array.of(0, 0),
    maximumSteps: 128
  });
  const duration = (Math.sqrt(0.01 + 1.2 * Math.log(2)) - 0.1) / 0.6;
  expect(status[0]).toBe(STATUS.reached);
  expect(fsle[0]).toBeCloseTo(Math.log(2) / duration, 4);
});

it.each(createFSLEReviewCases())('$name (analytic CPU check)', ({
  input,
  expectedStatus,
  expectedExponent
}) => {
  const {fsle, status} = computeFiniteSizeLyapunovExponentReference(input);
  expect([...status]).toEqual([expectedStatus]);
  if (expectedExponent === undefined) {
    expect(fsle[0]).toBeNaN();
  } else {
    expect(Number.isFinite(fsle[0])).toBe(true);
    expect(Math.abs(fsle[0] / expectedExponent - 1)).toBeLessThan(1e-6);
  }
});

it.each(createFSLEReviewCases())('$name (interpreted WGSL)', ({
  input,
  expectedStatus,
  expectedExponent
}) => {
  const {field, endField, seeds, parameters, maximumSteps} = input;
  const {graph, view} = createProps();
  const memory = createCPUGraphMemory();
  const importInput = <Format extends 'float32x2' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number,
    values: Float32Array | Uint32Array
  ) => {
    const inputView = view(name, format, length);
    memory.write(inputView, values);
    return inputView;
  };
  const cellCount = field.width * field.height;
  const rowCount = seeds.length / 2;
  const output = {
    fsle: view('review-exponent', 'float32', rowCount),
    status: view('review-status', 'uint32', rowCount)
  };
  const contributor = new GPUFiniteSizeLyapunovExponent({
    id: 'fsle-review',
    fieldWidth: field.width,
    fieldHeight: field.height,
    maximumSteps,
    seeds: importInput('review-seeds', 'float32x2', rowCount, seeds),
    velocitiesStart: importInput('review-start', 'float32x2', cellCount, field.velocities),
    velocitiesEnd:
      endField && importInput('review-end', 'float32x2', cellCount, endField.velocities),
    validityStart:
      field.validity && importInput('review-start-mask', 'uint32', cellCount, field.validity),
    validityEnd:
      endField?.validity && importInput('review-end-mask', 'uint32', cellCount, endField.validity),
    parameters: importInput('review-parameters', 'float32', parameters.length, parameters),
    output
  });
  // wgsl_reflect copies an entire backing buffer when assigning a nested struct. Use the
  // member's byte range so the interpreter can carry the cluster across interval boundaries.
  const setData = TypedData.prototype.setData;
  TypedData.prototype.setData = function (executor, value, type, offset, context) {
    if (
      value instanceof TypedData &&
      value.typeInfo === type &&
      value.buffer.byteLength > type.size
    ) {
      const source = new Uint8Array(value.buffer, value.offset, type.size);
      new Uint8Array(this.buffer, offset, type.size).set(source);
      return;
    }
    setData.call(this, executor, value, type, offset, context);
  };
  try {
    executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
  } finally {
    TypedData.prototype.setData = setData;
  }
  expect([...memory.readUint32(output.status)]).toEqual([expectedStatus]);
  const [exponent] = memory.readFloat32(output.fsle);
  if (expectedExponent === undefined) {
    expect(exponent).toBeNaN();
  } else {
    expect(Math.abs(exponent / expectedExponent - 1)).toBeLessThan(3e-5);
  }
});
