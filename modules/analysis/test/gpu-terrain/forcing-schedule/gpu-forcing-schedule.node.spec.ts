// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUForcingSchedule,
  GPU_FORCING_SCHEDULE_MAXIMUM_KNOT_COUNT,
  GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT,
  getGPUForcingScheduleParameterValues,
  type GPUForcingScheduleProps
} from '../../../src/gpu-terrain/forcing-schedule/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  INITIAL_RAIN_COLUMN,
  RAINFALL_SCHEDULE,
  sampleForcingOnCPU,
  stepRainColumnOnCPU
} from './forcing-schedule-oracle';

function makeProps(context: KernelAuditContext): GPUForcingScheduleProps {
  return {
    id: 'forcing-fixture',
    grid: {width: 3, height: 2, affine: [10, 2, 20, 0, -5, 30], pixelInterpretation: 'area'},
    temporalContext: {
      encoding: 'float32-relative',
      epoch: 1_000n,
      unit: 'second',
      axis: {kind: 'irregular'}
    },
    unit: 'm/s',
    layout: 'gridded',
    interpolation: 'linear',
    timestamps: context.view('float32', 3),
    values: context.view('float32', 18),
    validity: context.view('uint32', 18),
    parameters: context.view('float32', 1),
    output: {
      values: context.view('float32', 6),
      validity: context.view('uint32', 6),
      elapsedTime: context.view('float32', 1),
      status: {complete: context.view('uint32', 1), invalidCount: context.view('uint32', 1)}
    }
  };
}

it('refuses invalid construction fields, incompatible views, and destination aliasing', () => {
  const context = createKernelAuditContext('forcing-validation');
  const other = createKernelAuditContext('forcing-other-graph');
  try {
    const props = makeProps(context);
    const {grid, temporalContext, output} = props;
    function expectRefusal(replacement: Partial<GPUForcingScheduleProps>, message: RegExp) {
      const before = getAuditResourceCounts(context);
      expect(() => new GPUForcingSchedule({...props, ...replacement})).toThrow(message);
      expect(getAuditResourceCounts(context)).toEqual(before);
    }
    expectRefusal({grid: undefined as never}, /^forcing-fixture grid must supply raster metadata/);
    expectRefusal(
      {grid: {...grid, affine: undefined as never}},
      /^forcing-fixture grid\.affine must contain six/
    );
    expectRefusal(
      {grid: {...grid, affine: [1, 0, 0, 0, NaN, 0]}},
      /^forcing-fixture grid affine must be six finite/
    );
    expectRefusal(
      {grid: {...grid, affine: [1, 0, 0, 0, 0, 0]}},
      /^forcing-fixture affine must be invertible/
    );
    expectRefusal(
      {grid: {...grid, width: 0}},
      /^forcing-fixture grid dimensions must be positive integers/
    );
    expectRefusal(
      {grid: {...grid, pixelInterpretation: 'unknown' as never}},
      /^forcing-fixture pixelInterpretation must be area or point/
    );
    expectRefusal(
      {grid: {...grid, width: GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT}},
      /^forcing-fixture grid cell count must be an integer in \[1, 33554432\]/
    );
    expectRefusal(
      {grid: {...grid, width: 2 ** 31}},
      /^forcing-fixture grid cell count .*must be at most 4294967295/
    );
    expectRefusal(
      {grid: {...grid, width: 2 ** 24, height: 1}},
      /^forcing-fixture values rows must be an integer in \[1, 33554432\]/
    );
    expectRefusal(
      {temporalContext: undefined as never},
      /^forcing-fixture temporalContext must supply/
    );
    expectRefusal(
      {temporalContext: {...temporalContext, epoch: 'unix'}},
      /^forcing-fixture temporalContext float32-relative times need a bigint origin/
    );
    expectRefusal(
      {temporalContext: {...temporalContext, axis: {kind: 'regular', step: 1}}},
      /^forcing-fixture temporalContext\.axis must be irregular/
    );
    expectRefusal(
      {temporalContext: {...temporalContext, unit: 'millisecond'}},
      /^forcing-fixture temporalContext does not support millisecond/
    );
    expectRefusal(
      {temporalContext: {...temporalContext, encoding: 'int64-words'}},
      /^forcing-fixture temporalContext does not support int64-words/
    );
    expectRefusal({unit: ' '}, /^forcing-fixture unit must be a non-empty string/);
    expectRefusal({layout: 'random' as never}, /^forcing-fixture layout must be scalar or gridded/);
    expectRefusal(
      {interpolation: 'cubic' as never},
      /^forcing-fixture interpolation must be hold or linear/
    );
    expectRefusal(
      {timestamps: context.view('uint32', 3) as never},
      /^forcing-fixture timestamps must be packed, uint32-aligned float32/
    );
    expectRefusal(
      {timestamps: context.view('float32', 0)},
      /^forcing-fixture timestamps rows must be an integer in \[1, 65536\]/
    );
    expectRefusal(
      {timestamps: context.view('float32', GPU_FORCING_SCHEDULE_MAXIMUM_KNOT_COUNT + 1)},
      /^forcing-fixture timestamps rows must be an integer in \[1, 65536\]/
    );
    expectRefusal(
      {values: context.view('float32', 17)},
      /^forcing-fixture values must have 18 rows/
    );
    expectRefusal(
      {validity: context.view('uint32', 17)},
      /^forcing-fixture validity must have 18 rows/
    );
    expectRefusal(
      {parameters: context.view('float32', 2)},
      /^forcing-fixture parameters must have 1 rows/
    );
    expectRefusal(
      {output: undefined as never},
      /^forcing-fixture output must supply caller-owned views/
    );
    expectRefusal(
      {output: {...output, values: context.view('float32', 5)}},
      /^forcing-fixture output\.values must have 6 rows/
    );
    expectRefusal(
      {output: {...output, validity: context.view('float32', 6) as never}},
      /^forcing-fixture output\.validity must be packed, uint32-aligned uint32/
    );
    expectRefusal(
      {output: {...output, elapsedTime: context.view('float32', 2)}},
      /^forcing-fixture output\.elapsedTime must have 1 rows/
    );
    expectRefusal(
      {output: {...output, status: undefined as never}},
      /^forcing-fixture output\.status must supply/
    );
    expectRefusal(
      {
        output: {
          ...output,
          status: {...output.status, overflow: context.view('uint32', 1)} as never
        }
      },
      /^forcing-fixture output\.status\.overflow is unsupported/
    );
    expectRefusal(
      {output: {...output, status: {...output.status, invalidCount: context.view('uint32', 2)}}},
      /^forcing-fixture output\.status\.invalidCount must have 1 rows/
    );
    expectRefusal(
      {output: {...output, status: {...output.status, complete: undefined as never}}},
      /^forcing-fixture output\.status\.complete must be one packed view/
    );
    expectRefusal(
      {output: {...output, elapsedTime: props.parameters}},
      /^forcing-fixture outputs must not share buffers with inputs: output\.elapsedTime conflicts with parameters/
    );
    expectRefusal(
      {output: {...output, status: {...output.status, invalidCount: output.status.complete}}},
      /^forcing-fixture output\.status\.complete chunk 0 and output\.status\.invalidCount chunk 0 logical byte ranges must not overlap$/
    );
    const packedStatus = context.buffer(8);
    const complete = context.graph.createDataView(packedStatus, {format: 'uint32', length: 1});
    const invalidCount = context.graph.createDataView(packedStatus, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    expectRefusal(
      {output: {...output, status: {complete, invalidCount}}},
      /^forcing-fixture output\.status\.complete chunk 0 and output\.status\.invalidCount chunk 0 aligned binding byte ranges must not overlap$/
    );
    const packedCells = context.buffer(48);
    const packedValues = context.graph.createDataView(packedCells, {format: 'float32', length: 6});
    const packedValidity = context.graph.createDataView(packedCells, {
      format: 'uint32',
      length: 6,
      byteOffset: 24
    });
    expectRefusal(
      {output: {...output, values: packedValues, validity: packedValidity}},
      /^forcing-fixture output\.values chunk 0 and output\.validity chunk 0 aligned binding byte ranges must not overlap$/
    );
    expectRefusal(
      {output: {...output, validity: other.view('uint32', 6)}},
      /^forcing-fixture forcing validity must belong to the same graph/
    );
  } finally {
    context.device.destroy();
    other.device.destroy();
  }
});

it('declares a one-knot hold with packed outputs written by separate dispatches', () => {
  const context = createKernelAuditContext('forcing-packed-outputs');
  try {
    const props = makeProps(context);
    const packed = context.buffer(8);
    const elapsedTime = context.graph.createDataView(packed, {format: 'float32', length: 1});
    const values = context.graph.createDataView(packed, {
      format: 'float32',
      length: 1,
      byteOffset: 4
    });
    const schedule = new GPUForcingSchedule({
      ...props,
      grid: {...props.grid, width: 1, height: 1},
      layout: 'scalar',
      interpolation: 'hold',
      timestamps: context.view('float32', 1),
      values: context.view('float32', 1),
      validity: undefined,
      output: {...props.output, elapsedTime, values, validity: context.view('uint32', 1)}
    });
    const sources = getParsedKernelSources(schedule.getCommandNodes(context.graph));
    for (const stage of ['resolve-bracket', 'sample-cells']) {
      const [{source, constants}] = sources.getConfigurations(`forcing-fixture-${stage}`);
      expect(source).toContain('fn getNaN()');
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
  } finally {
    context.device.destroy();
  }
});

it('snapshots shape and emits bounded kernels with the original grid stride and status ports', () => {
  const context = createKernelAuditContext('forcing-kernels');
  try {
    const props = makeProps(context);
    const originalValues = props.output.values;
    const originalComplete = props.output.status.complete;
    const schedule = new GPUForcingSchedule(props);
    props.grid.width = 1;
    props.temporalContext.epoch = 5n;
    props.interpolation = 'hold';
    props.layout = 'scalar';
    props.unit = 'kg';
    props.output.values = context.view('float32', 6);
    props.output.status.complete = context.view('uint32', 1);
    expect(schedule.unit).toBe('m/s');
    expect(schedule.temporalContext.epoch).toBe(1_000n);
    expect(schedule.raster.metadata.width).toBe(3);
    expect(schedule.band.storage.values).toBe(originalValues);
    const nodes = schedule.getCommandNodes(context.graph);
    expect(nodes).toHaveLength(schedule.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    const sample = sources.get('forcing-fixture-sample-cells');
    expect(sample).toContain('upperKnot != lowerKnot');
    expect(sample).toContain('sourceValidityOffset + row');
    for (const {source} of sources.getConfigurations('forcing-fixture-sample-cells')) {
      expect(getStorageBindingCount(source)).toBe(6);
    }
    expect(sources.constantsById.get('forcing-fixture-sample-cells')?.['KNOT_STRIDE']).toBe(6);
    expect(sources.constantsById.get('forcing-fixture-resolve-bracket')?.['KNOT_COUNT']).toBe(3);
    expect(
      nodes
        .at(-1)
        ?.resources?.some(
          resource =>
            'buffer' in resource &&
            resource.buffer === originalComplete &&
            resource.usage === 'storage-read-write'
        )
    ).toBe(true);
    for (const item of sources.configurations.filter(
      item => !item.id.includes('-internal-reduce-')
    )) {
      expect(auditWGSLModule(item.source, item.constants)).toEqual([]);
    }
  } finally {
    context.device.destroy();
  }
});

it('checks graph ownership and device limits before declaring any scratch or nodes', () => {
  const context = createKernelAuditContext('forcing-preflight');
  const other = createKernelAuditContext('forcing-foreign');
  try {
    const props = makeProps(context);
    const foreign = new GPUForcingSchedule({...props, parameters: other.view('float32', 1)});
    const schedule = new GPUForcingSchedule(props);
    const before = getAuditResourceCounts(context);
    expect(() => foreign.getCommandNodes(context.graph)).toThrow(
      /^forcing-fixture views must belong to the target graph/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.assign(context.device.limits, {maxStorageBuffersPerShaderStage: 5});
    expect(() => schedule.getCommandNodes(context.graph)).toThrow(
      /^forcing-fixture forcing storage bindings per shader stage must be at most 5/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
    other.device.destroy();
  }
});

it('packs one float32 elapsed-time value and refuses invalid host times', () => {
  expect(getGPUForcingScheduleParameterValues({elapsedTime: 1 / 3})).toEqual(
    Float32Array.of(1 / 3)
  );
  for (const elapsedTime of [NaN, Infinity, -1, 1e40]) {
    expect(() => getGPUForcingScheduleParameterValues({elapsedTime})).toThrow(
      /^forcing-schedule elapsedTime must be a finite number in \[0, Infinity\]/
    );
  }
  expect(() => getGPUForcingScheduleParameterValues({elapsedTime: 2 ** -127})).toThrow(
    /^forcing-schedule elapsedTime must be zero or at least/
  );
});

it('checks the binary64 sampler against gridded, masked and out-of-range hand results', () => {
  const schedule = {
    timestamps: [1, 3, 7],
    fields: [
      [2, 8],
      [10, 16],
      [22, 40]
    ],
    validity: [
      [1, 1],
      [1, 0],
      [1, 1]
    ],
    cellCount: 2,
    interpolation: 'linear' as const
  };
  expect(sampleForcingOnCPU(schedule, 1)).toMatchObject({values: [2, 8], complete: 1});
  expect(sampleForcingOnCPU(schedule, 2)).toMatchObject({values: [6, NaN], invalidCount: 1});
  expect(sampleForcingOnCPU({...schedule, interpolation: 'hold'}, 2)).toMatchObject({
    values: [2, 8],
    validity: [1, 1],
    elapsedTime: 2
  });
  expect(sampleForcingOnCPU(schedule, 4)).toMatchObject({values: [13, NaN], invalidCount: 1});
  expect(sampleForcingOnCPU(schedule, 7)).toMatchObject({values: [22, 40], complete: 1});
  expect(sampleForcingOnCPU(schedule, 8)).toEqual({
    values: [NaN, NaN],
    validity: [0, 0],
    elapsedTime: 8,
    invalidCount: 2,
    complete: 0
  });
});

it('selects knots from the encoded words and rejects subnormal elapsed times and axes', () => {
  const schedule = {
    timestamps: [0, 1],
    fields: [[3], [7]],
    cellCount: 1,
    interpolation: 'hold' as const
  };
  expect(sampleForcingOnCPU(schedule, 1 - 2 ** -26)).toMatchObject({
    values: [7],
    elapsedTime: 1,
    complete: 1
  });
  expect(sampleForcingOnCPU(schedule, 2 ** -127)).toMatchObject({
    values: [NaN],
    elapsedTime: NaN,
    invalidCount: 1
  });
  expect(sampleForcingOnCPU({...schedule, timestamps: [2 ** -127, 1]}, 1)).toMatchObject({
    values: [NaN],
    elapsedTime: 1,
    invalidCount: 1
  });
  const firstNormal = 2 ** -126;
  const narrowAxis = {...schedule, timestamps: [firstNormal, firstNormal + 2 ** -149]};
  expect(sampleForcingOnCPU(narrowAxis, firstNormal)).toMatchObject({values: [3], complete: 1});
  expect(sampleForcingOnCPU({...narrowAxis, interpolation: 'linear'}, firstNormal)).toMatchObject({
    values: [NaN],
    invalidCount: 1
  });
});

it('refuses an interior linear weight that could flush while retaining exact knots', () => {
  const schedule = {
    timestamps: [0, 2 ** 100],
    fields: [[0], [2 ** 126]],
    cellCount: 1,
    interpolation: 'linear' as const
  };
  // The first query would contribute 0.5 with exact arithmetic, but its weight is subnormal.
  expect(sampleForcingOnCPU(schedule, 2 ** -27)).toMatchObject({
    values: [NaN],
    validity: [0],
    elapsedTime: 2 ** -27,
    complete: 0,
    invalidCount: 1
  });
  expect(sampleForcingOnCPU(schedule, 2 ** -25)).toMatchObject({values: [2], complete: 1});
  expect(sampleForcingOnCPU(schedule, 0)).toMatchObject({values: [0], complete: 1});
  expect(sampleForcingOnCPU(schedule, 2 ** 100)).toMatchObject({
    values: [2 ** 126],
    complete: 1
  });
});

it('distinguishes left-endpoint rainfall from the exact interval-average rainfall', () => {
  const linear = {
    timestamps: [0, 1],
    fields: [[0], [2]],
    cellCount: 1,
    interpolation: 'linear' as const
  };
  const start = sampleForcingOnCPU(linear, 0).values[0];
  const end = sampleForcingOnCPU(linear, 1).values[0];
  // The area under the one-second ramp is the unit-area triangle.
  expect(start * 1).toBe(0);
  expect(((start + end) / 2) * 1).toBe(1);
  // A held rate of two from one second through three seconds contributes four meters.
  const hold = {
    ...linear,
    interpolation: 'hold' as const,
    timestamps: [0, 1, 3],
    fields: [[0], [2], [9]]
  };
  const splitDepth =
    sampleForcingOnCPU(hold, 0).values[0] + 2 * sampleForcingOnCPU(hold, 1).values[0];
  expect(splitDepth).toBe(4);
});

it('checks the binary64 closed-column ledger and retries at the last accepted time', () => {
  const schedule = {...RAINFALL_SCHEDULE, interpolation: 'linear' as const};
  const first = stepRainColumnOnCPU(schedule, INITIAL_RAIN_COLUMN, 1 / 8);
  const second = stepRainColumnOnCPU(schedule, first.state, 1 / 8);
  const rejected = stepRainColumnOnCPU(schedule, second.state, 1 / 2);
  const retried = stepRainColumnOnCPU(schedule, rejected.state, 1 / 8);
  expect(first.state).toEqual({elapsedTime: 1 / 8, depth: 1 + 1 / 512});
  expect(second.state).toEqual({elapsedTime: 1 / 4, depth: 1 + 3 / 512});
  expect(rejected).toMatchObject({accepted: false, rainIn: 0, advanced: 0, state: second.state});
  expect(rejected.sampled.values).toEqual([3 / 64]);
  expect(retried).toMatchObject({
    accepted: true,
    rainIn: 3 / 512,
    state: {elapsedTime: 3 / 8, depth: 1 + 6 / 512}
  });
  const afterCoverage = {elapsedTime: 3 / 4, depth: 1};
  expect(stepRainColumnOnCPU(schedule, afterCoverage, 1 / 8)).toMatchObject({
    sampled: {values: [NaN], complete: 0, invalidCount: 1},
    accepted: true,
    advanced: 1 / 8,
    rainIn: 0,
    state: {elapsedTime: 7 / 8, depth: 1}
  });
  expect(stepRainColumnOnCPU(schedule, afterCoverage, 1 / 8, 1 / 128)).toMatchObject({
    sampled: {values: [NaN], complete: 0},
    accepted: true,
    rainIn: 1 / 1024,
    state: {elapsedTime: 7 / 8, depth: 1 + 1 / 1024}
  });
});
