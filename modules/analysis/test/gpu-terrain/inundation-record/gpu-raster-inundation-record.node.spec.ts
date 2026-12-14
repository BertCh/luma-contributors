// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {defineOperationRun, type RunBuilder} from '../../../../../website/src/gpu/runs/define-run';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterInundationRecord,
  type GPURasterInundationRecordProps
} from '../../../src/gpu-terrain/inundation-record/gpu-raster-inundation-record';
import {
  getGPURasterInundationRecordParameterValues,
  GPU_RASTER_INUNDATION_RECORD_MAXIMUM_CELL_COUNT,
  GPU_RASTER_INUNDATION_RECORD_MAXIMUM_STEP_INDEX,
  GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH
} from '../../../src/gpu-terrain/inundation-record/inundation-record-parameters';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeInundationRecordOnCPU,
  getRitterArrivalSteps,
  getRitterInundationFrames,
  getSyntheticInundationFrames
} from './inundation-record-oracle';

const RECORD_ID = 'inundation-fixture';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: vi.fn()
}));

function createInundationProps(
  context: ReturnType<typeof createKernelAuditContext>
): GPURasterInundationRecordProps {
  const {graph} = context;
  const grid = makeGPURasterMetadata({width: 2, height: 2});
  function persistent<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const byteOffset = 4;
    const buffer = graph.importBuffer({
      id: name,
      byteLength: byteOffset + length * Uint32Array.BYTES_PER_ELEMENT,
      usage: Buffer.STORAGE
    });
    return graph.createDataView(buffer, {format, length, byteOffset});
  }
  return {
    id: RECORD_ID,
    grid,
    depth: makeGPURasterBand(context.view('float32', 4), grid, {
      id: 'depth',
      noDataValue: -99,
      scale: 0.5,
      offset: 1,
      validity: context.view('uint32', 4)
    }),
    velocityMagnitude: makeGPURasterBand(context.view('float32', 4), grid, {
      id: 'speed',
      validity: context.view('uint32', 4)
    }),
    parameters: context.view('uint32', GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH),
    output: {
      statistics: persistent('statistics', 'float32', 24),
      steps: persistent('steps', 'uint32', 8),
      validity: persistent('latest-validity', 'uint32', 4)
    }
  };
}

it('refuses malformed grids, bands, parameter views, and record storage before declaring work', () => {
  const context = createKernelAuditContext('inundation-validation');
  try {
    const props = createInundationProps(context);
    const wrongDepth = context.view('uint32', 4) as unknown as GraphDataView<'float32'>;
    const wrongSteps = context.view('float32', 8) as unknown as GraphDataView<'uint32'>;
    const short = context.view('float32', 3);
    const transientStatistics = context.view('float32', 24);
    const statisticsAlias = context.graph.createDataView(props.depth.storage.values.buffer, {
      format: 'float32',
      length: 4
    });
    const conflictingDepth = context.graph.createDataView(props.output.statistics.buffer, {
      format: 'float32',
      length: 4,
      byteOffset: 4
    });
    const conflictingValidity = context.graph.createDataView(props.output.steps.buffer, {
      format: 'uint32',
      length: 4,
      byteOffset: 4
    });
    const cases: [Partial<GPURasterInundationRecordProps>, string][] = [
      [{grid: undefined as never}, 'grid must provide raster metadata'],
      [{grid: {...props.grid, width: 0}}, 'grid.width must be an integer in [1,'],
      [{grid: {...props.grid, height: 1.5}}, 'grid.height must be an integer in [1,'],
      [
        {grid: {...props.grid, width: GPU_RASTER_INUNDATION_RECORD_MAXIMUM_CELL_COUNT}},
        'grid cell count must be an integer in [1,'
      ],
      [
        {grid: {...props.grid, affine: [1, 0, 0, 0, -1, NaN]}},
        'grid affine must contain six finite coefficients'
      ],
      [{grid: {...props.grid, affine: [0, 0, 0, 0, -1, 0]}}, 'grid affine must be invertible'],
      [
        {grid: {...props.grid, pixelInterpretation: 'center' as never}},
        'grid pixelInterpretation must be area or point'
      ],
      [{depth: undefined as never}, 'depth must provide a raster band'],
      [{depth: {...props.depth, id: ''}}, 'depth.id must be nonempty'],
      [{depth: {...props.depth, format: 'sint32' as never}}, 'depth.format must be float32'],
      [
        {depth: {...props.depth, storage: {kind: 'texture'} as never}},
        'depth.storage must be a buffer'
      ],
      [
        {depth: {...props.depth, storage: {kind: 'buffer', values: wrongDepth}}},
        'depth.storage.values must be packed, uint32-aligned float32'
      ],
      [
        {depth: {...props.depth, storage: {kind: 'buffer', values: short}}},
        'depth.storage.values must have 4 rows'
      ],
      [
        {depth: {...props.depth, validity: short as unknown as GraphDataView<'uint32'>}},
        'depth.validity must be packed, uint32-aligned uint32'
      ],
      [{depth: {...props.depth, scale: Number.MAX_VALUE}}, 'depth.scale must be a finite number'],
      [
        {depth: {...props.depth, noDataValue: Infinity}},
        'grid depth nodata must be a float32 value or NaN'
      ],
      [
        {velocityMagnitude: {...props.velocityMagnitude, offset: NaN}},
        'velocityMagnitude.offset must be a finite number'
      ],
      [{parameters: undefined as never}, 'parameters must be one packed view'],
      [{parameters: context.view('uint32', 4)}, 'parameters must have 5 rows'],
      [
        {parameters: context.view('float32', 5) as unknown as GraphDataView<'uint32'>},
        'parameters must be packed, uint32-aligned uint32'
      ],
      [{output: undefined as never}, 'output must provide statistics, steps and validity'],
      [
        {output: {...props.output, steps: wrongSteps}},
        'output.steps must be packed, uint32-aligned uint32'
      ],
      [
        {output: {...props.output, statistics: statisticsAlias}},
        'output.statistics must have 24 rows'
      ],
      [
        {output: {...props.output, statistics: transientStatistics}},
        'output.statistics must use a persistent'
      ],
      [
        {depth: {...props.depth, storage: {kind: 'buffer', values: conflictingDepth}}},
        'output.statistics must use a distinct physical buffer; conflicts with depth.storage.values'
      ],
      [
        {output: {...props.output, validity: conflictingValidity}},
        'output.validity must use a distinct physical buffer; conflicts with output.steps'
      ]
    ];
    const before = getAuditResourceCounts(context);
    for (const [override, message] of cases) {
      expect(() => new GPURasterInundationRecord({...props, ...override}), message).toThrow(
        expect.objectContaining({message: expect.stringContaining(`${RECORD_ID} ${message}`)})
      );
    }
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('packs the full uint32 step and checks every replay parameter', () => {
  const pack = getGPURasterInundationRecordParameterValues;
  const settings = {
    stepIndex: GPU_RASTER_INUNDATION_RECORD_MAXIMUM_STEP_INDEX,
    timeStepSeconds: 0.125,
    wetDepthThreshold: 0.25
  };
  const words = pack(settings);
  expect(words[0]).toBe(4_294_967_294);
  expect(Array.from(new Float32Array(words.buffer).subarray(1))).toEqual([0.125, 0.25, 0.25, 0]);
  for (const [override, name] of [
    [{stepIndex: 0xffffffff}, 'stepIndex must be an integer in [0, 4294967294]'],
    [{stepIndex: -1}, 'stepIndex must be an integer'],
    [{stepIndex: 1.5}, 'stepIndex must be an integer'],
    [{timeStepSeconds: 0}, 'timeStepSeconds must be a finite number'],
    [{timeStepSeconds: 2 ** -130}, 'timeStepSeconds must be a finite number'],
    [{timeStepSeconds: Infinity}, 'timeStepSeconds must be a finite number'],
    [{wetDepthThreshold: -1}, 'wetDepthThreshold must be a finite number'],
    [{durationDepthThreshold: NaN}, 'durationDepthThreshold must be a finite number'],
    [{debrisFactor: 1.25}, 'debrisFactor must be a finite number in [0, 1]']
  ] as const) {
    expect(() => pack({...settings, ...override})).toThrow(`raster-inundation-record ${name}`);
  }
});

it('declares one bounded, non-atomic update and one independent reset using captured ports', () => {
  const context = createKernelAuditContext('inundation-structure');
  try {
    const props = createInundationProps(context);
    const original = {...props.output};
    const producer = new GPURasterInundationRecord(props);
    props.grid.width = 7;
    props.depth.validity = undefined;
    props.depth.scale = 10;
    props.output.statistics = context.view('float32', 4);
    const before = getAuditResourceCounts(context);
    const updates = producer.getCommandNodes(context.graph);
    const resets = GPURasterInundationRecord.getResetCommandNodes(
      context.graph,
      original,
      RECORD_ID
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    expect(updates).toHaveLength(producer.estimatedCommandNodeCount);
    expect(resets).toHaveLength(1);
    const sources = getParsedKernelSources([...updates, ...resets]);
    const update = sources.get(`${RECORD_ID}-step`) ?? '';
    const reset = sources.get(`${RECORD_ID}-reset`) ?? '';
    expect(getStorageBindingCount(update)).toBe(8);
    expect(getStorageBindingCount(reset)).toBe(3);
    expect(sources.constantsById.get(`${RECORD_ID}-step`)?.['INVOCATION_COUNT']).toBe(4);
    expect(update).toContain('depthValidity[depthValidityOffset + cell]');
    expect(update).toContain('raw == -99.0');
    expect(update).toContain('let scale = 0.5;');
    expect(update).toContain('let stepIndex = parameters[');
    expect(update).toContain('bitcast<f32>(parameters[');
    expect(reset).toContain('] = 4294967295u;');
    for (const source of [update, reset]) {
      const lines = source.split('\n');
      const reachable = new WgslReflect(source).functions.filter(
        helper => helper.inUse || helper.stage === 'compute'
      );
      expect(reachable.length).toBeGreaterThan(0);
      for (const helper of reachable) {
        const body = lines.slice(helper.startLine - 1, helper.endLine).join('\n');
        expect(body.replace(/\/\/[^\n]*/g, ''), helper.name).not.toMatch(
          /\b(atomic\w*|for|while|loop|workgroupBarrier)\b/
        );
      }
    }
    const planes = producer.getOutputViews(context.graph);
    expect(planes.maximumDepth.buffer).toBe(original.statistics.buffer);
    expect(planes.maximumDepth.byteOffset).toBe(4);
    expect(planes.peakHazardRating.byteOffset).toBe(4 + 16 * 4);
    expect(planes.firstArrivalStep.buffer).toBe(original.steps.buffer);
    expect(planes.durationSteps.byteOffset).toBe(4 + 4 * 4);
    expect(planes.validity).toBe(original.validity);
    expect(Object.values(planes).map(view => view.length)).toEqual(Array(8).fill(4));
  } finally {
    context.device.destroy();
  }
});

it('resamples both Ritter inputs when the website replay interval changes', async () => {
  await import(
    '../../../../../website/src/gpu/runs/entries/terrain-hydrology-flow/raster-inundation-record'
  );
  const [specification] = vi.mocked(defineOperationRun).mock.calls[0];
  const {device, graph} = createKernelAuditContext('inundation-website');
  const buffers: Buffer[] = [];
  const writes = new Map<string, Float32Array | Uint32Array | Int32Array>();
  const allocate: RunBuilder['allocate'] = (id, format, length) => {
    const buffer = device.createBuffer({
      id,
      byteLength: length * Uint32Array.BYTES_PER_ELEMENT,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const view = importGraphBuffer(graph, id, buffer, format, length);
    return {id, format, length, buffer, view, write: values => writes.set(id, values.slice())};
  };

  try {
    const inputs = specification.createInputs({
      seed: 0,
      random: () => 0.5,
      world: {width: 1, height: 1},
      aspect: 1
    });
    const builder: RunBuilder = {
      device,
      graph,
      allocate,
      upload: (id, format, values) => {
        const buffer = allocate(id, format, values.length);
        buffer.write(values);
        return buffer;
      },
      own: resource => resource
    };
    const defaults = {timeStepSeconds: 1, durationDepthThreshold: 0.5};
    const run = specification.build(builder, inputs, defaults);
    const cell = 14 * 48 + 47;
    function readFrames() {
      return Array.from({length: 5}, (_, stepIndex) => {
        const id = `flood-sample-${stepIndex}`;
        const parameters = writes.get(`${id}-settings`)!;
        const depth = writes.get(`${id}-depth`)![cell];
        const speed = writes.get(`${id}-speed`)![cell];
        const [, timeStepSeconds, , durationDepthThreshold] = new Float32Array(parameters.buffer);
        expect(parameters[0]).toBe(stepIndex);
        return {stepIndex, timeStepSeconds, durationDepthThreshold, depth: [depth], speed: [speed]};
      });
    }

    run.update!(defaults);
    expect(computeInundationRecordOnCPU(1, readFrames())[0].durationSeconds).toBe(0);
    run.update!({...defaults, timeStepSeconds: 2.5});
    const frames = readFrames();
    expect(computeInundationRecordOnCPU(1, frames)[0]).toMatchObject({
      durationSteps: 3,
      durationSeconds: 7.5
    });
    expect(frames[0].speed[0]).toBe(0);
    expect(frames[4].speed[0]).toBeCloseTo(6.22237, 5);
    run.update!(defaults);
    expect(computeInundationRecordOnCPU(1, readFrames())[0].durationSeconds).toBe(0);
    expect(readFrames()[1].speed[0]).toBe(0);
  } finally {
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
});

it('refuses device binding reductions and foreign graphs without declaring resources', () => {
  const context = createKernelAuditContext('inundation-preflight');
  try {
    const props = createInundationProps(context);
    const producer = new GPURasterInundationRecord(props);
    const originalLimits = context.device.limits;
    const before = getAuditResourceCounts(context);
    Object.defineProperty(context.device, 'limits', {
      value: {...originalLimits, maxStorageBuffersPerShaderStage: 7}
    });
    expect(() => producer.getCommandNodes(context.graph)).toThrow(
      `${RECORD_ID} storage binding count must be an integer in [1, 7]`
    );
    expect(
      GPURasterInundationRecord.getResetCommandNodes(context.graph, props.output, RECORD_ID)
    ).toHaveLength(1);
    Object.defineProperty(context.device, 'limits', {
      value: {...originalLimits, maxStorageBufferBindingSize: 64}
    });
    expect(() => producer.getCommandNodes(context.graph)).toThrow(
      `${RECORD_ID} statistics chunk 0 needs 100 bytes in one binding (limit 64)`
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    const foreign = new GPUCommandGraph(context.device, {id: 'foreign'});
    expect(() =>
      GPURasterInundationRecord.getResetCommandNodes(foreign, props.output, RECORD_ID)
    ).toThrow(`${RECORD_ID} views must belong to the target graph`);
  } finally {
    context.device.destroy();
  }
});

it('validates reset storage independently of any input bands or parameters', () => {
  const context = createKernelAuditContext('inundation-invalid-reset');
  try {
    const {graph} = context;
    const {output} = createInundationProps(context);
    const emptyValidity = graph.createDataView(output.validity.buffer, {
      format: 'uint32',
      length: 0
    });
    const empty = {...output, validity: emptyValidity};
    expect(() => GPURasterInundationRecord.getResetCommandNodes(graph, empty, RECORD_ID)).toThrow(
      `${RECORD_ID} output.validity.length must be an integer in [1, ${GPU_RASTER_INUNDATION_RECORD_MAXIMUM_CELL_COUNT}]`
    );
    const shortSteps = graph.createDataView(output.steps.buffer, {format: 'uint32', length: 7});
    const short = {...output, steps: shortSteps};
    expect(() => GPURasterInundationRecord.getResetCommandNodes(graph, short, RECORD_ID)).toThrow(
      `${RECORD_ID} output.steps must have 8 rows`
    );
  } finally {
    context.device.destroy();
  }
});

it('distinguishes strict thresholds, disjoint maxima, variable durations, masks and dry cells', () => {
  expect(computeInundationRecordOnCPU(4, getSyntheticInundationFrames())).toEqual([
    {
      maximumDepth: 2,
      firstArrivalStep: 16_777_218,
      durationSteps: 2,
      durationSeconds: 1.75,
      peakSpeed: 4,
      peakMomentumFlux: 8,
      peakHazardRating: 4.25,
      validity: 31
    },
    {
      maximumDepth: 2,
      firstArrivalStep: 16_777_217,
      durationSteps: 1,
      durationSeconds: 0.25,
      peakSpeed: 3,
      peakMomentumFlux: 2.25,
      peakHazardRating: 3.5,
      validity: 0
    },
    {
      maximumDepth: 0,
      firstArrivalStep: 0xffffffff,
      durationSteps: 0,
      durationSeconds: 0,
      peakSpeed: 0,
      peakMomentumFlux: 0,
      peakHazardRating: 0,
      validity: 31
    },
    {
      maximumDepth: 4,
      firstArrivalStep: 16_777_217,
      durationSteps: 2,
      durationSeconds: 1.75,
      peakSpeed: 2,
      peakMomentumFlux: 8,
      peakHazardRating: 5.5,
      validity: 31
    }
  ]);
});

it('agrees with the closed-form Ritter threshold crossing at fixed raster cell centres', () => {
  const frames = getRitterInundationFrames();
  const records = computeInundationRecordOnCPU(6, frames);
  const arrivals = getRitterArrivalSteps();
  expect(arrivals).toEqual([0, 1, 2, 3, 4, 0xffffffff]);
  expect(records.map(cell => cell.firstArrivalStep)).toEqual(arrivals);
  expect(records.map(cell => cell.durationSeconds)).toEqual([5, 4, 3, 2, 1, 0]);
});

it('rejects different graph owners and buffers without storage usage during construction', () => {
  const context = createKernelAuditContext('inundation-incompatible-ports');
  try {
    const props = createInundationProps(context);
    const foreign = new GPUCommandGraph(context.device, {id: 'foreign'});
    const foreignParameters = foreign.createDataView(
      foreign.importBuffer({id: 'parameters', byteLength: 20, usage: Buffer.STORAGE}),
      {format: 'uint32', length: 5}
    );
    const foreignValidity = foreign.createDataView(
      foreign.importBuffer({id: 'validity', byteLength: 16, usage: Buffer.STORAGE}),
      {format: 'uint32', length: 4}
    );
    const copyOnly = context.graph.createDataView(
      context.graph.importBuffer({id: 'copy-only', byteLength: 16, usage: Buffer.COPY_DST}),
      {format: 'uint32', length: 4}
    );
    expect(() => new GPURasterInundationRecord({...props, parameters: foreignParameters})).toThrow(
      `${RECORD_ID} parameters must belong to the same graph as depth`
    );
    expect(
      () =>
        new GPURasterInundationRecord({
          ...props,
          output: {...props.output, validity: foreignValidity}
        })
    ).toThrow(`${RECORD_ID} output.validity must belong to the same graph as depth`);
    expect(
      () =>
        new GPURasterInundationRecord({
          ...props,
          output: {...props.output, validity: copyOnly}
        })
    ).toThrow(`${RECORD_ID} output.validity buffer usage must include Buffer.STORAGE`);
  } finally {
    context.device.destroy();
  }
});

it('keeps a measured arrival without speed and compares thresholds at stored precision', () => {
  const wet = {
    stepIndex: 0,
    timeStepSeconds: 1,
    wetDepthThreshold: 0.5,
    depth: [2],
    speed: [100],
    speedValidity: [0]
  };
  expect(computeInundationRecordOnCPU(1, [wet])[0]).toEqual({
    maximumDepth: 2,
    firstArrivalStep: 0,
    durationSteps: 1,
    durationSeconds: 1,
    peakSpeed: 0,
    peakMomentumFlux: 0,
    peakHazardRating: 0,
    validity: 3
  });
  const shallow = {...wet, stepIndex: 1, depth: [0.25], speed: [1], speedValidity: [1]};
  expect(computeInundationRecordOnCPU(1, [wet, shallow])[0]).toMatchObject({
    maximumDepth: 2,
    firstArrivalStep: 0,
    durationSteps: 1,
    durationSeconds: 1,
    peakSpeed: 1,
    peakMomentumFlux: 0.25,
    peakHazardRating: 0.375,
    validity: 31
  });
  const rounded = {...wet, depth: [1], wetDepthThreshold: 1 - 2 ** -26};
  expect(computeInundationRecordOnCPU(1, [rounded])[0]).toMatchObject({
    maximumDepth: 1,
    firstArrivalStep: 0xffffffff,
    durationSteps: 0,
    durationSeconds: 0
  });
});
