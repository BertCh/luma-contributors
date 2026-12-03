// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import type {
  OperationRunSpec,
  RunBuilder,
  RunFormat
} from '../../../../../website/src/gpu/runs/define-run';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  getGPURasterTravelTimeParameterValues,
  GPU_RASTER_TRAVEL_TIME_MAXIMUM_ITERATIONS,
  GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH,
  GPURasterTravelTime,
  GPURasterTravelTimeOperation,
  type GPURasterTravelTimeProps
} from '../../../src/raster-analysis/travel-time/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {getUnitD8Distance, makeRefractionFixture, marchTravelTimes} from './travel-time-oracle';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: (specification: unknown) => specification
}));

function makeProps(
  graph: GPUCommandGraph,
  width = 3,
  height = 2,
  resourcePrefix = ''
): GPURasterTravelTimeProps {
  const cellCount = width * height;
  const makeView = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, resourcePrefix + name, format, length);
  return {
    id: 'test-travel-time',
    grid: makeGPURasterMetadata({width, height}),
    medium: {
      id: 'medium',
      format: 'float32',
      storage: {kind: 'buffer', values: makeView('medium', 'float32', cellCount)}
    },
    seedMask: makeView('seeds', 'uint32', cellCount),
    parameters: makeView('parameters', 'float32', GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH),
    output: {
      travelTimes: makeView('times', 'float32', cellCount),
      validity: makeView('validity', 'uint32', cellCount),
      status: {
        converged: makeView('converged', 'uint32', 1),
        iterationLimitReached: makeView('limited', 'uint32', 1),
        iterationCount: makeView('iterations', 'uint32', 1)
      }
    }
  };
}

it('packs the affine-derived spacing and row edges and validates tolerance in float32', () => {
  const grid = makeGPURasterMetadata({width: 3, height: 2, cellSize: [2, 3], origin: [0, 100]});
  const target = new Float32Array(7).fill(42);
  expect(getGPURasterTravelTimeParameterValues({convergenceTolerance: 0.125}, grid, target)).toBe(
    target
  );
  expect(Array.from(target)).toEqual([2, 3, 100, 94, 0.125, 0, 42]);
  expect(getGPURasterTravelTimeParameterValues({}, grid)[4]).toBe(0);
  expect(() => getGPURasterTravelTimeParameterValues({}, grid, new Float32Array(4))).toThrow(
    /^raster-travel-time target must hold 6 values/
  );
  for (const convergenceTolerance of [-0.1, NaN, Infinity, 1e40]) {
    expect(() => getGPURasterTravelTimeParameterValues({convergenceTolerance}, grid)).toThrow(
      /^raster-travel-time convergenceTolerance must be a finite number in \[0, Infinity\]/
    );
  }
});

it.each([
  16 / 10,
  1
])('packs the distance between drawn cell centers at aspect %f', async aspect => {
  const {default: scene} = await import(
    '../../../../../website/src/gpu/runs/entries/terrain-hydrology-flow/raster-travel-time'
  );
  const specification = scene as unknown as OperationRunSpec<{centers: Float32Array}, unknown>;
  const inputs = await specification.createInputs({
    seed: 0,
    random: () => 0.5,
    world: {width: aspect, height: 1},
    aspect
  });
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph<void>(device);
  const physical = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  const uploadValues = new Map<string, Float32Array | Uint32Array | Int32Array>();
  const allocate = <Format extends RunFormat>(id: string, format: Format, length: number) => ({
    id,
    format,
    length,
    view: createTransientView(graph, id, format, length),
    buffer: physical,
    write: () => {}
  });
  const builder: RunBuilder = {
    device,
    graph,
    allocate,
    upload(id, format, data) {
      uploadValues.set(id, data);
      return allocate(id, format, data.length);
    },
    own: resource => resource
  };
  try {
    specification.build(builder, inputs, {mediumKind: 0, maximumIterations: 0});
    const [cellSizeX, cellSizeY, north, south] = uploadValues.get('parameters')!;
    const {centers} = inputs;
    expect(cellSizeX).toBeCloseTo(centers[2] - centers[0], 7);
    expect(cellSizeY).toBeCloseTo(centers[1] - centers[2 * 41 + 1], 7);
    expect(centers[0]).toBeCloseTo(cellSizeX / 2, 7);
    expect(centers[1]).toBeCloseTo(north - cellSizeY / 2, 7);
    expect([north, south]).toEqual([1, 0]);
  } finally {
    physical.destroy();
    device.destroy();
  }
});

it('validates every replacement affine against the chosen cell-size mode', () => {
  const grid = makeGPURasterMetadata({width: 3, height: 2, cellSize: [1, 1], origin: [0, 60]});
  const rotated = {...grid, affine: [0, 1, 0, 1, 0, 60] as const};
  const geographic = getGPURasterTravelTimeParameterValues({cellSizeMode: 'geographic'}, grid);
  for (const cellSizeMode of ['geographic', 'web-mercator'] as const) {
    expect(() =>
      getGPURasterTravelTimeParameterValues({cellSizeMode}, rotated, geographic)
    ).toThrow(`raster-travel-time ${cellSizeMode} cell sizes need an axis-aligned grid`);
  }
  expect(Array.from(geographic)).toEqual([1, 1, 60, 58, 0, 1]);
  expect(Array.from(getGPURasterTravelTimeParameterValues({}, rotated))).toEqual([
    1, 1, 60, 60, 0, 0
  ]);
});

it('refuses invalid grid, medium kind, mode and sweep budgets at construction', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph);
  const cases: [Partial<GPURasterTravelTimeProps>, RegExp][] = [
    [
      {grid: {...props.grid, width: 0}},
      /^test-travel-time grid dimensions must be positive integers/
    ],
    [
      {grid: {...props.grid, affine: [1, 0.25, 0, 0, -1, 0]}},
      /^test-travel-time grid.affine must have orthogonal pixel axes/
    ],
    [
      {grid: {...props.grid, affine: [0, 1, 0, 1, 0, 0]}, cellSizeMode: 'geographic'},
      /^test-travel-time geographic cell sizes need an axis-aligned grid/
    ],
    [
      {grid: {...props.grid, affine: [0, 0, 0, 0, -1, 0]}},
      /^test-travel-time grid.affine pixel-axis lengths must be positive and finite/
    ],
    [
      {cellSizeMode: 'unsupported' as GPURasterTravelTimeProps['cellSizeMode']},
      /^test-travel-time cellSizeMode must be uniform, web-mercator, or geographic/
    ],
    [
      {mediumKind: 'unsupported' as GPURasterTravelTimeProps['mediumKind']},
      /^test-travel-time mediumKind must be speed or slowness/
    ],
    [
      {medium: {...props.medium, scale: 1e40}},
      /^test-travel-time medium.scale must be a finite number/
    ],
    [
      {medium: {...props.medium, offset: NaN}},
      /^test-travel-time medium.offset must be a finite number/
    ]
  ];
  for (const [overrides, message] of cases) {
    expect(() => new GPURasterTravelTime({...props, ...overrides})).toThrow(message);
  }
  for (const maximumIterations of [-1, 1.5, GPU_RASTER_TRAVEL_TIME_MAXIMUM_ITERATIONS + 1]) {
    expect(() => new GPURasterTravelTime({...props, maximumIterations})).toThrow(
      /^test-travel-time maximumIterations .*\[0, 1024\]/
    );
  }
});

it('refuses mismatched packed ports, unsupported status and aliased writes', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph);
  const {output} = props;
  const short = createTransientView(graph, 'short', 'uint32', 2);
  const wrongFormat = createTransientView(graph, 'wrong', 'float32', 6);
  const cases: [Partial<GPURasterTravelTimeProps>, RegExp][] = [
    [
      {
        medium: {id: 'short', format: 'uint32', storage: {kind: 'buffer', values: short}}
      },
      /^test-travel-time medium .*values must contain exactly one sample per pixel/
    ],
    [{seedMask: short}, /^test-travel-time seedMask must have 6 rows/],
    [
      {seedMask: wrongFormat as unknown as GPURasterTravelTimeProps['seedMask']},
      /^test-travel-time seedMask .*packed.*uint32/
    ],
    [
      {parameters: createTransientView(graph, 'short-parameters', 'float32', 4)},
      /^test-travel-time parameters must contain at least 6 float32 values/
    ],
    [
      {output: {...output, travelTimes: createTransientView(graph, 'short-times', 'float32', 5)}},
      /^test-travel-time output.travelTimes must have 6 rows/
    ],
    [{output: {...output, validity: short}}, /^test-travel-time output.validity must have 6 rows/],
    [
      {output: {...output, status: {...output.status, converged: short}}},
      /^test-travel-time output.status.converged must have 1 rows/
    ],
    [
      {output: {...output, status: {...output.status, iterationLimitReached: undefined!}}},
      /^test-travel-time output.status.iterationLimitReached must contain one packed uint32 row/
    ],
    [
      {output: {...output, status: {...output.status, iterationCount: short}}},
      /^test-travel-time output.status.iterationCount must have 1 rows/
    ],
    [
      {output: {...output, status: {...output.status, complete: short} as typeof output.status}},
      /^test-travel-time output.status.complete is unsupported/
    ],
    [
      {output: {...output, validity: props.seedMask}},
      /^test-travel-time outputs must not share buffers with inputs: output.validity conflicts with seedMask/
    ],
    [
      {
        output: {
          ...output,
          status: {...output.status, converged: output.status.iterationLimitReached}
        }
      },
      /^test-travel-time .*output\[3\].*logical byte ranges must not overlap/
    ]
  ];
  for (const [overrides, message] of cases) {
    expect(() => new GPURasterTravelTime({...props, ...overrides})).toThrow(message);
  }
});

it('refuses inherited completion certificates before reading either getter', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph);
  const statusPrototype = {
    get complete(): never {
      throw new Error('unsupported getter was evaluated');
    }
  };
  const directStatus = Object.assign(Object.create(statusPrototype), props.output.status);
  expect(
    () =>
      new GPURasterTravelTime({
        ...props,
        maximumIterations: 0,
        output: {...props.output, status: directStatus}
      })
  ).toThrow(/^test-travel-time output.status.complete is unsupported/);
  const logicalStatus = Object.assign(Object.create(statusPrototype), {
    converged: 'converged',
    iterationLimitReached: 'limited'
  });
  expect(
    () =>
      new GPURasterTravelTimeOperation({
        grid: props.grid,
        maximumIterations: 0,
        medium: {id: 'medium', format: 'float32', storage: {kind: 'buffer', values: 'medium'}},
        seedMask: 'seeds',
        parameters: 'parameters',
        output: {travelTimes: 'times', validity: 'validity', status: logicalStatus}
      })
  ).toThrow(/^raster-travel-time output.status.complete is unsupported/);
});

it('requires one imported handle for disjoint writable status ranges in the same buffer', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const physical = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
  try {
    const importHandle = (id: string) =>
      graph.importBuffer({id, byteLength: physical.byteLength, usage: physical.usage}, physical);
    const first = importHandle('first-status-handle');
    const second = importHandle('second-status-handle');
    const converged = graph.createDataView(first, {format: 'uint32', byteOffset: 0, length: 1});
    const limitView = (handle: typeof first) =>
      graph.createDataView(handle, {format: 'uint32', byteOffset: 256, length: 1});
    const withLimitHandle = (handle: typeof first) => ({
      ...props,
      output: {...props.output, status: {converged, iterationLimitReached: limitView(handle)}}
    });
    expect(() => new GPURasterTravelTime(withLimitHandle(second))).toThrow(
      /^test-travel-time .*physical buffer.*one imported handle/
    );
    const accepted = new GPURasterTravelTime(withLimitHandle(first));
    expect(accepted.getCommandNodes(graph).some(node => node.id.endsWith('-publish-status'))).toBe(
      true
    );
  } finally {
    physical.destroy();
  }
});

it('preflights caller storage usage and permits retry with the same graph and ID', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph);
  const copyOnly = graph.createTransientBuffer({
    id: 'copy-only-seeds',
    byteLength: 24,
    usage: Buffer.COPY_DST
  });
  const seedMask = graph.createDataView(copyOnly, {format: 'uint32', length: 6});
  const invalid = new GPURasterTravelTime({...props, seedMask});
  expect(() => graph.add(invalid)).toThrow(
    /^test-travel-time seedMask chunk 0 buffer usage must include Buffer.STORAGE/
  );
  const valid = new GPURasterTravelTime({...props, maximumIterations: 1});
  expect(() => graph.add(valid)).not.toThrow();
});

it('preflights medium conversion dispatch before registering scratch and permits a corrected retry', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const width = 8 * graph.device.limits.maxComputeWorkgroupsPerDimension + 1;
  const tooWide = new GPURasterTravelTime({...makeProps(graph, width, 1), maximumIterations: 0});
  expect(() => graph.add(tooWide)).toThrow(
    /^test-travel-time medium conversion grid width and height for the device dispatch limit must be at most/
  );

  const corrected = new GPURasterTravelTime({
    ...makeProps(graph, 8, 1, 'corrected-'),
    maximumIterations: 1
  });
  expect(() => graph.add(corrected)).not.toThrow();
});

it('does not impose the medium conversion dispatch limit on a canonical band', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const width = 8 * graph.device.limits.maxComputeWorkgroupsPerDimension + 1;
  const props = makeProps(graph, width, 1);
  props.medium.validity = createTransientView(graph, 'medium-validity', 'uint32', width);
  expect(() => graph.add(new GPURasterTravelTime({...props, maximumIterations: 0}))).not.toThrow();
});

it('validates texture sample usage and preserves the node bound on texture and zero-sweep routes', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph);
  const makeTexture = (id: string, usage: number) =>
    graph.createTextureView(
      graph.createTransientTexture({
        id,
        format: 'r32float',
        width: props.grid.width,
        height: props.grid.height,
        usage
      })
    );
  const medium = {
    id: 'texture',
    format: 'float32' as const,
    storage: {kind: 'texture' as const, view: makeTexture('unreadable', Texture.COPY_DST)}
  };
  expect(() => new GPURasterTravelTime({...props, medium})).toThrow(
    /^test-travel-time medium.storage.view.texture.usage must include Texture.SAMPLE/
  );
  medium.storage.view = makeTexture('sampled', Texture.SAMPLE);
  const contributor = new GPURasterTravelTime({...props, medium, maximumIterations: 0});
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.some(node => node.id.includes('-sweep-'))).toBe(false);
  expect(getParsedKernelSources(nodes).configurations).toHaveLength(nodes.length);
});

it('checks target graph membership and preflights the raster scratch binding', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const otherGraph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph, 1024, 1024);
  const contributor = new GPURasterTravelTime(props);
  expect(() => contributor.getCommandNodes(otherGraph)).toThrow(
    /^test-travel-time views must belong to the target graph/
  );

  const large = new GPURasterTravelTime(makeProps(otherGraph, 8192, 4097));
  expect(() => large.getCommandNodes(otherGraph)).toThrow(
    /^test-travel-time grid cell scratch needs .* bytes in one binding \(limit 134217728\)/
  );
});

it('captures grid, band and output bindings, and gates both colors and every reduction level', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  // Odd width and enough workgroups to cross a second 256-way reduction level.
  const props = makeProps(graph, 513, 257);
  props.maximumIterations = 2;
  const originalTimes = props.output.travelTimes;
  const contributor = new GPURasterTravelTime(props);
  props.grid.width = 1;
  props.maximumIterations = 0;
  props.medium = makeProps(new GPUCommandGraph(createNullWebGPUDevice())).medium;
  props.output.travelTimes = createTransientView(graph, 'different-output', 'float32', 1);
  props.output.status.converged = createTransientView(graph, 'different-status', 'uint32', 1);

  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(contributor.maximumIterations).toBe(2);
  expect(nodes.every(node => node.id.startsWith('test-travel-time-'))).toBe(true);
  const sweeps = nodes.filter(node => /-color-/.test(node.id));
  const reductions = nodes.filter(node => /-changes-/.test(node.id));
  expect(sweeps).toHaveLength(4);
  expect(reductions).toHaveLength(6);
  for (const node of [...sweeps, ...reductions]) {
    expect(node.type).toBe('compute');
    if (node.type === 'compute') {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
  }
  const {configurations} = getParsedKernelSources(nodes);
  const initialize = configurations.find(kernel => kernel.id.endsWith('-initialize'));
  expect(initialize?.source).toContain('getTravelTimeRatio(spacing.x, sample)');
  expect(initialize?.source).toContain('getTravelTimeRatio(spacing.y, sample)');
  expect(initialize?.source).toContain('return getScaledQuotient(value, step, 1.0, 0);');
  const kernels = configurations.filter(kernel => kernel.id.includes('-color-'));
  expect(kernels.map(kernel => kernel.constants['COLOR'])).toEqual([0, 1, 0, 1]);
  for (const kernel of kernels) {
    expect(kernel.constants['WIDTH']).toBe(513);
    expect(kernel.constants['PAIR_WIDTH']).toBe(257);
    expect(kernel.constants['GROUP_COUNT']).toBe(259);
    expect(kernel.source).toContain('sqrt(linear * linear + quadratic * constantTerm)');
    expect(kernel.source).toContain('workgroupBarrier()');
    expect(kernel.source.indexOf('if (gap >= lowerStep)')).toBeLessThan(
      kernel.source.indexOf('let difference = getTravelTimeRatio(gap, lowerStep)')
    );
    expect(kernel.source).toContain('if (lesser > headroom) { return UNREACHED_TIME; }');
    expect(kernel.source).toContain('return getScaledQuotient(value, step, 1.0, 0);');
    expect(kernel.source).toContain('getTravelTimeRatio(stepScale, lowerStep)');
    expect(kernel.source).toContain('getTravelTimeRatio(stepScale, upperStep)');
    expect(kernel.source).not.toContain('getD8Neighbor');
  }
  const timesNode = nodes.find(node => node.id.endsWith('-publish-times'));
  expect(
    timesNode?.resources?.some(
      resource =>
        'buffer' in resource &&
        resource.buffer === originalTimes &&
        resource.usage === 'storage-read-write'
    )
  ).toBe(true);
});

it('fast marching recovers analytic axial and first diagonal times for rectangular cells', () => {
  const times = marchTravelTimes({
    width: 2,
    height: 2,
    seeds: [1, 0, 0, 0],
    slowness: [1, 1, 1, 1],
    spacing: [2, 1]
  });
  expect(Array.from(times.slice(0, 3))).toEqual([0, 2, 1]);
  expect(times[3]).toBeCloseTo(Math.hypot(2, 1), 12);
});

it('fast marching respects multiple seeds, impassable seeds, and separated components', () => {
  const times = marchTravelTimes({
    width: 8,
    height: 1,
    seeds: [1, 0, 0, 1, 0, 1, 0, 0],
    slowness: [1, 2, 1, 0, 1, 1, NaN, 1]
  });
  expect(Array.from(times)).toEqual([0, 2, 3, Infinity, 1, 0, Infinity, Infinity]);
});

it('at an off-axis receiver the point-source error is less than one fifth of D8 error', () => {
  const width = 65;
  const height = 33;
  const seeds = new Uint32Array(width * height);
  seeds[0] = 1;
  const times = marchTravelTimes({
    width,
    height,
    seeds,
    slowness: new Float64Array(seeds.length).fill(1)
  });
  const exact = Math.hypot(64, 27);
  const eikonalError = Math.abs(times[27 * width + 64] - exact);
  expect(eikonalError).toBeLessThan((getUnitD8Distance(64, 27) - exact) / 5);
  expect(times[33]).toBeCloseTo(33, 12);
});

it('in a two-speed medium the front crosses early into the fast side', () => {
  const fixture = makeRefractionFixture();
  const times = marchTravelTimes(fixture);
  const {crossingOffset, travelTime, straightTime} = fixture.fermat;
  expect(crossingOffset).toBeCloseTo(4.84819, 4);
  expect(Math.abs(times[fixture.receiver] - travelTime)).toBeLessThan(0.35);
  expect(times[fixture.receiver]).toBeLessThan(straightTime - 2);
});

it('documents repeated float32 rounding loss in a one-axis high-dynamic-range corridor', () => {
  const width = 1026;
  const seeds = new Uint32Array(width);
  seeds[0] = 1;
  const slowness = new Float64Array(width).fill(0.75);
  slowness[1] = 2 ** 24;
  const exact = marchTravelTimes({width, height: 1, seeds, slowness});
  const rounded = slowness.subarray(1).reduce((time, step) => Math.fround(time + step), 0);
  expect(exact[width - 1]).toBe(16_777_984);
  expect(Math.fround(exact[width - 1])).toBe(exact[width - 1]);
  expect(rounded).toBe(16_777_216);
});
