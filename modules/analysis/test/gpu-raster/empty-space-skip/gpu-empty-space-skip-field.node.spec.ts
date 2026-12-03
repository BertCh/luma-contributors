// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS,
  GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT,
  GPU_EMPTY_SPACE_SKIP_MISSING,
  GPUEmptySpaceSkipField,
  getGPUEmptySpaceSkipTraversalWGSL,
  type GPUEmptySpaceSkipFieldProps
} from '../../../src/raster-analysis/empty-space-skip/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeEmptySpaceSkipOracle,
  packVolumeOccupancy,
  tracePlainGridDDA
} from './empty-space-skip-oracle';

type RasterInput = Extract<GPUEmptySpaceSkipFieldProps['input'], {kind: 'raster'}>;
type VolumeInput = Extract<GPUEmptySpaceSkipFieldProps['input'], {kind: 'volume'}>;

function createRasterProps(graph: GPUCommandGraph, width = 3, height = 2) {
  const cellCount = width * height;
  const input: RasterInput = {
    kind: 'raster',
    grid: {width, height},
    band: {
      id: 'occupancy',
      format: 'uint32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'values', 'uint32', cellCount)},
      validity: createTransientView(graph, 'validity', 'uint32', cellCount)
    }
  };
  return {
    id: 'skip-test',
    input,
    output: {
      directionalDistances: createTransientView(graph, 'directions', 'uint32', 4 * cellCount),
      chebyshevDistance: createTransientView(graph, 'chebyshev', 'uint32', cellCount),
      status: {complete: createTransientView(graph, 'complete', 'uint32', 1)}
    }
  };
}

function createVolumeProps(graph: GPUCommandGraph, dimensions: VolumeInput['dimensions']) {
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const input: VolumeInput = {
    kind: 'volume',
    dimensions,
    occupancy: createTransientView(graph, 'bits', 'uint32', Math.ceil(cellCount / 32)),
    status: {complete: createTransientView(graph, 'source-complete', 'uint32', 1)}
  };
  return {
    id: 'skip-test',
    input,
    output: {
      directionalDistances: createTransientView(graph, 'directions', 'uint32', 6 * cellCount),
      chebyshevDistance: createTransientView(graph, 'chebyshev', 'uint32', cellCount),
      status: {complete: createTransientView(graph, 'complete', 'uint32', 1)}
    }
  };
}

it('refuses invalid raster dimensions, occupancy bands, and input views', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createRasterProps(graph);
  const {input} = props;
  const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 6);
  const shortView = createTransientView(graph, 'short', 'uint32', 5);
  const reject = (patch: Partial<RasterInput>, expected: RegExp) =>
    expect(() => new GPUEmptySpaceSkipField({...props, input: {...input, ...patch}})).toThrow(
      expected
    );
  const rejectBand = (patch: Partial<RasterInput['band']>, expected: RegExp) =>
    reject({band: {...input.band, ...patch}}, expected);
  expect(
    () => new GPUEmptySpaceSkipField({...props, input: undefined as unknown as RasterInput})
  ).toThrow(/^skip-test input must be a raster or volume/);
  reject({kind: 'mesh' as 'raster'}, /^skip-test input.kind must be raster or volume/);
  reject(
    {grid: undefined as unknown as RasterInput['grid']},
    /^skip-test input.grid must supply width and height/
  );
  reject(
    {grid: {width: 0, height: 2}},
    /^skip-test input.grid.width must be an integer in \[1, 8192\]/
  );
  reject(
    {grid: {width: 2, height: GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS + 1}},
    /^skip-test input.grid.height must be an integer in \[1, 8192\]/
  );
  reject(
    {grid: {width: 8192, height: 513}},
    /^skip-test input grid cellCount must be at most 4194304/
  );
  reject(
    {band: undefined as unknown as RasterInput['band']},
    /^skip-test input.band must be a packed uint32 buffer band/
  );
  rejectBand(
    {format: 'float32' as 'uint32'},
    /^skip-test input.band must be a packed uint32 buffer band/
  );
  rejectBand({noDataValue: 0}, /^skip-test input.band.noDataValue must be omitted/);
  rejectBand({scale: 2}, /^skip-test input.band.scale must be 1 or omitted/);
  rejectBand({offset: -1}, /^skip-test input.band.offset must be 0 or omitted/);
  rejectBand(
    {storage: {kind: 'buffer', values: wrongFormat as unknown as typeof shortView}},
    /^skip-test input.band.storage.values must be packed, uint32-aligned uint32/
  );
  rejectBand(
    {storage: {kind: 'buffer', values: shortView}},
    /^skip-test input.band.storage.values must have 6 rows/
  );
  rejectBand(
    {validity: wrongFormat as unknown as typeof shortView},
    /^skip-test input.band.validity must be packed, uint32-aligned uint32/
  );
  rejectBand({validity: shortView}, /^skip-test input.band.validity must have 6 rows/);
});

it('refuses malformed packed volume inputs and completeness certificates', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createVolumeProps(graph, [2, 3, 7]);
  const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 2);
  const wrongLength = createTransientView(graph, 'wrong-length', 'uint32', 3);
  const reject = (patch: Partial<VolumeInput>, expected: RegExp) =>
    expect(() => new GPUEmptySpaceSkipField({...props, input: {...props.input, ...patch}})).toThrow(
      expected
    );
  reject(
    {dimensions: [2, 3] as unknown as VolumeInput['dimensions']},
    /^skip-test input.dimensions must have exactly 3 axes/
  );
  reject(
    {dimensions: [2, 3, 1.5]},
    /^skip-test input.dimensions\[2\] must be an integer in \[1, 8192\]/
  );
  reject(
    {occupancy: wrongFormat as unknown as typeof wrongLength},
    /^skip-test input.occupancy must be packed, uint32-aligned uint32/
  );
  reject({occupancy: wrongLength}, /^skip-test input.occupancy must have 2 rows/);
  reject(
    {status: null as unknown as VolumeInput['status']},
    /^skip-test input.status must supply complete when given/
  );
  reject(
    {status: {} as NonNullable<VolumeInput['status']>},
    /^skip-test input.status.complete must be one packed uint32 view/
  );
  reject(
    {status: {complete: wrongFormat as unknown as typeof wrongLength}},
    /^skip-test input.status.complete must be packed, uint32-aligned uint32/
  );
  reject({status: {complete: wrongLength}}, /^skip-test input.status.complete must have 1 rows/);
  reject(
    {authoritative: 1 as unknown as boolean, status: undefined},
    /^skip-test input\.authoritative must be a boolean when given$/
  );
  reject(
    {authoritative: true},
    /^skip-test input\.authoritative may be true only when input\.status is omitted$/
  );
});

it('refuses unsupported output status and invalid destination layouts', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createRasterProps(graph);
  const {output} = props;
  const wrongLength = createTransientView(graph, 'wrong-length', 'uint32', 5);
  const wrongFormat = createTransientView(
    graph,
    'wrong-format',
    'sint32',
    6
  ) as unknown as typeof wrongLength;
  const reject = (patch: Partial<GPUEmptySpaceSkipFieldProps['output']>, expected: RegExp) =>
    expect(() => new GPUEmptySpaceSkipField({...props, output: {...output, ...patch}})).toThrow(
      expected
    );
  expect(
    () => new GPUEmptySpaceSkipField({...props, output: undefined as unknown as typeof output})
  ).toThrow(/^skip-test output must be given/);
  reject(
    {status: undefined as unknown as typeof output.status},
    /^skip-test output.status must supply complete/
  );
  reject(
    {directionalDistances: wrongFormat},
    /^skip-test output.directionalDistances must be packed, uint32-aligned uint32/
  );
  reject(
    {directionalDistances: wrongLength},
    /^skip-test output.directionalDistances must have 24 rows/
  );
  reject(
    {chebyshevDistance: wrongFormat},
    /^skip-test output.chebyshevDistance must be packed, uint32-aligned uint32/
  );
  reject({chebyshevDistance: wrongLength}, /^skip-test output.chebyshevDistance must have 6 rows/);
  reject(
    {status: {...output.status, approximation: wrongLength} as typeof output.status},
    /^skip-test output\.status\.approximation has no writer; supported fields: complete$/
  );
  reject(
    {status: {complete: wrongFormat}},
    /^skip-test output.status.complete must be packed, uint32-aligned uint32/
  );
  reject({status: {complete: wrongLength}}, /^skip-test output.status.complete must have 1 rows/);
});

it('refuses aliased ports and views owned by a different graph', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createRasterProps(graph);
  const {output} = props;
  expect(
    () =>
      new GPUEmptySpaceSkipField({
        ...props,
        output: {...output, chebyshevDistance: props.input.band.storage.values}
      })
  ).toThrow(
    /^skip-test outputs must not share buffers with inputs: output.chebyshevDistance conflicts with input.band.storage.values/
  );
  const aliasedStatus = graph.createDataView(output.chebyshevDistance.buffer, {
    format: 'uint32',
    length: 1
  });
  expect(
    () =>
      new GPUEmptySpaceSkipField({
        ...props,
        output: {...output, status: {complete: aliasedStatus}}
      })
  ).toThrow(
    /^skip-test output.directionalDistances, output.chebyshevDistance and output.status.complete must use distinct buffers/
  );
  expect(() =>
    new GPUEmptySpaceSkipField(props).getCommandNodes(new GPUCommandGraph(createNullWebGPUDevice()))
  ).toThrow(/^skip-test views must belong to the target graph/);
});

it('refuses distinct imported buffer wrappers with the same native handle', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = createRasterProps(graph);
  const occupancy = device.createBuffer({byteLength: 24, usage: Buffer.STORAGE});
  const distance = device.createBuffer({byteLength: 24, usage: Buffer.STORAGE});
  try {
    props.input.band.storage.values = importGraphBuffer(
      graph,
      'imported-occupancy',
      occupancy,
      'uint32'
    );
    props.output.chebyshevDistance = importGraphBuffer(
      graph,
      'imported-distance',
      distance,
      'uint32'
    );
    // Null buffers have a primitive handle. Distinct wrapper identities remain valid.
    expect(() => new GPUEmptySpaceSkipField(props)).not.toThrow();

    const sharedNativeHandle = {};
    Object.defineProperty(occupancy, 'handle', {value: sharedNativeHandle});
    Object.defineProperty(distance, 'handle', {value: sharedNativeHandle});
    expect(() => new GPUEmptySpaceSkipField(props)).toThrow(
      /^skip-test input\.band\.storage\.values and output\.chebyshevDistance must use one graph handle for the same writable physical buffer$/
    );
  } finally {
    occupancy.destroy();
    distance.destroy();
  }
});

it('captures the view map and dispatches exact bounded scan and tree passes', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createRasterProps(graph, 263, 3);
  const originalComplete = props.output.status.complete;
  const field = new GPUEmptySpaceSkipField(props);
  props.input.grid.width = 1;
  props.input.band.validity = undefined;
  props.output.status.complete = props.output.chebyshevDistance;
  const nodes = field.getCommandNodes(graph);
  expect(field.cellCount).toBe(789);
  expect(nodes.length).toBeLessThanOrEqual(field.estimatedCommandNodeCount);
  const publication = nodes.at(-1);
  expect(publication?.id).toBe('skip-test-complete');
  const writableResource = publication?.resources?.find(
    resource => resource.usage === 'storage-read-write'
  );
  const destination = writableResource && 'buffer' in writableResource && writableResource.buffer;
  expect(destination).toBe(originalComplete);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  expect(kernels.every(kernel => getStorageBindingCount(kernel.source) <= 8)).toBe(true);
  const forward = kernels.find(kernel => kernel.id === 'skip-test-direction-0-prepare');
  const reverse = kernels.find(kernel => kernel.id === 'skip-test-direction-1-prepare');
  const vertical = kernels.find(kernel => kernel.id === 'skip-test-direction-2-prepare');
  expect(forward?.constants).toMatchObject({AXIS_LENGTH: 263, AXIS_STRIDE: 1, REVERSE_LINE: 0});
  expect(forward?.source).toContain('validity[validityOffset + cell] == 0u');
  expect(reverse?.constants).toMatchObject({AXIS_LENGTH: 263, AXIS_STRIDE: 1, REVERSE_LINE: 1});
  expect(vertical?.constants).toMatchObject({AXIS_LENGTH: 3, AXIS_STRIDE: 263, REVERSE_LINE: 0});
  expect(
    kernels.some(
      kernel => kernel.id.includes('direction-0-scan') && kernel.source.includes('segmentFlags')
    )
  ).toBe(true);
  const query = kernels.find(kernel => kernel.id === 'skip-test-chebyshev-0-distance');
  expect(query?.constants).toMatchObject({LEAF_COUNT: 4, LEVEL_COUNT: 2});
  expect(query?.source).toContain('lineTree[treeBase + left] <= radius');
});

it('bounds the maximal cell shape and the degenerate axes without allocating GPU data', () => {
  const maximumGraph = new GPUCommandGraph(createNullWebGPUDevice());
  const maximum = new GPUEmptySpaceSkipField(createVolumeProps(maximumGraph, [16, 8192, 32]));
  expect(maximum.cellCount).toBe(GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT);
  expect(maximum.getCommandNodes(maximumGraph).length).toBeLessThanOrEqual(
    maximum.estimatedCommandNodeCount
  );

  const singletonGraph = new GPUCommandGraph(createNullWebGPUDevice());
  const singleton = new GPUEmptySpaceSkipField(createVolumeProps(singletonGraph, [1, 1, 1]));
  expect(singleton.getCommandNodes(singletonGraph).map(node => node.id)).toEqual([
    'skip-test-axis-0-singleton',
    'skip-test-axis-1-singleton',
    'skip-test-axis-2-singleton',
    'skip-test-chebyshev-x',
    'skip-test-complete'
  ]);
  expect(getGPUEmptySpaceSkipTraversalWGSL()).not.toContain('emptySpaceSkipReadChebyshev(');
  expect(getGPUEmptySpaceSkipTraversalWGSL(true)).toContain(
    'emptySpaceSkipReadChebyshev(cellIndex)'
  );
});

it('hand-checks asymmetric directions, diagonal clearance and volume word boundaries', () => {
  const missing = GPU_EMPTY_SPACE_SKIP_MISSING;
  const raster = computeEmptySpaceSkipOracle([3, 2], [0, 1, 0, 0, 0, 1]);
  expect(raster.directionalDistances.slice(0, 12)).toEqual([
    missing,
    1,
    missing,
    missing,
    0,
    0,
    0,
    0,
    1,
    missing,
    missing,
    1
  ]);
  expect(raster.chebyshevDistance).toEqual([1, 0, 1, 1, 1, 0]);

  const occupied = new Uint32Array(42);
  occupied[31] = 2;
  occupied[32] = 1;
  expect(Array.from(packVolumeOccupancy(occupied))).toEqual([0x80000000, 1]);
  const volume = computeEmptySpaceSkipOracle([2, 3, 7], occupied);
  expect(volume.directionalDistances.slice(0, 6)).toEqual(Array(6).fill(missing));
  expect(volume.directionalDistances.slice(6, 12)).toEqual([
    missing,
    missing,
    missing,
    missing,
    missing,
    5
  ]);
  expect(volume.chebyshevDistance[0]).toBe(5);
  expect(volume.chebyshevDistance[31]).toBe(0);
  expect(computeEmptySpaceSkipOracle([1, 1], [0])).toEqual({
    directionalDistances: Array(4).fill(missing),
    chebyshevDistance: [missing]
  });
});

it('hand-checks plain DDA corner ties, reverse boundary starts and endpoint exclusion', () => {
  const shape = [3, 3] as const;
  const occupied = [0, 1, 0, 1, 0, 0, 0, 0, 1];
  expect(
    tracePlainGridDDA(shape, occupied, [
      [-128, -128, 0],
      [640, 640, 0]
    ])
  ).toEqual({
    cellIndex: 8,
    iterationCount: 3,
    complete: 1
  });
  expect(
    tracePlainGridDDA(shape, occupied, [
      [768, 768, 0],
      [0, 0, 0]
    ]).cellIndex
  ).toBe(8);
  expect(
    tracePlainGridDDA(shape, occupied, [
      [128, 128, 0],
      [512, 512, 0]
    ]).cellIndex
  ).toBe(GPU_EMPTY_SPACE_SKIP_MISSING);
  expect(
    tracePlainGridDDA(shape, occupied, [
      [128, 256, 0],
      [128, 0, 0]
    ]).cellIndex
  ).toBe(GPU_EMPTY_SPACE_SKIP_MISSING);
  expect(
    tracePlainGridDDA(shape, occupied, [
      [256, 128, 0],
      [256, 128, 0]
    ]).cellIndex
  ).toBe(1);
});
