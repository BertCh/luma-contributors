// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  getGPURasterOccupancyFrontiersParameterValues,
  GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH,
  GPURasterOccupancyFrontiers,
  type GPURasterOccupancyFrontiersProps
} from '../../../src/raster-analysis/connected-components/frontiers/index';
import {GPURasterConnectedComponents} from '../../../src/raster-analysis/connected-components/index';
import {createComponentTestOutput} from '../connected-components/connected-components-oracle';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  createFrontierTestOutput,
  enumerateFrontiers,
  frontierGrid,
  frontierScene
} from './occupancy-frontiers-oracle';

const NO_LABEL = 0xffffffff;

function createFixture(capacity = 3, width = 3, height = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const cellCount = width * height;
  let serial = 0;
  const view = <Format extends 'uint32' | 'sint32' | 'float32'>(length: number, format: Format) =>
    createTransientView(graph, `view-${serial++}`, format, length);
  const props: Omit<GPURasterOccupancyFrontiersProps, 'input'> & {
    input: GPURasterBufferBand<'uint32'>;
  } = {
    id: 'frontier-validation',
    grid: frontierGrid(width, height),
    input: {
      id: 'occupancy',
      format: 'uint32',
      storage: {kind: 'buffer', values: view(cellCount, 'uint32')}
    },
    connectivity: 4,
    maximumIterations: 4,
    output: createFrontierTestOutput(length => view(length, 'uint32'), cellCount, capacity)
  };
  return {device, graph, props, view};
}

it('refuses invalid grids, occupancy metadata, connectivity, budgets and source IDs', () => {
  const {device, props, view} = createFixture();
  const {grid, input} = props;
  const reject = (changes: Partial<GPURasterOccupancyFrontiersProps>, message: RegExp) => {
    expect(() => new GPURasterOccupancyFrontiers({...props, ...changes})).toThrow(message);
  };
  try {
    reject(
      {grid: undefined as unknown as typeof grid},
      /^frontier-validation grid must describe a positive raster extent/
    );
    reject(
      {grid: {...grid, width: 0}},
      /^frontier-validation grid dimensions must be positive integers/
    );
    reject(
      {grid: {...grid, width: 1073741824, height: 1}},
      /^frontier-validation grid cell count .*1073741823/
    );
    reject(
      {grid: {...grid, affine: [1, 0, 0, 0, NaN, 0]}},
      /^frontier-validation grid affine must be six finite values/
    );
    reject(
      {grid: {...grid, affine: undefined as unknown as typeof grid.affine}},
      /^frontier-validation grid affine must be six finite values/
    );
    reject(
      {connectivity: undefined as unknown as 4},
      /^frontier-validation connectivity must be 4 or 8/
    );
    reject({connectivity: 6 as 4}, /^frontier-validation connectivity must be 4 or 8/);
    for (const maximumIterations of [0, 1.5, 1025]) {
      reject(
        {maximumIterations},
        /^frontier-validation maximumIterations must be an integer in \[1, 1024\]/
      );
    }
    reject(
      {input: undefined as unknown as typeof input},
      /^frontier-validation input must be a buffer-backed occupancy band/
    );
    reject(
      {input: {...input, storage: {kind: 'texture'}} as unknown as typeof input},
      /^frontier-validation input.storage.kind must be buffer/
    );
    reject(
      {input: {...input, format: 'float32'} as unknown as typeof input},
      /^frontier-validation input.format must be uint32 or sint32/
    );
    reject(
      {input: {...input, offset: 2}},
      /^frontier-validation input.scale and input.offset must be identity \(1 and 0\)/
    );
    reject(
      {input: {...input, storage: {kind: 'buffer'}} as unknown as typeof input},
      /^frontier-validation input.storage.values must contain packed uint32 samples/
    );
    reject(
      {input: {...input, noDataValue: -1}},
      /^frontier-validation input occupancy nodata must fit in uint32/
    );
    reject(
      {input: {...input, storage: {kind: 'buffer', values: view(5, 'uint32')}}},
      /^frontier-validation input occupancy values must contain exactly one sample per pixel/
    );
    reject(
      {input: {...input, validity: view(5, 'uint32')}},
      /^frontier-validation input occupancy validity must contain exactly one flag per pixel/
    );
    reject({sourceIds: view(5, 'uint32')}, /^frontier-validation sourceIds must have 6 rows/);
    reject(
      {sourceIds: view(6, 'float32') as unknown as typeof input.storage.values},
      /^frontier-validation sourceIds must be packed, uint32-aligned uint32/
    );
    reject({parameters: view(1, 'uint32')}, /^frontier-validation parameters must have 2 rows/);
    const signedInput = {
      id: 'log-odds',
      format: 'sint32' as const,
      storage: {kind: 'buffer' as const, values: view(6, 'sint32')}
    };
    reject(
      {input: signedInput, parameters: view(2, 'uint32')},
      /^frontier-validation parameters require uint32 occupancy/
    );
    reject(
      {input: {...signedInput, noDataValue: 0}},
      /^frontier-validation sint32 occupancy uses input.validity for nodata/
    );
    reject(
      {parameters: view(2, 'float32') as unknown as typeof input.storage.values},
      /^frontier-validation parameters must be packed, uint32-aligned uint32/
    );
  } finally {
    device.destroy();
  }
});

it('applies the same device limits to components and frontiers and allows a corrected retry', () => {
  const {device, graph, props, view} = createFixture(3, 32, 1);
  const corrected = {...props, grid: frontierGrid(8, 4), connectivity: 8 as const};
  const componentOutput = createComponentTestOutput(
    (format, length) => view(length, format),
    'uint32',
    32,
    3,
    false
  );
  const addComponents = ({grid, input, connectivity, maximumIterations}: typeof props) =>
    graph.add(
      new GPURasterConnectedComponents({
        id: 'component-validation',
        grid,
        input,
        connectivity,
        maximumIterations,
        output: componentOutput
      })
    );
  const {
    maxComputeWorkgroupsPerDimension,
    maxStorageBufferBindingSize,
    maxStorageBuffersPerShaderStage
  } = device.limits;
  try {
    Object.assign(device.limits, {maxComputeWorkgroupsPerDimension: 2});
    expect(() => addComponents(props)).toThrow(
      /^component-validation grid width must be at most 16/
    );
    expect(() => graph.add(new GPURasterOccupancyFrontiers(props))).toThrow(
      /^frontier-validation grid width must be at most 16/
    );

    Object.assign(device.limits, {
      maxComputeWorkgroupsPerDimension,
      maxStorageBufferBindingSize: 256
    });
    expect(() => addComponents(corrected)).toThrow(
      /^component-validation component adjacency neighbors scratch needs 512 bytes in one binding \(limit 256\)/
    );
    expect(() => graph.add(new GPURasterOccupancyFrontiers(corrected))).toThrow(
      /^frontier-validation component adjacency neighbors scratch needs 512 bytes in one binding \(limit 256\)/
    );

    Object.assign(device.limits, {maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage: 6});
    expect(() => addComponents(corrected)).toThrow(
      /^component-validation storage bindings per shader stage must be at most 6/
    );
    expect(() => graph.add(new GPURasterOccupancyFrontiers(corrected))).toThrow(
      /^frontier-validation storage bindings per shader stage must be at most 6/
    );

    Object.assign(device.limits, {maxStorageBuffersPerShaderStage});
    expect(() => addComponents(corrected)).not.toThrow();
    expect(() => graph.add(new GPURasterOccupancyFrontiers(corrected))).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('packs the native uint32 nodata word and its presence bit for the classifier', () => {
  expect(GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH).toBe(2);
  expect(Array.from(getGPURasterOccupancyFrontiersParameterValues())).toEqual([0, 0]);
  expect(Array.from(getGPURasterOccupancyFrontiersParameterValues(0))).toEqual([1, 0]);
  expect(Array.from(getGPURasterOccupancyFrontiersParameterValues(0xf1234567))).toEqual([
    1, 0xf1234567
  ]);
  for (const noDataValue of [-1, 1.5, 0x100000000]) {
    expect(() => getGPURasterOccupancyFrontiersParameterValues(noDataValue)).toThrow(
      /^getGPURasterOccupancyFrontiersParameterValues noDataValue must be an integer in \[0, 4294967295\]/
    );
  }

  const {device, graph, props, view} = createFixture();
  try {
    props.input.noDataValue = 42;
    props.parameters = view(GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH, 'uint32');
    const contributor = new GPURasterOccupancyFrontiers(props);
    props.parameters = undefined;
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    const shader = sources.get('frontier-validation-classify');
    expect(shader).toContain('(parameters[parametersOffset + 0u] & 1u) != 0u');
    expect(shader).toContain('occupancyValue == parameters[parametersOffset + 1u]');
    expect(shader).not.toContain('occupancyValue == 42u');
  } finally {
    device.destroy();
  }
});

it('refuses invalid compact destinations, unsupported status and aliased buffers', () => {
  const {device, graph, props, view} = createFixture();
  const {output} = props;
  const {frontiers} = output;
  const reject = (modified: typeof output, message: RegExp) => {
    expect(() => new GPURasterOccupancyFrontiers({...props, output: modified})).toThrow(message);
  };
  try {
    reject(
      undefined as unknown as typeof output,
      /^frontier-validation output must contain labels, validity and frontiers/
    );
    reject(
      {...output, frontiers: undefined as unknown as typeof frontiers},
      /^frontier-validation output.frontiers must contain table columns and status/
    );
    reject(
      {
        ...output,
        frontiers: {...frontiers, status: undefined as unknown as typeof frontiers.status}
      },
      /^frontier-validation output.frontiers.status must contain one-row uint32 views/
    );
    reject(
      {...output, labels: view(5, 'uint32')},
      /^frontier-validation output.labels must have 6 rows/
    );
    reject(
      {...output, validity: view(5, 'uint32')},
      /^frontier-validation output.validity must have 6 rows/
    );
    reject(
      {...output, frontiers: {...frontiers, ids: view(7, 'uint32')}},
      /^frontier-validation output.frontiers capacity must be an integer in \[0, 6\]/
    );
    reject(
      {...output, frontiers: {...frontiers, cellCount: view(2, 'uint32')}},
      /^frontier-validation output.frontiers.cellCount must have 3 rows/
    );
    reject(
      {...output, frontiers: {...frontiers, sourceIds: view(2, 'uint32')}},
      /^frontier-validation output.frontiers.sourceIds must have 3 rows/
    );
    reject(
      {
        ...output,
        frontiers: {...frontiers, status: {...frontiers.status, complete: view(2, 'uint32')}}
      },
      /^frontier-validation output.frontiers.status.complete must have 1 rows/
    );
    const unsupported = {...frontiers.status, candidateOverflow: view(1, 'uint32')};
    reject(
      {...output, frontiers: {...frontiers, status: unsupported}},
      /^frontier-validation output.frontiers.status.candidateOverflow has no writer/
    );
    reject(
      {...output, labels: props.input.storage.values},
      /^frontier-validation outputs must not share buffers with inputs: output.labels conflicts with input.storage.values/
    );
    reject(
      {...output, validity: output.labels},
      /^frontier-validation output.labels.*output.validity.*logical byte ranges must not overlap/
    );
    const shared = view(6, 'uint32');
    const ids = graph.createDataView(shared.buffer, {format: 'uint32', length: 3});
    const sourceIds = graph.createDataView(shared.buffer, {
      format: 'uint32',
      byteOffset: 12,
      length: 3
    });
    reject(
      {...output, frontiers: {...frontiers, ids, sourceIds}},
      /^frontier-validation output.frontiers.sourceIds must not share a buffer with read-only output.frontiers.ids/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots the shape, emits bounded neighbors before grouping and gathers only live rows', () => {
  const {device, graph, props, view} = createFixture();
  try {
    props.connectivity = 8;
    props.input.validity = view(6, 'uint32');
    props.input.noDataValue = 42;
    props.sourceIds = view(6, 'uint32');
    const contributor = new GPURasterOccupancyFrontiers(props);
    props.connectivity = 4;
    props.maximumIterations = 1;
    props.grid.width = 1;
    props.input.validity = undefined;
    props.input.noDataValue = undefined;
    props.output.frontiers.status.count = view(2, 'uint32');
    const nodes = contributor.getCommandNodes(graph);
    const classifyId = 'frontier-validation-classify';
    const gatherId = 'frontier-validation-source-ids';
    expect(nodes[0].id).toBe(classifyId);
    expect(nodes[nodes.length - 1].id).toBe(gatherId);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id === 'frontier-validation-components-advance-3')).toBe(true);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(classifyId)).toContain('column >= 3i');
    expect(sources.get(classifyId)).toContain('isUnknownAt(column - 1, row - 1)');
    expect(sources.get(classifyId)).toContain('occupancyValue == 42u');
    expect(sources.get(classifyId)).toContain('observed[observedOffset + cellIndex] == 0u');
    expect(sources.get(gatherId)).toContain('if (index < count[countOffset])');
    expect(sources.get(gatherId)).toContain('inputIds[inputIdsOffset + representative]');
  } finally {
    device.destroy();
  }
});

it('enumerates empty, sealed, diagonal and disconnected frontiers by hand', () => {
  for (const scene of [
    frontierScene(['..', '.#']),
    frontierScene(['.....', '.###.', '.#?#.', '.###.', '.....'])
  ]) {
    expect(enumerateFrontiers(scene, 8).frontiers).toEqual([]);
  }
  const diagonal = frontierScene(['?#', '#.']);
  expect(enumerateFrontiers(diagonal, 4).labels).toEqual(Array(4).fill(NO_LABEL));
  expect(enumerateFrontiers(diagonal, 8).labels).toEqual([NO_LABEL, NO_LABEL, NO_LABEL, 3]);
  const cornerGroups = frontierScene(['?.', '.?']);
  expect(enumerateFrontiers(cornerGroups, 4).frontiers).toEqual([
    {id: 1, sourceId: 1, cellCount: 1},
    {id: 2, sourceId: 2, cellCount: 1}
  ]);
  expect(enumerateFrontiers(cornerGroups, 8).frontiers).toEqual([
    {id: 1, sourceId: 1, cellCount: 2}
  ]);
  const noRowWrapping = frontierScene(['##.', '?##']);
  expect(enumerateFrontiers(noRowWrapping, 8).frontiers).toEqual([]);

  const partial = frontierScene(['..?#.', '#.?##', '.##?.']);
  partial.sourceIds = Uint32Array.from(partial.occupancy, (_, index) => 900 - 7 * index);
  expect(enumerateFrontiers(partial, 4).frontiers).toEqual([
    {id: 1, sourceId: 893, cellCount: 2},
    {id: 14, sourceId: 802, cellCount: 1}
  ]);
  expect(enumerateFrontiers(partial, 4).labels).toEqual([
    NO_LABEL,
    1,
    NO_LABEL,
    NO_LABEL,
    NO_LABEL, // Row 0
    NO_LABEL,
    1,
    NO_LABEL,
    NO_LABEL,
    NO_LABEL, // Row 1
    NO_LABEL,
    NO_LABEL,
    NO_LABEL,
    NO_LABEL,
    14 // Row 2
  ]);
});

it('treats zero-validity and native nodata as unknown and honors nonzero validity', () => {
  const scene = {
    width: 4,
    height: 1,
    occupancy: Uint32Array.of(0, 0, 9, 0),
    validity: Uint32Array.of(7, 0, 7, 1),
    noDataValue: 9
  };
  expect(enumerateFrontiers(scene, 4).validity).toEqual([1, 0, 0, 1]);
});
