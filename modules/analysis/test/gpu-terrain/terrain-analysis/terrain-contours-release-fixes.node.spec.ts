// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, DrawCommandBuffer, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUTerrainContours,
  type GPUTerrainContoursProps
} from '../../../src/gpu-terrain/terrain-analysis/gpu-terrain-contours';
import {
  createInputBuffer,
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

function createContourProps(graph: GPUCommandGraph) {
  return {
    grid: {
      width: 2,
      height: 2,
      affine: [1, 0, 0, 0, 1, 0] as [number, number, number, number, number, number],
      pixelInterpretation: 'area'
    },
    elevation: {
      id: 'elevation',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'elevation', 'float32', 4)}
    },
    levels: [
      {
        level: 0.5,
        vertices: createTransientView(graph, 'vertices', 'float32x2', 4),
        status: {count: createTransientView(graph, 'count', 'uint32', 1)}
      }
    ],
    output: {status: {overflow: createTransientView(graph, 'overflow', 'uint32', 1)}}
  } satisfies GPUTerrainContoursProps;
}

it('rejects a custom draw sharing its level count buffer before graph attachment', () => {
  const device = createNullWebGPUDevice();
  const commands = new DrawCommandBuffer(device, {type: 'draw', capacity: 2});
  try {
    const graph = new GPUCommandGraph(device);
    const props = createContourProps(graph);
    const draw = commands.importToGraph(graph);
    const words = graph.createDataView(draw.buffer, {format: 'uint32', length: 4});
    const count = graph.createDataView(draw.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 16
    });
    const level = {
      ...props.levels[0],
      draw: {...draw, words, capacity: 1},
      drawLayout: 'line-list' as const,
      status: {count}
    };
    expect(() => new GPUTerrainContours({...props, levels: [level]})).toThrow(
      /terrain-contours levels\[0\]\.draw must not share a buffer with read-only levels\[0\]\.status\.count/
    );
    const compiled = graph.compile();
    try {
      expect(compiled.stats.nodeOrder).toEqual([]);
    } finally {
      compiled.destroy();
    }
  } finally {
    commands.destroy();
    device.destroy();
  }
});

it('rejects disjoint count and required-count views in one level buffer before graph attachment', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createContourProps(graph);
    const statusBuffer = createTransientView(graph, 'level-status', 'uint32', 2).buffer;
    const count = graph.createDataView(statusBuffer, {format: 'uint32', length: 1});
    const requiredCount = graph.createDataView(statusBuffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const level = {...props.levels[0], status: {count, requiredCount}};
    expect(() => new GPUTerrainContours({...props, levels: [level]})).toThrow(
      /terrain-contours levels\[0\]\.status\.requiredCount and levels\[0\]\.status\.count must use separate buffers/
    );
    const compiled = graph.compile();
    try {
      expect(compiled.stats.nodeOrder).toEqual([]);
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('checks the selected indirect record at a nonzero view offset against physical aliases', () => {
  const device = createNullWebGPUDevice();
  const commands = new DrawCommandBuffer(device, {type: 'draw', capacity: 3});
  const borrowed = device.createBuffer({
    byteLength: commands.buffer.byteLength,
    usage: commands.buffer.usage
  });
  try {
    const nativeHandle = {};
    Object.defineProperty(commands.buffer, 'handle', {value: nativeHandle});
    Object.defineProperty(borrowed, 'handle', {value: nativeHandle});
    const graph = new GPUCommandGraph(device);
    const props = createContourProps(graph);
    const draw = commands.importToGraph(graph);
    const words = graph.createDataView(draw.buffer, {
      format: 'uint32',
      length: 8,
      byteOffset: 16
    });
    const levels = [{...props.levels[0], draw: {...draw, words, capacity: 2}, drawCommandIndex: 1}];
    const alias = graph.importBuffer(
      {id: 'draw-alias', byteLength: borrowed.byteLength, usage: borrowed.usage},
      borrowed
    );
    const overlapping = graph.createDataView(alias, {
      format: 'uint32',
      length: 1,
      byteOffset: 36
    });
    expect(
      () => new GPUTerrainContours({...props, levels, output: {status: {overflow: overlapping}}})
    ).toThrow(/terrain-contours levels\[0\]\.draw.*output\.status\.overflow.*must not overlap/);

    const disjoint = graph.createDataView(draw.buffer, {
      format: 'uint32',
      length: 2,
      byteOffset: 28
    });
    const contours = new GPUTerrainContours({
      ...props,
      levels,
      output: {status: {overflow: disjoint}}
    });
    expect(contours.getCommandNodes(graph).at(-1)?.id).toBe('terrain-contours-overflow-0');
  } finally {
    borrowed.destroy();
    commands.destroy();
    device.destroy();
  }
});

it('rejects overlapping level counts and vertices and accepts disjoint live slices', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createContourProps(graph);
    const counts = createTransientView(graph, 'counts', 'uint32', 2);
    const vertices = createTransientView(graph, 'shared-vertices', 'float32x2', 6);
    const count = (byteOffset: number) =>
      graph.createDataView(counts.buffer, {format: 'uint32', length: 1, byteOffset});
    const vertexSlice = (byteOffset: number, length: number) =>
      graph.createDataView(vertices.buffer, {format: 'float32x2', length, byteOffset});
    const first = {level: 0.5, vertices: vertexSlice(0, 4), capacity: 1, status: {count: count(0)}};
    const second = {level: 100, vertices: vertexSlice(16, 4), status: {count: count(4)}};
    expect(
      () =>
        new GPUTerrainContours({...props, levels: [first, {...second, status: {count: count(0)}}]})
    ).toThrow(/levels\[0\]\.status\.count.*levels\[1\]\.status\.count.*must not overlap/);
    expect(
      () =>
        new GPUTerrainContours({
          ...props,
          levels: [first, {...second, vertices: vertexSlice(8, 4)}]
        })
    ).toThrow(/levels\[0\]\.vertices.*levels\[1\]\.vertices.*must not overlap/);

    const contours = new GPUTerrainContours({...props, levels: [first, second]});
    expect(() => graph.add(contours)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('rejects a count that aliases another level threshold across physical buffer imports', () => {
  const device = createNullWebGPUDevice();
  const ramp = createInputBuffer(device, Float32Array.of(-1, 1, -1, 1));
  const thresholds = createInputBuffer(device, Float32Array.of(100, 100));
  try {
    const graph = new GPUCommandGraph(device);
    const props = createContourProps(graph);
    const importBuffer = (id: string, buffer: typeof ramp) =>
      graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer);
    const values = graph.createDataView(importBuffer('ramp', ramp), {format: 'float32', length: 4});
    const elevation = {...props.elevation, storage: {kind: 'buffer' as const, values}};
    const thresholdBuffer = importBuffer('thresholds', thresholds);
    const count = graph.createDataView(importBuffer('count-alias', thresholds), {
      format: 'uint32',
      length: 1
    });
    const threshold = (byteOffset: number) =>
      graph.createDataView(thresholdBuffer, {format: 'float32', length: 1, byteOffset});
    const first = {...props.levels[0], status: {count}};
    const second = {
      level: threshold(0),
      vertices: createTransientView(graph, 'second-vertices', 'float32x2', 4),
      status: {count: createTransientView(graph, 'second-count', 'uint32', 1)}
    };
    expect(() => new GPUTerrainContours({...props, elevation, levels: [first, second]})).toThrow(
      /terrain-contours levels\[0\]\.status\.count and levels\[1\]\.level.*must not overlap/
    );
    expect(() => new GPUTerrainContours({...props, elevation, levels: [second, first]})).toThrow(
      /terrain-contours levels\[1\]\.status\.count and levels\[0\]\.level.*must not overlap/
    );
    const countFromThresholdHandle = graph.createDataView(thresholdBuffer, {
      format: 'uint32',
      length: 1
    });
    const firstWithSharedHandle = {...first, status: {count: countFromThresholdHandle}};
    expect(
      () => new GPUTerrainContours({...props, elevation, levels: [firstWithSharedHandle, second]})
    ).toThrow(/levels\[0\]\.status\.count and levels\[1\]\.level.*must not overlap/);
    const contours = new GPUTerrainContours({
      ...props,
      elevation,
      levels: [firstWithSharedHandle, {...second, level: threshold(4)}]
    });
    expect(contours.getCommandNodes(graph).at(-1)?.id).toBe('terrain-contours-overflow-1');
  } finally {
    thresholds.destroy();
    ramp.destroy();
    device.destroy();
  }
});

it('bounds verticesPerInstance to the positive uint32 range', () => {
  const device = createNullWebGPUDevice();
  const commands = new DrawCommandBuffer(device, {type: 'draw', capacity: 1});
  try {
    const graph = new GPUCommandGraph(device);
    const props = createContourProps(graph);
    const draw = commands.importToGraph(graph);
    const create = (verticesPerInstance: number) =>
      new GPUTerrainContours({...props, levels: [{...props.levels[0], draw, verticesPerInstance}]});
    for (const invalid of [0, 1.5, 0x100000000]) {
      expect(() => create(invalid)).toThrow(/verticesPerInstance.*\[1, 4294967295\]/);
    }
    expect(create(1)).toBeInstanceOf(GPUTerrainContours);
    const kernels = getGPUCommandNodeKernelSources(create(0xffffffff).getCommandNodes(graph));
    expect(kernels.find(kernel => kernel.id.endsWith('-draw'))?.source).toContain('4294967295u');
  } finally {
    commands.destroy();
    device.destroy();
  }
});

it('uses inherited construction fields and keeps the original GPU views for lowering', () => {
  const device = createNullWebGPUDevice();
  const commands = new DrawCommandBuffer(device, {type: 'draw', capacity: 2});
  try {
    const graph = new GPUCommandGraph(device);
    const props = createContourProps(graph);
    const {grid, elevation, output} = props;
    const source = elevation.storage.values;
    const {vertices, status} = props.levels[0];
    const {count} = status;
    const {overflow} = output.status;
    const draw = commands.importToGraph(graph);
    const level = {...props.levels[0], status: Object.create(status) as typeof status, draw};
    const levels = [Object.create(level) as typeof level];
    const inherited = {
      grid: Object.create(grid) as typeof grid,
      elevation: Object.create(elevation) as typeof elevation,
      levels,
      output: {status: Object.create(output.status) as typeof output.status}
    };
    const contours = new GPUTerrainContours(Object.create(inherited) as typeof inherited);

    grid.width = 1;
    grid.affine[0] = 9;
    elevation.storage.values = createTransientView(graph, 'replacement-input', 'float32', 1);
    status.count = overflow;
    output.status.overflow = count;
    draw.recordByteLength = 20;
    level.level = 100;
    levels.length = 0;

    expect(contours.props.grid).toMatchObject({width: 2, affine: [1, 0, 0, 0, 1, 0]});
    expect(contours.props.elevation.storage).toMatchObject({values: source});
    expect(contours.props.levels[0].level).toBe(0.5);
    expect(contours.props.levels[0].vertices).toBe(vertices);
    expect(contours.props.levels[0].status.count).toBe(count);
    expect(contours.props.levels[0].draw?.words).toBe(draw.words);
    expect(contours.props.output.status.overflow).toBe(overflow);
    expect(contours.getCommandNodes(graph).map(node => node.id)).toContain(
      'terrain-contours-level-0-scatter'
    );
  } finally {
    commands.destroy();
    device.destroy();
  }
});
