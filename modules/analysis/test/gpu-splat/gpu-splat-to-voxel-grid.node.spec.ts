// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUSplatToVoxelGrid,
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS,
  getGPUSplatToVoxelGridParameterValues,
  getSplatVoxelCellIndex
} from '@luma-contributors/analysis/splat-analysis';
import {describe, expect, it} from 'vitest';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  readFloat32
} from '../utils/gpu-contributor-test-utils';

async function readParameterUpload<Parameters>(
  device: Device,
  nodes: readonly GPUCommandNode<Parameters>[]
) {
  const upload = nodes.find(node => node.type === 'copy');
  if (upload?.type !== 'copy') throw new Error('expected a copy node for default voxel parameters');
  const destination = device.createBuffer({byteLength: 24});
  const encoder = device.createCommandEncoder();
  const executable = upload.compile({device});
  try {
    executable.encode({commandEncoder: encoder, getBuffer: () => destination} as never);
    return await readFloat32(destination);
  } finally {
    executable.destroy?.();
    encoder.destroy();
    destination.destroy();
  }
}

function makeFixture(rowCount = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => createTransientView(graph, id, format, length);
  const props = {
    scene: {
      positions: view('positions', 'float32x3', rowCount),
      scales: view('scales', 'float32x3', rowCount),
      rotations: view('rotations', 'float32x4', rowCount),
      opacities: view('opacities', 'float32', rowCount),
      mask: view('mask', 'uint32', rowCount)
    },
    grid: {
      origin: [0, 0, 0] as [number, number, number],
      cellSize: 0.5,
      dimensions: [2, 1, 1] as [number, number, number]
    },
    maximumReachCells: 5,
    minimumAlpha: 0.125,
    output: {
      density: view('density', 'float32', 2),
      occupancy: view('occupancy', 'float32', 2),
      count: view('count', 'uint32', 2),
      status: {
        invalidCount: view('invalid', 'uint32', 1),
        candidateOverflow: view('overflow', 'uint32', 1),
        approximation: view('approximation', 'uint32', 1),
        unresolvedCount: view('unresolved', 'uint32', 1),
        complete: view('complete', 'uint32', 1)
      }
    }
  };
  return {device, graph, props, view};
}

describe('GPUSplatToVoxelGrid construction', () => {
  it('snapshots the grid and view maps and emits parseable, core-sized kernels', async () => {
    const {device, graph, props} = makeFixture();
    try {
      const contributor = new GPUSplatToVoxelGrid(props);
      const changedSettings = new GPUSplatToVoxelGrid({
        ...props,
        id: 'same-voxel-shape',
        grid: {...props.grid, origin: [1, 2, 3], cellSize: 1},
        supportSigma: 2,
        minimumAlpha: 0.25
      });
      const originalDensity = props.output.density;
      props.scene.mask = props.output.count;
      const originalStatus = props.output.status.complete;
      props.output.status.complete = props.output.status.approximation;
      props.output.density = props.scene.opacities;
      props.grid.origin[0] = 1;
      props.grid.dimensions[0] = 100;
      props.grid.cellSize = 2;
      props.maximumReachCells = 8;
      props.minimumAlpha = 1;
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
      expect(
        nodes
          .find(node => node.id.endsWith('-finish'))
          ?.resources?.some(use => 'buffer' in use && use.buffer === originalDensity)
      ).toBe(true);
      expect(
        nodes
          .find(node => node.id.endsWith('-status'))
          ?.resources?.some(use => 'buffer' in use && use.buffer === originalStatus)
      ).toBe(true);
      const kernels = getParsedKernelSources(nodes);
      expect(kernels.configurations).toHaveLength(4);
      const [, scatter] = kernels.configurations;
      const changedNodes = changedSettings.getCommandNodes(graph);
      const changedKernels = getParsedKernelSources(changedNodes);
      expect(await readParameterUpload(device, nodes)).toEqual([0, 0, 0, 0.5, 3, 0.125]);
      expect(await readParameterUpload(device, changedNodes)).toEqual([1, 2, 3, 1, 2, 0.25]);
      expect(changedKernels.configurations.map(kernel => kernel.configurationKey)).toEqual(
        kernels.configurations.map(kernel => kernel.configurationKey)
      );
      expect(scatter.constants).toMatchObject({GRID_COLUMNS: 2, MAXIMUM_REACH_CELLS: 5});
      for (const kernel of kernels.configurations) {
        expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
      }
    } finally {
      device.destroy();
    }
  });

  it('refuses axis, volume, reach and scene row counts one above their named caps', () => {
    const {device, props} = makeFixture(GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS + 1);
    try {
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            grid: {...props.grid, dimensions: [1, GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS + 1, 1]}
          })
      ).toThrow(/^gpu-splat-to-voxel-grid grid\.dimensions\[1\].*8192/);
      // 4051 * 2761 * 3 = 33,554,433. Each individual axis is accepted.
      expect(4051 * 2761 * 3).toBe(GPU_SPLAT_MAXIMUM_VOXEL_CELLS + 1);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            grid: {...props.grid, dimensions: [4051, 2761, 3]}
          })
      ).toThrow(/^gpu-splat-to-voxel-grid grid cell count.*33554432/);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            maximumReachCells: GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS + 1
          })
      ).toThrow(/^gpu-splat-to-voxel-grid maximumReachCells.*8/);
      expect(() => new GPUSplatToVoxelGrid(props)).toThrow(
        /^gpu-splat-to-voxel-grid scene row count.*8388608/
      );
    } finally {
      device.destroy();
    }
  });

  it('refuses incorrect formats and lengths, shared buffers and unsupported ports', () => {
    const {device, props, view} = makeFixture();
    try {
      const {output, scene} = props;
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            scene: {...scene, scales: view('short-scales', 'float32x3', 1)}
          })
      ).toThrow(/^gpu-splat-to-voxel-grid scene\.scales.*2/);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            output: {...output, density: output.count as unknown as GraphDataView<'float32'>}
          })
      ).toThrow(/^gpu-splat-to-voxel-grid output\.density.*float32/);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            output: {...output, count: output.status.complete}
          })
      ).toThrow(/^gpu-splat-to-voxel-grid output\.count.*2/);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            output: {...output, density: scene.opacities}
          })
      ).toThrow(/^gpu-splat-to-voxel-grid.*output\.density.*scene\.opacities/);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            output: {...output, occupancy: output.density}
          })
      ).toThrow(/^gpu-splat-to-voxel-grid.*output\.density.*output\.occupancy/);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            output: {...output, status: {...output.status, overflow: output.status.complete}}
          } as typeof props)
      ).toThrow(/^gpu-splat-to-voxel-grid output\.status\.overflow is unsupported/);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            output: {status: output.status}
          })
      ).toThrow(/^gpu-splat-to-voxel-grid output must give at least one/);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            parameters: view('short-parameters', 'float32', 5)
          })
      ).toThrow(/^gpu-splat-to-voxel-grid parameters.*6/);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
          })
      ).toThrow(/^gpu-splat-to-voxel-grid.*planar/);
    } finally {
      device.destroy();
    }
  });

  it('packs the per-frame affine and thresholds and indexes x fastest', () => {
    const grid = {origin: [-2, 1, 3] as const, cellSize: 0.5, dimensions: [5, 4, 3] as const};
    expect([
      ...getGPUSplatToVoxelGridParameterValues({supportSigma: 2, minimumAlpha: 0.25}, grid)
    ]).toEqual([-2, 1, 3, 0.5, 2, 0.25]);
    expect([...getGPUSplatToVoxelGridParameterValues({}, grid)]).toEqual([
      -2,
      1,
      3,
      0.5,
      3,
      Math.fround(1 / 255)
    ]);
    expect(getSplatVoxelCellIndex(grid.dimensions, 4, 3, 1)).toBe(39);
    expect(() => getGPUSplatToVoxelGridParameterValues({supportSigma: 0}, grid)).toThrow(
      /^gpu-splat-to-voxel-grid supportSigma.*float32/
    );
    expect(() => getGPUSplatToVoxelGridParameterValues({minimumAlpha: 2}, grid)).toThrow(
      /^gpu-splat-to-voxel-grid minimumAlpha.*\[0, 1\]/
    );
  });

  it('rejects unsupported inherited and nonenumerable output status words', () => {
    const {device, props} = makeFixture();
    try {
      const {output} = props;
      const inheritedStatus = Object.assign(
        Object.create({overflow: output.status.complete}),
        output.status
      );
      const hiddenStatus = Object.defineProperty({...output.status}, 'overflow', {
        get() {
          throw new Error('the validator must not read the unwritten word');
        }
      });
      for (const status of [inheritedStatus, hiddenStatus]) {
        expect(() => new GPUSplatToVoxelGrid({...props, output: {...output, status}})).toThrow(
          /^gpu-splat-to-voxel-grid output\.status\.overflow is unsupported/
        );
      }
    } finally {
      device.destroy();
    }
  });

  it('requires a normal float32 cell size in the constructor and parameter packer', () => {
    const {device, props} = makeFixture();
    try {
      const grid = {...props.grid, cellSize: 2 ** -127};
      const error = /^gpu-splat-to-voxel-grid grid\.cellSize must be a finite number/;
      expect(() => new GPUSplatToVoxelGrid({...props, grid})).toThrow(error);
      expect(() => getGPUSplatToVoxelGridParameterValues({}, grid)).toThrow(error);
      expect(getGPUSplatToVoxelGridParameterValues({}, {...grid, cellSize: 2 ** -126})[3]).toBe(
        2 ** -126
      );
    } finally {
      device.destroy();
    }
  });

  it('validates format and ownership of inactive columns without checking physical bindings', () => {
    const {device, graph, props} = makeFixture(0);
    try {
      const buffer = graph.createTransientBuffer({
        id: 'inactive',
        byteLength: 16,
        usage: Buffer.COPY_DST
      });
      const positions = graph.createDataView(buffer, {format: 'float32x3', length: 0});
      const colors = graph.createDataView(buffer, {format: 'float32x4', length: 0});
      const scene = {...props.scene, positions, colors};
      expect(new GPUSplatToVoxelGrid({...props, scene}).getCommandNodes(graph)).toHaveLength(4);
      const foreignGraph = new GPUCommandGraph(device);
      const semanticIds = createTransientView(foreignGraph, 'foreign-ids', 'uint32', 0);
      expect(() =>
        new GPUSplatToVoxelGrid({...props, scene: {...scene, semanticIds}}).getCommandNodes(graph)
      ).toThrow(/^gpu-splat-to-voxel-grid views must belong to the target graph/);
      expect(
        () =>
          new GPUSplatToVoxelGrid({
            ...props,
            scene: {...scene, positions: colors as unknown as GraphDataView<'float32x3'>}
          })
      ).toThrow(/^gpu-splat-to-voxel-grid scene\.positions.*float32x3/);
    } finally {
      device.destroy();
    }
  });

  it('preflights device scratch bytes before declaring nodes and skips zero-row scatter', () => {
    const {device, graph, props} = makeFixture(0);
    try {
      const contributor = new GPUSplatToVoxelGrid(props);
      const limits = device.limits;
      Object.defineProperty(device, 'limits', {
        value: {...limits, maxStorageBufferBindingSize: 55}
      });
      expect(() => contributor.getCommandNodes(graph)).toThrow(
        /^gpu-splat-to-voxel-grid voxel scratch needs 56 bytes in one binding \(limit 55\)/
      );
      Object.defineProperty(device, 'limits', {value: limits});
      expect(contributor.estimatedCommandNodeCount).toBe(4);
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
      expect(getParsedKernelSources(nodes).configurations.map(kernel => kernel.id)).toEqual([
        'gpu-splat-to-voxel-grid-clear',
        'gpu-splat-to-voxel-grid-finish',
        'gpu-splat-to-voxel-grid-status'
      ]);
    } finally {
      device.destroy();
    }
  });
});
