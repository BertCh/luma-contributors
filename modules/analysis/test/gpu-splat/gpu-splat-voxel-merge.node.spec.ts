// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUSplatVoxelMerge,
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY,
  GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL,
  GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS,
  getGPUSplatVoxelMergeParameterValues,
  type GPUSplatVoxelMergeProps
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  readFloat32
} from '../utils/gpu-contributor-test-utils';
import {makeMergeProps} from './gpu-splat-voxel-merge-test-utils';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let identifier = 0;
  const view = <Format extends 'float32x3' | 'float32x4' | 'float32' | 'uint32' | 'unorm8x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `merge-column-${identifier++}`, format, length);
  return {device, graph, view, props: makeMergeProps(view)};
}

async function readParameterUpload(
  device: ReturnType<typeof createNullWebGPUDevice>,
  nodes: readonly GPUCommandNode<void>[]
) {
  const upload = nodes.find(node => node.type === 'copy');
  if (upload?.type !== 'copy') throw new Error('expected the fallback parameter upload');
  const destination = device.createBuffer({byteLength: 20});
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

it('refuses rows, output capacity, grid axis, grid volume and voxel walks above their caps', () => {
  const {device, props, view} = makeFixture();
  try {
    const tooManyRows = GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS + 1;
    const cases: [GPUSplatVoxelMergeProps, RegExp][] = [
      [makeMergeProps(view, tooManyRows), /^gpu-splat-voxel-merge scene row count.*1048576/],
      [
        {...props, outputCapacity: GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY + 1},
        /^gpu-splat-voxel-merge outputCapacity.*1048576/
      ],
      [
        {...props, maximumRowsPerVoxel: GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL + 1},
        /^gpu-splat-voxel-merge maximumRowsPerVoxel.*4096/
      ],
      [
        {
          ...props,
          grid: {...props.grid, dimensions: [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS + 1, 1, 1]}
        },
        /^gpu-splat-voxel-merge grid\.dimensions\[0\].*8192/
      ],
      [
        {...props, grid: {...props.grid, dimensions: [4051, 2761, 3]}},
        /^gpu-splat-voxel-merge grid cell count.*33554432/
      ]
    ];
    for (const [invalid, expected] of cases) {
      expect(() => new GPUSplatVoxelMerge(invalid)).toThrow(expected);
    }
  } finally {
    device.destroy();
  }
});

it('checks packed formats, column lengths, scalar statuses, optional pairs and the native context', () => {
  const {device, props, view} = makeFixture();
  try {
    const cases: [GPUSplatVoxelMergeProps, RegExp][] = [
      [
        {...props, scene: {...props.scene, colors: view('unorm8x4', 4)}},
        /^gpu-splat-voxel-merge output\.colors format must match scene\.colors/
      ],
      [
        {...props, scene: {...props.scene, rotations: view('float32x4', 3)}},
        /^gpu-splat-voxel-merge scene\.rotations must have 4 rows/
      ],
      [
        {...props, parameters: view('float32', 6)},
        /^gpu-splat-voxel-merge parameters must have 5 rows/
      ],
      [
        {
          ...props,
          output: {
            ...props.output,
            rowStatus: view('float32', 2) as unknown as GraphDataView<'uint32'>
          }
        },
        /^gpu-splat-voxel-merge output\.rowStatus.*uint32/
      ],
      [
        {...props, output: {...props.output, outputRows: view('uint32', 2)}},
        /^gpu-splat-voxel-merge output\.outputRows must have 4 rows/
      ],
      [
        {
          ...props,
          output: {...props.output, status: {...props.output.status, count: view('uint32', 2)}}
        },
        /^gpu-splat-voxel-merge output\.status\.count must have 1 rows/
      ],
      [
        {
          ...props,
          output: {
            ...props.output,
            status: {
              ...props.output.status,
              unresolvedCount: view('uint32', 1)
            } as typeof props.output.status
          }
        },
        /^gpu-splat-voxel-merge output\.status\.unresolvedCount is unsupported/
      ],
      [
        {...props, output: {...props.output, semanticIds: undefined}},
        /^gpu-splat-voxel-merge output\.semanticIds must be given exactly when scene\.semanticIds/
      ]
    ];
    for (const [invalid, expected] of cases) {
      expect(() => new GPUSplatVoxelMerge(invalid)).toThrow(expected);
    }
    expect(
      () =>
        new GPUSplatVoxelMerge({
          ...props,
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'great-circle',
            units: 'meters',
            sphereRadius: 6371000
          }
        })
    ).toThrow(/^gpu-splat-voxel-merge/);
    expect(() => getGPUSplatVoxelMergeParameterValues({minimumScale: 0}, props.grid)).toThrow(
      /^gpu-splat-voxel-merge minimumScale must be a finite number/
    );
    expect(
      Array.from(getGPUSplatVoxelMergeParameterValues({minimumScale: 0.125}, props.grid))
    ).toEqual([-1, -1, -1, 2, 0.125]);
  } finally {
    device.destroy();
  }
});

it('refuses shared output buffers, even when the logical ranges differ', () => {
  const {device, graph, props, view} = makeFixture();
  try {
    expect(
      () =>
        new GPUSplatVoxelMerge({...props, output: {...props.output, outputRows: props.scene.mask}})
    ).toThrow(
      /^gpu-splat-voxel-merge outputs must not share buffers with inputs: output\.outputRows conflicts with scene\.mask/
    );
    const shared = view('uint32', 4);
    const rowStatus = graph.createDataView(shared.buffer, {
      format: 'uint32',
      length: 2,
      byteOffset: 8
    });
    const sourceCounts = graph.createDataView(shared.buffer, {format: 'uint32', length: 2});
    expect(
      () => new GPUSplatVoxelMerge({...props, output: {...props.output, rowStatus, sourceCounts}})
    ).toThrow(
      /^gpu-splat-voxel-merge output\.rowStatus must not share a buffer with output\.sourceCounts/
    );
  } finally {
    device.destroy();
  }
});

it('rejects inherited and nonenumerable unsupported writable status views before reading them', () => {
  const {device, props, view} = makeFixture();
  try {
    const stale = view('uint32', 1);
    const inherited = Object.assign(Object.create({converged: stale}), props.output.status);
    const hidden = Object.defineProperty({...props.output.status}, 'unresolvedCount', {
      get: () => {
        throw new Error('unsupported accessor was invoked');
      }
    });
    for (const [status, name] of [
      [inherited, 'converged'],
      [hidden, 'unresolvedCount']
    ] as const) {
      expect(() => new GPUSplatVoxelMerge({...props, output: {...props.output, status}})).toThrow(
        `output.status.${name} is unsupported`
      );
    }
  } finally {
    device.destroy();
  }
});

it('binds matching packed colour as one uint32 word per row', () => {
  const {device, graph, props, view} = makeFixture();
  try {
    const producer = new GPUSplatVoxelMerge({
      ...props,
      scene: {...props.scene, colors: view('unorm8x4', 4)},
      output: {...props.output, colors: view('unorm8x4', 2)}
    });
    const kernels = getParsedKernelSources(producer.getCommandNodes(graph));
    const attributes = kernels.configurations.find(({id}) => id.endsWith('-attributes'));
    expect(attributes?.source).toContain('var<storage, read> colors: array<u32>');
    expect(attributes?.source).toContain('unpack4x8unorm(colors[colorsOffset + row])');
    expect(attributes?.source).toContain(
      'outputColors[outputColorsOffset + index] = pack4x8unorm(color)'
    );
    expect(auditWGSLModule(attributes!.source, attributes!.constants)).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('rejects the subnormal cell size outside the grouping domain', () => {
  const {device, props} = makeFixture();
  try {
    const grid = {origin: [0, 0, 0], dimensions: [1, 1, 1], cellSize: 2 ** -127} as const;
    expect(() => getGPUSplatVoxelMergeParameterValues({}, grid)).toThrow(
      /^gpu-splat-voxel-merge grid\.cellSize must be a finite number/
    );
    expect(() => new GPUSplatVoxelMerge({...props, grid})).toThrow(
      /^gpu-splat-voxel-merge grid\.cellSize must be a finite number/
    );
  } finally {
    device.destroy();
  }
});

it('checks ownership and format of inactive views without checking their physical bindings', () => {
  const {device, graph, view} = makeFixture();
  try {
    const buffer = graph.createTransientBuffer({
      id: 'unbound-scales',
      byteLength: 24,
      usage: Buffer.COPY_DST
    });
    const props = makeMergeProps(view, 0, 2);
    const scales = graph.createDataView(buffer, {format: 'float32x3', length: 2});
    const empty = new GPUSplatVoxelMerge({...props, output: {...props.output, scales}});
    expect(
      empty.getCommandNodes(graph).find(node => node.id.endsWith('-publish-mask'))?.resources
    ).toContainEqual(
      expect.objectContaining({buffer: props.output.positions, usage: 'storage-read-write'})
    );
    const unboundPositions = new GPUSplatVoxelMerge({
      ...props,
      output: {...props.output, positions: scales}
    });
    expect(() => unboundPositions.getCommandNodes(graph)).toThrow(
      'output.positions chunk 0 buffer usage must include Buffer.STORAGE'
    );
    const active = makeMergeProps(view);
    expect(() =>
      new GPUSplatVoxelMerge({
        ...active,
        output: {...active.output, scales}
      }).getCommandNodes(graph)
    ).toThrow('output.scales chunk 0 buffer usage must include Buffer.STORAGE');
    const foreign = createTransientView(
      new GPUCommandGraph(device),
      'foreign-output',
      'float32x3',
      2
    );
    expect(() =>
      new GPUSplatVoxelMerge({
        ...props,
        output: {...props.output, scales: foreign}
      }).getCommandNodes(graph)
    ).toThrow('views must belong to the target graph');
    expect(
      () =>
        new GPUSplatVoxelMerge({
          ...props,
          output: {...props.output, scales: view('float32', 2) as unknown as typeof scales}
        })
    ).toThrow('output.scales');
  } finally {
    device.destroy();
  }
});

it('snapshots port maps, grid shape and fallback values before building audited kernels', async () => {
  const {device, graph, props, view} = makeFixture();
  try {
    const dimensions: [number, number, number] = [2, 1, 1];
    const origin: [number, number, number] = [-1, -1, -1];
    props.grid = {dimensions, origin, cellSize: 2};
    props.maximumRowsPerVoxel = 3;
    props.minimumScale = 0.125;
    props.parameters = undefined;
    const positions = props.output.positions;
    const count = props.output.status.count;
    const contributor = new GPUSplatVoxelMerge(props);
    dimensions[0] = 0;
    origin[0] = 81;
    props.grid.cellSize = 9;
    props.maximumRowsPerVoxel = 0;
    props.minimumScale = 0;
    props.scene.positions = view('float32x3', 0);
    props.output.positions = view('float32x3', 20);
    props.output.status.count = view('uint32', 20);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.find(node => node.id.endsWith('-publish-scene'))?.resources).toContainEqual(
      expect.objectContaining({buffer: positions, usage: 'storage-read-write'})
    );
    expect(nodes.find(node => node.id.endsWith('-publish-cardinality'))?.resources).toContainEqual(
      expect.objectContaining({buffer: count, usage: 'storage-read-write'})
    );
    const parsed = getParsedKernelSources(nodes);
    expect(parsed.size).toBeGreaterThan(0);
    for (const {id, source, constants} of parsed.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    const keyConfiguration = parsed.configurations.find(({id}) => id.endsWith('-keys'));
    expect(keyConfiguration?.constants).toMatchObject({COLUMNS: 2, ROWS: 1, LAYERS: 1});
    expect(
      parsed.configurations.find(({id}) => id.endsWith('-fit-moments'))?.constants
    ).toMatchObject({MAXIMUM_ROWS_PER_VOXEL: 3});
    const sourceMap = parsed.configurations.find(({id}) => id.endsWith('-map-source-rows'));
    expect(sourceMap?.source).toContain('index >= first && index < end');
    expect(sourceMap?.source).not.toContain('lowerBoundSortedKeys');
    expect(await readParameterUpload(device, nodes)).toEqual([-1, -1, -1, 2, 0.125]);
  } finally {
    device.destroy();
  }
});

it('uploads different fallback frame data through identical shader sources', async () => {
  const {device, graph, props} = makeFixture();
  try {
    const first = new GPUSplatVoxelMerge({
      ...props,
      id: 'first-floor',
      parameters: undefined,
      minimumScale: 0.125
    });
    const second = new GPUSplatVoxelMerge({
      ...props,
      id: 'second-floor',
      parameters: undefined,
      minimumScale: 0.25
    });
    const firstNodes = first.getCommandNodes(graph);
    const secondNodes = second.getCommandNodes(graph);
    const getSources = (nodes: readonly GPUCommandNode<void>[]) =>
      getParsedKernelSources(nodes).configurations.map(({source, constants}) => ({
        source,
        constants
      }));
    expect(getSources(firstNodes)).toEqual(getSources(secondNodes));
    expect(await readParameterUpload(device, firstNodes)).toEqual([-1, -1, -1, 2, 0.125]);
    expect(await readParameterUpload(device, secondNodes)).toEqual([-1, -1, -1, 2, 0.25]);
  } finally {
    device.destroy();
  }
});

it('declares replay-safe empty and count-only routes within the node budget', () => {
  const {device, graph, view} = makeFixture();
  try {
    for (const rows of [0, 4]) {
      const contributor = new GPUSplatVoxelMerge({
        ...makeMergeProps(view, rows, 0),
        id: `merge-${rows}`
      });
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      expect(nodes.some(node => node.id.endsWith('fit-moments'))).toBe(false);
      expect(nodes.some(node => node.id.endsWith('map-source-rows'))).toBe(false);
      expect(nodes.some(node => node.id.endsWith('clear-source-map'))).toBe(rows > 0);
      expect(nodes.some(node => node.id.endsWith('publish-completeness'))).toBe(true);
    }
  } finally {
    device.destroy();
  }
});
