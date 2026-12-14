// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatSimplify,
  GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS,
  GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS,
  GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY,
  GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP,
  GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS,
  getGPUSplatSimplifyParameterValues,
  type GPUSplatSimplifyProps
} from '@luma-contributors/analysis/splat-analysis';
import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {SPLAT_MERGE_MASS_WGSL} from '../../src/splat-analysis/operations/splat-voxel-merge-wgsl';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';
import {makeSimplifyProps} from './gpu-splat-simplify-test-utils';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextId = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32' | 'unorm8x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `simplify-test-${nextId++}`, format, length);
  return {device, graph, view, props: makeSimplifyProps(view)};
}

it('refuses every named static cap and an empty or conflicting key selection', () => {
  const {device, view, props} = makeFixture();
  try {
    const voxel = props.key.voxel!;
    expect(
      () => new GPUSplatSimplify({...props, key: {colorLevels: 1, normalLevels: 1}})
    ).not.toThrow();
    const cases: [GPUSplatSimplifyProps, RegExp][] = [
      [
        makeSimplifyProps(view, GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS + 1),
        /scene row count.*1048576/
      ],
      [
        {...props, outputCapacity: GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY + 1},
        /outputCapacity.*1048576/
      ],
      [
        {...props, maximumRowsPerGroup: GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP + 1},
        /maximumRowsPerGroup.*4096/
      ],
      [
        {...props, key: {colorLevels: GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS + 1}},
        /key.colorLevels.*256/
      ],
      [
        {...props, key: {normalLevels: GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS + 1}},
        /key.normalLevels.*256/
      ],
      [
        {...props, key: {...props.key, voxel: {...voxel, dimensions: [65, 1, 1]}}},
        /key combined bit count.*62/
      ],
      [
        {...props, key: {voxel: {...voxel, dimensions: [8193, 1, 1]}}},
        /grid.dimensions\[0\].*8192/
      ],
      [
        {...props, key: {voxel: {...voxel, dimensions: [4051, 2761, 3]}}},
        /grid cell count.*33554432/
      ],
      [{...props, key: {}}, /key must select/],
      [
        {...props, groupIds: view('uint32', 4)} as unknown as GPUSplatSimplifyProps,
        /supply exactly one of groupIds and key/
      ]
    ];
    for (const [input, reason] of cases) {
      expect(() => new GPUSplatSimplify(input)).toThrow(
        new RegExp(`^gpu-splat-simplify ${reason.source}`)
      );
    }
  } finally {
    device.destroy();
  }
});

it('checks view formats and lengths, status names, attributes, parameters and aliasing', () => {
  const {device, graph, view, props} = makeFixture();
  try {
    const shared = view('uint32', 4);
    const rowStatus = graph.createDataView(shared.buffer, {
      format: 'uint32',
      length: 2,
      byteOffset: 8
    });
    const sourceCounts = graph.createDataView(shared.buffer, {format: 'uint32', length: 2});
    const cases: [GPUSplatSimplifyProps, RegExp][] = [
      [
        {
          ...props,
          key: undefined,
          groupIds: view('float32', 4) as unknown as GraphDataView<'uint32'>
        },
        /groupIds.*uint32/
      ],
      [{...props, key: undefined, groupIds: view('uint32', 3)}, /groupIds must have 4 rows/],
      [{...props, parameters: view('float32', 5)}, /parameters must have 6 rows/],
      [
        {...props, scene: {...props.scene, rotations: view('float32x4', 3)}},
        /scene.rotations must have 4 rows/
      ],
      [{...props, scene: {...props.scene, colors: undefined}}, /scene.colors must be given/],
      [
        {...props, scene: {...props.scene, semanticIds: undefined}},
        /scene.semanticIds must be given/
      ],
      [
        {...props, output: {...props.output, colors: view('unorm8x4', 2)}},
        /output.colors must match/
      ],
      [
        {...props, output: {...props.output, outputRows: view('uint32', 3)}},
        /output.outputRows must have 4 rows/
      ],
      [
        {
          ...props,
          output: {...props.output, status: {...props.output.status, count: view('uint32', 2)}}
        },
        /output.status.count must have 1 rows/
      ],
      [
        {
          ...props,
          output: {
            ...props.output,
            status: {
              ...props.output.status,
              uncertainCount: view('uint32', 1)
            } as typeof props.output.status
          }
        },
        /output.status.uncertainCount is unsupported/
      ],
      [
        {...props, output: {...props.output, outputRows: props.scene.mask}},
        /outputs must not share buffers with inputs: output.outputRows conflicts with scene.mask/
      ],
      [
        {...props, key: undefined, groupIds: props.output.outputRows!},
        /outputs must not share buffers with inputs: output.outputRows conflicts with groupIds/
      ],
      [
        {...props, output: {...props.output, sourceCounts, rowStatus}},
        /outputs must not share buffers with inputs: output.rowStatus conflicts with output.sourceCounts/
      ],
      [{...props, maximumMergedScale: 0}, /maximumMergedScale must be a finite number/],
      [
        {...props, minimumScale: 2, maximumMergedScale: 1},
        /maximumMergedScale must be at least minimumScale/
      ]
    ];
    for (const [input, reason] of cases) {
      expect(() => new GPUSplatSimplify(input)).toThrow(
        new RegExp(`^gpu-splat-simplify ${reason.source}`)
      );
    }
    expect(
      Array.from(
        getGPUSplatSimplifyParameterValues(
          {minimumScale: 0.125, maximumMergedScale: 5},
          props.key.voxel
        )
      )
    ).toEqual([-1, -1, -1, 2, 0.125, 5]);
  } finally {
    device.destroy();
  }
});

it('snapshots validated views, grouping and fallbacks and emits auditable kernels within its node estimate', () => {
  const {device, graph, view, props} = makeFixture();
  try {
    const dimensions: [number, number, number] = [4, 4, 4];
    const origin: [number, number, number] = [-1, -1, -1];
    props.key.voxel = {dimensions, origin, cellSize: 2};
    props.parameters = undefined;
    props.maximumRowsPerGroup = 3;
    props.maximumMergedScale = 7;
    const positions = props.output.positions;
    const count = props.output.status.count;
    const contributor = new GPUSplatSimplify(props);
    dimensions[0] = 0;
    origin[0] = 81;
    props.key.voxel.cellSize = 9;
    props.key.colorLevels = 100;
    props.maximumRowsPerGroup = 0;
    props.maximumMergedScale = 0;
    props.scene.positions = view('float32x3', 0);
    props.output.positions = view('float32x3', 20);
    props.output.status.count = view('uint32', 20);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(
      nodes.find(node => node.id.endsWith('-publish-position-scale'))?.resources
    ).toContainEqual(expect.objectContaining({buffer: positions, usage: 'storage-read-write'}));
    expect(nodes.find(node => node.id.endsWith('-publish-cardinality'))?.resources).toContainEqual(
      expect.objectContaining({buffer: count, usage: 'storage-read-write'})
    );
    const parsed = getParsedKernelSources(nodes);
    expect(parsed.size).toBeGreaterThan(0);
    for (const {id, source, constants} of parsed.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    expect(
      parsed.configurations.find(({id}) => id.endsWith('-geometry-keys'))?.constants
    ).toMatchObject({COLUMNS: 4, ROWS: 4, LAYERS: 4});
    expect(parsed.configurations.find(({id}) => id.endsWith('-fit'))?.constants).toMatchObject({
      MAXIMUM_ROWS_PER_GROUP: 3
    });
    expect(nodes.find(({id}) => id.endsWith('-frame-parameters-upload'))?.resources).toContainEqual(
      expect.objectContaining({usage: 'copy-destination'})
    );
    expect(parsed.configurations.find(({id}) => id.endsWith('-combine-keys'))?.source).toContain(
      'const COLOR_LEVELS: u32 = 16u;'
    );
  } finally {
    device.destroy();
  }
});

it('rejects inherited and nonenumerable unwritten status words before reading them', () => {
  const {device, props} = makeFixture();
  try {
    const hiddenView = () => {
      throw new Error('unsupported accessor was evaluated');
    };
    const inherited = Object.assign(
      Object.create(Object.defineProperty({}, 'converged', {get: hiddenView})),
      props.output.status
    );
    const nonenumerable = Object.defineProperty({...props.output.status}, 'unresolvedCount', {
      get: hiddenView
    });
    expect(
      () => new GPUSplatSimplify({...props, output: {...props.output, status: inherited}})
    ).toThrow(/^gpu-splat-simplify output.status.converged is unsupported/);
    expect(
      () => new GPUSplatSimplify({...props, output: {...props.output, status: nonenumerable}})
    ).toThrow(/^gpu-splat-simplify output.status.unresolvedCount is unsupported/);
  } finally {
    device.destroy();
  }
});

it('validates supplied group status as packed, disjoint scalar input', () => {
  const {device, view, props} = makeFixture();
  try {
    const labelled = {...props, key: undefined, groupIds: view('uint32', 4)};
    const groupStatus = {
      candidateOverflow: view('uint32', 1),
      converged: view('uint32', 1),
      iterationLimitReached: view('uint32', 1)
    };
    expect(() => new GPUSplatSimplify({...labelled, groupStatus})).not.toThrow();
    expect(
      () =>
        new GPUSplatSimplify({
          ...labelled,
          groupStatus: {...groupStatus, converged: view('uint32', 2)}
        })
    ).toThrow(/groupStatus.converged must have 1 rows/);
    expect(
      () =>
        new GPUSplatSimplify({
          ...labelled,
          groupStatus: {...groupStatus, candidateOverflow: props.output.status.count}
        })
    ).toThrow(/output.status.count conflicts with groupStatus.candidateOverflow/);

    const statusWithUnsupportedLoss = Object.defineProperty({...groupStatus}, 'approximation', {
      value: undefined
    });
    expect(
      () => new GPUSplatSimplify({...labelled, groupStatus: statusWithUnsupportedLoss})
    ).toThrow(/groupStatus.approximation is unsupported/);
    const aliasedStatus = {...groupStatus, invalidCount: props.output.status.count};
    expect(() => new GPUSplatSimplify({...labelled, groupStatus: aliasedStatus})).toThrow(
      /output.status.count conflicts with groupStatus.invalidCount/
    );
    const aliasedClusterCount = {...groupStatus, clusterCount: props.output.status.count};
    expect(() => new GPUSplatSimplify({...labelled, groupStatus: aliasedClusterCount})).toThrow(
      /output.status.count conflicts with groupStatus.clusterCount/
    );
    const aliasedMaskedCount = {...groupStatus, maskedCount: props.output.status.maskedCount};
    expect(() => new GPUSplatSimplify({...labelled, groupStatus: aliasedMaskedCount})).toThrow(
      /output.status.maskedCount conflicts with groupStatus.maskedCount/
    );
  } finally {
    device.destroy();
  }
});

it('captures an inherited group certificate once and binds that view on declaration', () => {
  const {device, graph, view, props} = makeFixture();
  try {
    const certificate = view('uint32', 1);
    let reads = 0;
    const groupStatus = {
      candidateOverflow: view('uint32', 1),
      converged: view('uint32', 1),
      iterationLimitReached: view('uint32', 1),
      get complete() {
        reads++;
        return certificate;
      }
    };
    const status = Object.create(groupStatus) as typeof groupStatus;
    const nodes = new GPUSplatSimplify({
      ...props,
      key: undefined,
      groupIds: view('uint32', 4),
      groupStatus: status
    }).getCommandNodes(graph);
    expect(reads).toBe(1);
    expect(nodes.find(({id}) => id.endsWith('-initialize'))?.resources).toContainEqual(
      expect.objectContaining({buffer: certificate, usage: 'storage-read'})
    );
  } finally {
    device.destroy();
  }
});

it('uploading different literal floors leaves every emitted kernel unchanged', () => {
  const {device, graph, props} = makeFixture();
  try {
    const declare = (id: string, minimumScale: number, parameters?: GraphDataView<'float32'>) =>
      new GPUSplatSimplify({...props, id, minimumScale, parameters}).getCommandNodes(graph);
    const first = declare('first-floor', 0.125);
    const second = declare('second-floor', 0.25);
    const borrowed = declare('borrowed-floor', 0.25, props.parameters);
    const kernels = (nodes: typeof first) =>
      getParsedKernelSources(nodes).configurations.map(({source, constants}) => ({
        source,
        constants
      }));
    expect(kernels(first)).toEqual(kernels(second));
    expect(kernels(first)).toEqual(kernels(borrowed));
    expect(first.some(({id}) => id === 'first-floor-frame-parameters-upload')).toBe(true);
    expect(second.some(({id}) => id === 'second-floor-frame-parameters-upload')).toBe(true);
    expect(borrowed.some(({id}) => id.endsWith('-frame-parameters-upload'))).toBe(false);
  } finally {
    device.destroy();
  }
});

it('rejects a subnormal voxel cell size and admits the first normal value', () => {
  const {device, props} = makeFixture();
  try {
    const grid = {origin: [0, 0, 0], dimensions: [1, 1, 1], cellSize: 2 ** -127} as const;
    expect(() => getGPUSplatSimplifyParameterValues({}, grid)).toThrow(/grid.cellSize/);
    expect(() => new GPUSplatSimplify({...props, key: {voxel: grid}})).toThrow(/grid.cellSize/);
    const normal = {...grid, cellSize: 2 ** -126};
    expect(getGPUSplatSimplifyParameterValues({}, normal)[3]).toBe(normal.cellSize);
    expect(() => new GPUSplatSimplify({...props, key: {voxel: normal}})).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('checks inactive view ownership but only checks storage binding ranges for active views', () => {
  const {device, graph, view} = makeFixture();
  try {
    const copyOnly = <Format extends 'float32x3' | 'uint32'>(
      id: string,
      format: Format,
      length: number
    ) =>
      graph.createDataView(
        graph.createTransientBuffer({
          id,
          byteLength: Math.max(1, length) * (format === 'float32x3' ? 12 : 4),
          usage: Buffer.COPY_DST
        }),
        {format, length}
      );
    const empty = makeSimplifyProps(view, 0, 2);
    empty.scene.positions = copyOnly('empty-position-copy', 'float32x3', 0);
    empty.output.scales = copyOnly('unused-scale-copy', 'float32x3', 2);
    const nodes = new GPUSplatSimplify(empty).getCommandNodes(graph);
    expect(nodes.some(({id}) => id.endsWith('-publish-mask'))).toBe(true);
    expect(() =>
      new GPUSplatSimplify({
        ...empty,
        output: {...empty.output, positions: copyOnly('tail-position-copy', 'float32x3', 2)}
      }).getCommandNodes(graph)
    ).toThrow(/output.positions chunk 0 buffer usage must include Buffer.STORAGE/);

    const countsOnly = makeSimplifyProps(view, 4, 0);
    countsOnly.id = 'simplify-counts-only';
    countsOnly.key = {normalLevels: 1};
    countsOnly.scene.semanticIds = copyOnly('unused-semantic-input', 'uint32', 4);
    countsOnly.output.mask = copyOnly('unused-mask', 'uint32', 0);
    countsOnly.output.positions = copyOnly('unused-positions', 'float32x3', 0);
    expect(
      new GPUSplatSimplify(countsOnly)
        .getCommandNodes(graph)
        .some(({id}) => id.endsWith('-publish-mask'))
    ).toBe(false);

    const foreign = new GPUCommandGraph(device);
    empty.output.positions = createTransientView(foreign, 'foreign-position', 'float32x3', 2);
    expect(() => new GPUSplatSimplify(empty).getCommandNodes(graph)).toThrow(
      /belong to the target graph/
    );
  } finally {
    device.destroy();
  }
});

it('emits the shared mass WGSL with parenthesized shifts and matching vector widths', () => {
  const {device, graph, props} = makeFixture();
  try {
    const {configurations} = getParsedKernelSources(
      new GPUSplatSimplify(props).getCommandNodes(graph)
    );
    for (const pass of ['mass', 'fit', 'fit-colors']) {
      const source = configurations.find(({id}) => id === `gpu-splat-simplify-${pass}`)?.source;
      expect(source, pass).toContain(SPLAT_MERGE_MASS_WGSL);
      const normalized = source!.replace(/\s+/g, ' ');
      // Chromium rejects unparenthesized shifts in OR expressions and scalar vector shift counts.
      expect(normalized, pass).toContain(
        'vec3u(high << shift, middle.y << shift, low.y << shift) | (vec3u(middle.y >> 1u, low.y >> 1u, 0u) >> vec3u(31u - shift));'
      );
      expect(normalized, pass).toContain('let carry = vec4u(words, 0u) >> vec4u(32u - bits);');
      expect(normalized, pass).toContain(
        'MergeAlignedMass((vec4u(0u, words) << vec4u(bits)) | carry, false)'
      );
      expect(normalized, pass).toContain(
        'retained = (retained >> vec3u(bits)) | (vec3u(0u, retained.xy) << vec3u(32u - bits));'
      );
    }
  } finally {
    device.destroy();
  }
});
