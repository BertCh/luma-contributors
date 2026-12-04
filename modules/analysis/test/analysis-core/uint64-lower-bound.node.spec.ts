// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {WGSLShaderAssembler} from '@luma.gl/shaders';
import {scanWGSLInterface} from '@luma.gl/shaders/wgsl';
import {expect, it, vi} from 'vitest';
import {getUint64LowerBoundShaderModule} from '../../src/analysis-core/kernels/binary-search-wgsl';
import {getTiledKeyUnionNodes} from '../../src/analysis-core/kernels/tiled-key-union';
import {createWGSLKernelNode} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUCellSetOutline} from '../../src/gpu-spatial-analysis/cell-set-outline/gpu-cell-set-outline';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../src/testing/gpu-contributor-test-utils';
import {auditWGSLModule} from './kernel-audit/kernel-audit-wgsl';
import {
  computeUint64LowerBoundOnCPU,
  SORTED_UINT64_KEYS,
  UINT64_LOWER_BOUND_CASES
} from './uint64-lower-bound-oracle';

it('finds the first equal uint64 key or its exact insertion point', () => {
  for (const {first, last, key, expected} of UINT64_LOWER_BOUND_CASES) {
    expect(computeUint64LowerBoundOnCPU(SORTED_UINT64_KEYS, first, last, key)).toBe(expected);
  }
  expect(computeUint64LowerBoundOnCPU([], 0, 0, 0xffffffffffffffffn)).toBe(0);
});

it('refuses invalid binding names and function suffixes at module construction', () => {
  expect(() => getUint64LowerBoundShaderModule('target', 'Keys')).toThrow(
    /^getUint64LowerBoundShaderModule bindingName must be a nonreserved WGSL identifier, received target$/
  );
  for (const suffix of ['', 'bad-name']) {
    expect(() => getUint64LowerBoundShaderModule('keys', suffix)).toThrow(
      /^getUint64LowerBoundShaderModule functionSuffix must be a nonempty WGSL identifier suffix/
    );
  }
  for (const [bindingName, suffix] of [
    ['max', 'Keys'],
    ['bool', 'Keys'],
    ['u32', 'Keys'],
    ['vec2', 'Keys'],
    ['isLessUint64', 'Keys'],
    ['lowerBoundKeys', 'Keys'],
    ['lowerBoundKeys', 'KeysOffset']
  ]) {
    expect(() => getUint64LowerBoundShaderModule(bindingName, suffix)).toThrow(
      `getUint64LowerBoundShaderModule bindingName and its generated offset must be distinct from the search function, comparison helper and WGSL built-ins, received ${bindingName}`
    );
  }
});

it('assembles one comparison dependency for two search specializations without new bindings', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const backing = createTransientView(graph, 'keys', 'uint32', 17);
    const keys = graph.createDataView(backing.buffer, {
      format: 'uint32x2',
      length: 8,
      byteOffset: 4
    });
    const result = createTransientView(graph, 'result', 'uint32', 1);
    const node = createWGSLKernelNode(graph, {
      id: 'two-uint64-searches',
      operation: 'WGSLKernelTest',
      bindings: [
        {name: 'keys', view: keys, type: 'u32', access: 'read'},
        {name: 'result', view: result, type: 'u32', access: 'read_write'}
      ],
      invocationCount: 1,
      modules: [
        getUint64LowerBoundShaderModule('keys', 'First'),
        getUint64LowerBoundShaderModule('keys', 'Second')
      ],
      body: `result[resultOffset] = lowerBoundFirst(0u, 8u, vec2u(1u, 0u)) +
    lowerBoundSecond(3u, 7u, vec2u(1u, 0u));`
    });
    const [kernel] = getGPUCommandNodeKernelSources([node]);
    expect(kernel.source.match(/fn isLessUint64\(/g)).toHaveLength(1);
    expect(kernel.source.match(/if \(isLessUint64\(value, key\)\)/g)).toHaveLength(2);
    expect(kernel.source).toContain('const keysOffset: u32 = 1u;');
    expect(kernel.source).toContain(
      'vec2<u32>(keys[keysOffset + 2u * middle + 1u], keys[keysOffset + 2u * middle])'
    );
    const bindings = [
      {name: 'keys', type: 'read-only-storage', group: 0, location: 0},
      {name: 'result', type: 'storage', group: 0, location: 1}
    ];
    expect(kernel.shaderLayout).toEqual({bindings});
    expect(scanWGSLInterface(kernel.source, {scanVertexAttributes: false})?.bindings).toEqual(
      bindings
    );
    expect(auditWGSLModule(kernel.source, kernel.constants)).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('shares one assembly across tiled deduplication and ranking while retaining their layouts', () => {
  const device = createNullWebGPUDevice();
  const assemble = vi.spyOn(WGSLShaderAssembler.prototype, 'assembleWGSLShader');
  try {
    const graph = new GPUCommandGraph(device);
    const tiles = Array.from({length: 3}, (_, index) => ({
      keys: createTransientView(graph, `tile-keys-${index}`, 'uint32x2', 4),
      counts: createTransientView(graph, `tile-counts-${index}`, 'uint32', 4),
      count: createTransientView(graph, `tile-count-${index}`, 'uint32', 1)
    }));
    const output = {
      keys: createTransientView(graph, 'keys', 'uint32x2', 4),
      counts: createTransientView(graph, 'counts', 'uint32', 4)
    };
    const status = {
      count: createTransientView(graph, 'count', 'uint32', 1),
      overflow: createTransientView(graph, 'overflow', 'uint32', 1)
    };
    const {nodes} = getTiledKeyUnionNodes(graph, 'search-union', tiles, output, status);
    expect(assemble).toHaveBeenCalledTimes(1);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const deduplications = kernels.filter(({id}) => id.includes('search-union-deduplicate-'));
    const ranks = kernels.filter(({id}) => /search-union-rank-\d+-\d+/.test(id));
    expect(deduplications).toHaveLength(3);
    expect(ranks).toHaveLength(6);
    for (const [group, inputs, outputName] of [
      [deduplications, ['keys', 'otherKeys', 'otherCount'], 'owned'],
      [
        ranks,
        ['keys', 'otherKeys', 'otherCount', 'tileCounts', 'otherPrefix', 'otherOwned'],
        'rank'
      ]
    ] as const) {
      const bindings = [
        ...inputs.map((name, location) => ({
          name,
          type: 'read-only-storage',
          group: 0,
          location
        })),
        {name: outputName, type: 'storage', group: 0, location: inputs.length},
        {
          name: 'graphChunkGroupParameters',
          type: 'uniform',
          group: 0,
          location: inputs.length + 1
        }
      ];
      for (const kernel of group) {
        expect(kernel.source.match(/fn isLessUint64\(/g)).toHaveLength(1);
        expect(kernel.source.match(/fn lowerBoundUnionKeys\(/g)).toHaveLength(1);
        expect(kernel.source).toContain('otherCount[otherCountOffset]), key.yx);');
        expect(kernel.shaderLayout).toEqual({bindings});
        expect(scanWGSLInterface(kernel.source, {scanVertexAttributes: false})?.bindings).toEqual(
          bindings
        );
        expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
      }
    }
  } finally {
    assemble.mockRestore();
    device.destroy();
  }
});

it('routes outline membership through the shared search over the counted cell prefix', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const backing = createTransientView(graph, 'cell-backing', 'uint32x2', 4);
    const cells = graph.createDataView(backing.buffer, {
      format: 'uint32x2',
      length: 3,
      byteOffset: 8
    });
    const nodes = new GPUCellSetOutline({
      id: 'search-outline',
      family: 'quadbin',
      cells,
      count: createTransientView(graph, 'input-count', 'uint32', 1),
      groups: createTransientView(graph, 'input-groups', 'uint32', 3),
      output: {
        rows: createTransientView(graph, 'output-rows', 'uint32', 12),
        cells: createTransientView(graph, 'output-cells', 'uint32x2', 12),
        edgeIndices: createTransientView(graph, 'output-edges', 'uint32', 12),
        endpoints: createTransientView(graph, 'output-endpoints', 'float32x4', 12),
        status: {
          count: createTransientView(graph, 'output-count', 'uint32', 1),
          overflow: createTransientView(graph, 'output-overflow', 'uint32', 1)
        }
      }
    }).getCommandNodes(graph);
    const classifyNodes = nodes.filter(({id}) => id === 'search-outline-classify');
    expect(classifyNodes).toHaveLength(1);
    const [kernel] = getGPUCommandNodeKernelSources(classifyNodes);
    expect(kernel.source.match(/fn isLessUint64\(/g)).toHaveLength(1);
    expect(kernel.source.match(/fn lowerBoundOutlineCells\(/g)).toHaveLength(1);
    expect(kernel.source).not.toContain('outlineIsKeyLess');
    expect(kernel.source).toContain('const cellsOffset: u32 = 2u;');
    expect(kernel.source).toContain('let validRows = min(rowCount[rowCountOffset], ROWS);');
    expect(kernel.source).toContain(`fn outlineFindRow(key: vec2u, validRows: u32) -> u32 {
  if (key.x == 0u && key.y == 0u) {
    return OUTLINE_NO_ROW;
  }
  let low = lowerBoundOutlineCells(0u, validRows, key);
  if (low < validRows && all(outlineGetKey(low) == key)) {
    return low;
  }
  return OUTLINE_NO_ROW;
}`);
    const bindings = [
      ['cells', 'read-only-storage'],
      ['rowCount', 'read-only-storage'],
      ['groups', 'read-only-storage'],
      ['masks', 'storage'],
      ['flags', 'storage'],
      ['candidateEndpoints', 'storage']
    ].map(([name, type], location) => ({name, type, group: 0, location}));
    expect(kernel.shaderLayout).toEqual({bindings});
    expect(scanWGSLInterface(kernel.source, {scanVertexAttributes: false})?.bindings).toEqual(
      bindings
    );
  } finally {
    device.destroy();
  }
});
