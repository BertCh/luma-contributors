// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/api';
import {
  describeGPUCommandGraph,
  GPUComputationRecorder,
  GPUTransferMask
} from '@luma-contributors/analysis/computation-record';
import {describe, expect, test, vi} from 'vitest';
import type {GPUCrossfilter} from '@luma.gl/graph/gpu-crossfilter';
import {GPUCrossfilterSelectionBackend} from '../../../src/computation-views/coordinator/gpu-crossfilter-selection-backend';
import {createNullWebGPUDevice} from '../../../../analysis/src/testing/index';

function makeFixture(keyCount = 8) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device, {id: 'backend-test'});
  const buffers: Buffer[] = [];
  function importValues(id: string, values: Uint32Array) {
    const buffer = device.createBuffer({
      id,
      data: values,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format: 'uint32', length: values.length})};
  }
  const input = importValues('input', new Uint32Array(keyCount));
  const output = importValues('output', new Uint32Array(keyCount));
  const compiled = {encode: vi.fn(), destroy: vi.fn()} as unknown as CompiledGPUCommandGraph;
  const compile = vi.spyOn(graph, 'compile').mockReturnValue(compiled);
  const submit = vi.spyOn(device, 'submit').mockImplementation(() => {});
  const crossfilter = {
    id: 'fake-filter',
    graph,
    mask: output.view,
    dimensions: [
      {id: 'brush', kind: 'range', input: input.view},
      {id: 'range', kind: 'range', input: input.view}
    ],
    views: [
      {id: 'include-map', kind: 'mask', dimension: 'brush', output: output.view},
      {id: 'exclude-map', kind: 'mask', dimension: 'brush', includeOwnSelection: false}
    ],
    getDimensionMask: vi.fn(() => input.view),
    getViewMask: vi.fn(() => undefined),
    setRange: vi.fn(),
    clear: vi.fn()
  } as unknown as GPUCrossfilter;
  const keySpaces = {row: {keyCount, dimensions: {map: 'brush', chart: 'range'}}};
  const backend = new GPUCrossfilterSelectionBackend({crossfilter, keySpaces, minimumKeyCount: 0});
  return {
    device,
    graph,
    crossfilter,
    backend,
    input,
    output,
    compile,
    submit,
    compiled,
    importValues,
    cleanup: () => {
      backend.destroy();
      buffers.forEach(buffer => buffer.destroy());
      device.destroy();
    }
  };
}

function useRealCompilation(fixture: ReturnType<typeof makeFixture>): void {
  Object.defineProperty(fixture.device, 'props', {
    value: {...fixture.device.props, _cacheShaders: false, _cachePipelines: false}
  });
  vi.spyOn(fixture.device, 'createComputePipeline').mockReturnValue({
    hash: '',
    destroy: vi.fn()
  } as unknown as ReturnType<typeof fixture.device.createComputePipeline>);
  fixture.compile.mockImplementation(() => {
    const compiled = GPUCommandGraph.prototype.compile.call(fixture.graph);
    vi.spyOn(compiled, 'encode').mockImplementation(fixture.compiled.encode);
    return compiled;
  });
}

describe('GPUCrossfilterSelectionBackend', () => {
  test('maps source clauses to range dimensions, excludes own dimension, and advances generations', () => {
    const fixture = makeFixture();
    const {backend, crossfilter} = fixture;
    try {
      backend.setClause({
        source: 'map',
        keySpace: 'row',
        label: 'range',
        predicate: {kind: 'range', field: 'value', range: [1, 4]}
      });
      expect(crossfilter.setRange).toHaveBeenCalledWith('brush', [1, 4]);
      const mask = backend.getMask('row');
      expect(mask.buffer).toBe(fixture.output.view);
      expect(mask.generation).toBe(1);
      expect(backend.getMask('row').generation).toBe(1);
      expect(fixture.submit).toHaveBeenCalledTimes(1);
      expect(backend.getMask('row', {excludeSource: 'map'}).keyCount).toBe(8);
      expect(crossfilter.getViewMask).toHaveBeenCalledWith('exclude-map');
      expect(crossfilter.getViewMask).not.toHaveBeenCalledWith('include-map');
      backend.setClause({
        source: 'chart',
        keySpace: 'row',
        label: 'range',
        predicate: {kind: 'range', field: 'value', range: [2, 6]}
      });
      expect(crossfilter.setRange).toHaveBeenCalledWith('range', [2, 6]);
      expect(backend.getMask('row').generation).toBe(2);
      backend.clearSource('map');
      expect(crossfilter.clear).toHaveBeenCalledWith('brush');
      backend.clearSource('chart');
      expect(crossfilter.clear).toHaveBeenCalledWith('range');
      expect(backend.getMask('row').generation).toBe(4);
      expect(fixture.compile).toHaveBeenCalledTimes(1);
    } finally {
      fixture.cleanup();
    }
  });

  test('an abandoned encoder is released and a failed selection generation can retry', () => {
    const fixture = makeFixture();
    const {backend, compiled, device, submit} = fixture;
    const encoder = device.createCommandEncoder();
    const destroy = vi.spyOn(encoder, 'destroy');
    vi.spyOn(device, 'createCommandEncoder').mockReturnValueOnce(encoder);
    vi.mocked(compiled.encode).mockImplementationOnce(() => {
      throw new Error('failed selection encoding');
    });
    try {
      expect(() => backend.getMask('row')).toThrow(/failed selection encoding/);
      expect(destroy).toHaveBeenCalledOnce();
      expect(submit).not.toHaveBeenCalled();
      expect(backend.getMask('row').generation).toBe(0);
      expect(submit).toHaveBeenCalledOnce();
      expect(fixture.compile).toHaveBeenCalledOnce();
    } finally {
      fixture.cleanup();
    }
  });

  test('enforces the default budget and reports unsupported requests', () => {
    const fixture = makeFixture(8);
    const {backend, crossfilter} = fixture;
    try {
      const defaultBackend = new GPUCrossfilterSelectionBackend({
        crossfilter,
        keySpaces: {
          large: {keyCount: 65537, dimensions: {}},
          small: {keyCount: 65536, dimensions: {}}
        }
      });
      expect(defaultBackend.accepts('large', 65537)).toBe(true);
      expect(defaultBackend.accepts('large', 65538)).toBe(false);
      expect(defaultBackend.accepts('small', 65536)).toBe(false);
      expect(defaultBackend.accepts('missing', 65537)).toBe(false);
      expect(defaultBackend.accepts('large', Infinity)).toBe(false);
      expect(() =>
        backend.setClause({source: 'map', keySpace: 'row', label: 'all', predicate: {kind: 'all'}})
      ).toThrow(/Unsupported all/);
      expect(() =>
        backend.setClause({
          source: 'chart',
          keySpace: 'row',
          label: 'keys',
          predicate: {kind: 'keys', keys: [2]}
        })
      ).toThrow(/Unsupported keys/);
      expect(() =>
        backend.setClause({
          source: 'missing',
          keySpace: 'row',
          label: 'keys',
          predicate: {kind: 'keys', keys: [2]}
        })
      ).toThrow(/No crossfilter dimension/);
      expect(() => backend.getMask('missing')).toThrow(/Unknown selection key space/);
      expect(() => backend.getMask('row', {excludeSource: 'missing'})).toThrow(/No self-excluding/);
      backend.destroy();
      expect(() => backend.getMask('row')).toThrow(/destroyed/);
      expect(fixture.input.buffer.destroyed).toBe(false);
    } finally {
      fixture.cleanup();
    }
  });

  test('submits a fixed CSR transfer, returns its output and performs one packed counts readback', async () => {
    const fixture = makeFixture(3);
    const target = fixture.importValues('target', new Uint32Array(2));
    const offsets = fixture.importValues('offsets', new Uint32Array([0, 1, 2, 3]));
    const neighbors = fixture.importValues('neighbors', new Uint32Array([0, 1, 0]));
    const transfer = new GPUTransferMask({
      id: 'transfer',
      source: fixture.output.view,
      target: target.view,
      relation: {layout: 'csr', offsets: offsets.view, neighbors: neighbors.view},
      mode: 'count'
    });
    const backend = new GPUCrossfilterSelectionBackend({
      crossfilter: fixture.crossfilter,
      minimumKeyCount: 0,
      keySpaces: {
        row: {keyCount: 3, dimensions: {map: 'brush'}},
        group: {keyCount: 2, dimensions: {}}
      },
      relations: {groups: {from: 'row', to: 'group', transfer, output: target.view}}
    });
    const createBuffer = vi.spyOn(fixture.device, 'createBuffer');
    try {
      const mask = backend.getMask('row');
      expect(backend.getMask('group')).toMatchObject({
        buffer: target.view,
        generation: mask.generation,
        keySpace: 'group',
        keyCount: 2
      });
      expect(fixture.compiled.encode).toHaveBeenCalledTimes(1);
      expect(fixture.submit).toHaveBeenCalledTimes(1);
      const transferred = backend.transferMask(mask, 'groups');
      expect(transferred.buffer).toBe(target.view);
      expect(transferred.generation).toBe(mask.generation + 1);
      expect(fixture.compiled.encode).toHaveBeenCalledTimes(2);
      expect(fixture.submit).toHaveBeenCalledTimes(2);
      expect(() => backend.transferMask(mask, 'missing')).toThrow(/Unknown or incompatible/);
      expect(() => backend.transferMask({...mask, buffer: target.view}, 'groups')).toThrow(
        /declared source mask/
      );
      const countBuffer = createBuffer.mock.results
        .map(result => result.value as Buffer)
        .find(buffer => buffer.id.endsWith('-counts'))!;
      const read = vi
        .spyOn(countBuffer, 'readAsync')
        .mockResolvedValue(new Uint8Array(new Uint32Array([2, 1]).buffer));
      expect(await backend.readCounts()).toEqual({row: 2, group: 1});
      expect(read).toHaveBeenCalledTimes(1);
    } finally {
      backend.destroy();
      fixture.cleanup();
    }
  });
});

test.each([
  'clear',
  'scatter'
])('a transfer %s node collision leaves the graph usable by a corrected backend', phase => {
  const fixture = makeFixture(3);
  const target = fixture.importValues('target', new Uint32Array(2));
  const indices = fixture.importValues('indices', Uint32Array.of(0, 1, 0));
  const recorder = new GPUComputationRecorder();
  const readRecorder = vi.fn(() => recorder);
  const createBackend = (id: string) =>
    new GPUCrossfilterSelectionBackend({
      crossfilter: fixture.crossfilter,
      minimumKeyCount: 0,
      keySpaces: {
        row: {keyCount: 3, dimensions: {map: 'brush'}},
        group: {keyCount: 2, dimensions: {}}
      },
      relations: {
        groups: {
          from: 'row',
          to: 'group',
          transfer: new GPUTransferMask(
            Object.defineProperty(
              {
                id,
                source: fixture.output.view,
                target: target.view,
                relation: {layout: 'index' as const, targets: indices.view}
              },
              'recorder',
              {get: readRecorder}
            )
          ),
          output: target.view
        }
      }
    });
  const rejected = createBackend('t');
  try {
    const nodeId = `t-${phase}`;
    recorder.addNode(
      fixture.graph,
      {id: nodeId, type: 'compute', compile: () => ({encode() {}})},
      {op: 'caller-original'}
    );
    const collision = `GPUCommandGraph node id "${nodeId}" is already in use`;
    expect(() => rejected.getMask('row')).toThrow(collision);
    expect(() => rejected.getMask('row')).toThrow(collision);
    expect(() => rejected.getMask('row', {excludeSource: 'map'})).toThrow(collision);
    expect(recorder.getNodeRecord(nodeId)?.op).toBe('caller-original');
    expect(recorder.getNodeRecord(phase === 'clear' ? 't-scatter' : 't-clear')).toBeUndefined();
    expect(readRecorder).toHaveBeenCalledTimes(1);
    rejected.destroy();
    expect(fixture.compile).not.toHaveBeenCalled();
    useRealCompilation(fixture);
    const corrected = createBackend('s');
    try {
      expect(corrected.getMask('group').buffer).toBe(target.view);
      expect(fixture.compile).toHaveBeenCalledTimes(1);
      const compiled: CompiledGPUCommandGraph = fixture.compile.mock.results[0].value;
      const {nodeOrder} = compiled.stats;
      expect(nodeOrder.filter(id => id.startsWith('t-') || id.startsWith('s-'))).toEqual([
        nodeId,
        's-clear',
        's-scatter'
      ]);
      const {graph: description} = describeGPUCommandGraph(compiled, {recorder});
      expect(description.nodes.find(node => node.id === nodeId)?.op).toBe('caller-original');
      expect(recorder.getNodeRecord('s-clear')).toMatchObject({
        op: 'GPUTransferMask',
        source: {moduleId: 'GPUTransferMask/clear'}
      });
      expect(recorder.getNodeRecord('s-scatter')).toMatchObject({
        op: 'GPUTransferMask',
        source: {moduleId: 'GPUTransferMask/scatter'},
        dependsOn: ['s-clear']
      });
      expect(readRecorder).toHaveBeenCalledTimes(2);
    } finally {
      corrected.destroy();
    }
  } finally {
    rejected.destroy();
    fixture.cleanup();
  }
});

function makeRelationFixture(targetCount = 2) {
  const fixture = makeFixture(3);
  const target = fixture.importValues('target', new Uint32Array(targetCount));
  const indices = fixture.importValues('indices', Uint32Array.of(0, 1, 0));
  const recorder = new GPUComputationRecorder();
  const createBackend = (crossfilterId: string, keySpace: string, transferId: string) =>
    new GPUCrossfilterSelectionBackend({
      crossfilter: {...fixture.crossfilter, id: crossfilterId} as GPUCrossfilter,
      minimumKeyCount: 0,
      keySpaces: {
        row: {keyCount: 3, dimensions: {map: 'brush'}},
        [keySpace]: {keyCount: targetCount, dimensions: {}}
      },
      relations: {
        groups: {
          from: 'row',
          to: keySpace,
          transfer: new GPUTransferMask({
            id: transferId,
            source: fixture.output.view,
            target: target.view,
            relation: {layout: 'index', targets: indices.view},
            recorder
          }),
          output: target.view
        }
      }
    });
  return {fixture, target, createBackend, recorder};
}

test.each([
  'cf-selection-count-old-x',
  'cf-selection-count-old'
])('compiles transfer %s for a nonempty key space', transferId => {
  const {fixture, target, createBackend} = makeRelationFixture();
  const backend = createBackend('cf', 'old', transferId);
  try {
    useRealCompilation(fixture);
    expect(backend.getMask('old').buffer).toBe(target.view);
    expect(fixture.compile).toHaveBeenCalledTimes(1);
    const compiled: CompiledGPUCommandGraph = fixture.compile.mock.results[0].value;
    expect(compiled.stats.nodeOrder).toEqual([
      `${transferId}-clear`,
      'cf-selection-count-row-level-0',
      `${transferId}-scatter`,
      'cf-selection-count-row-finalize',
      'cf-selection-count-old-level-0',
      'cf-selection-count-old-finalize'
    ]);
  } finally {
    backend.destroy();
    fixture.cleanup();
  }
});

test.each([
  {
    label: 'known limitation: a generated finalize collision leaves counts reserved',
    nodeId: 'cf-selection-count-old-finalize',
    leakedImports: ['cf-selection-counts', 'cf-selection-all-row', 'cf-selection-all-old']
  },
  {
    label: 'known limitation: an all-rows collision leaves counts reserved',
    resourceId: 'cf-selection-all-old',
    leakedImports: ['cf-selection-counts', 'cf-selection-all-row']
  },
  {
    label: 'known limitation: a generated scratch collision leaves counts reserved',
    resourceId: 'cf-selection-count-old-level-0-values',
    leakedImports: ['cf-selection-counts', 'cf-selection-all-row', 'cf-selection-all-old']
  },
  {
    label: 'known limitation: a counts collision leaves the requested self-excluding mask reserved',
    resourceId: 'cf-selection-counts',
    excludeSource: 'map',
    leakedImports: ['cf-selection-all-row'],
    correctedCrossfilterId: 'cf-corrected'
  },
  {
    label: 'an empty reduction clear collision leaves the graph usable',
    transferId: 'cf-selection-count-old',
    transferNodeId: 'cf-selection-count-old-clear',
    targetCount: 0
  }
])('$label', testCase => {
  const {fixture, target, createBackend, recorder} = makeRelationFixture(testCase.targetCount);
  const transferId = testCase.transferId ?? 't';
  const rejected = createBackend('cf', 'old', transferId);
  try {
    if (testCase.nodeId)
      fixture.graph.addComputePass({id: testCase.nodeId, compile: () => ({encode() {}})});
    if (testCase.resourceId) fixture.importValues(testCase.resourceId, new Uint32Array(2));
    const importBuffer = vi.spyOn(fixture.graph, 'importBuffer');
    const createTransientBuffer = vi.spyOn(fixture.graph, 'createTransientBuffer');
    const addComputePass = vi.spyOn(fixture.graph, 'addComputePass');
    const diagnostic = new Error(
      testCase.resourceId
        ? `GPUCommandGraph resource id "${testCase.resourceId}" is already in use`
        : `GPUCommandGraph node id "${testCase.nodeId ?? testCase.transferNodeId}" is already in use`
    );
    const getMask = () => rejected.getMask('row', {excludeSource: testCase.excludeSource});
    expect(getMask).toThrow(diagnostic);
    expect(getMask).toThrow(diagnostic);
    expect(recorder.getNodeRecord(`${transferId}-clear`)).toBeUndefined();
    expect(recorder.getNodeRecord(`${transferId}-scatter`)).toBeUndefined();
    expect(fixture.compile).not.toHaveBeenCalled();
    rejected.destroy();
    const importedIds = importBuffer.mock.results.flatMap(result =>
      result.type === 'return' ? [result.value.id] : []
    );
    expect(importedIds).toEqual(testCase.leakedImports ?? []);
    if (testCase.transferNodeId) {
      expect(createTransientBuffer).not.toHaveReturned();
      expect(addComputePass).not.toHaveReturned();
    }
    if (testCase.excludeSource) {
      expect(() =>
        fixture.graph.importBuffer({
          id: 'cf-selection-all-row',
          byteLength: 12,
          usage: Buffer.STORAGE
        })
      ).toThrow('GPUCommandGraph resource id "cf-selection-all-row" is already in use');
    }

    useRealCompilation(fixture);
    const corrected = createBackend(testCase.correctedCrossfilterId ?? 'cf', 'new', 's');
    try {
      if (testCase.leakedImports?.includes('cf-selection-counts')) {
        expect(() => corrected.getMask('new')).toThrow(
          'GPUCommandGraph resource id "cf-selection-counts" is already in use'
        );
        expect(fixture.compile).not.toHaveBeenCalled();
        return;
      }
      expect(corrected.getMask('new').buffer).toBe(target.view);
      const compiled: CompiledGPUCommandGraph = fixture.compile.mock.results[0].value;
      expect(compiled.stats.nodeOrder.filter(id => id.startsWith('s-'))).toEqual([
        's-clear',
        's-scatter'
      ]);
    } finally {
      corrected.destroy();
    }
  } finally {
    rejected.destroy();
    fixture.cleanup();
  }
});

test('a caller-owned count buffer collision leaves transfer nodes available for a retry', () => {
  const fixture = makeFixture(3);
  const target = fixture.importValues('target', new Uint32Array(2));
  const indices = fixture.importValues('indices', new Uint32Array([0, 1, 0]));
  const collision = fixture.importValues('fake-filter-selection-counts', new Uint32Array(2));
  const transfer = new GPUTransferMask({
    id: 'transfer',
    source: fixture.output.view,
    target: target.view,
    relation: {layout: 'index', targets: indices.view}
  });
  const backend = new GPUCrossfilterSelectionBackend({
    crossfilter: fixture.crossfilter,
    minimumKeyCount: 0,
    keySpaces: {
      row: {keyCount: 3, dimensions: {map: 'brush'}},
      group: {keyCount: 2, dimensions: {}}
    },
    relations: {groups: {from: 'row', to: 'group', transfer, output: target.view}}
  });
  const createBuffer = vi.spyOn(fixture.device, 'createBuffer');
  try {
    for (let attempt = 0; attempt < 2; attempt++) {
      expect(() => backend.getMask('row')).toThrow(/resource id.*fake-filter-selection-counts/);
    }
    expect(createBuffer.mock.results.map(result => (result.value as Buffer).destroyed)).toEqual([
      true,
      true
    ]);
    expect(collision.buffer.destroyed).toBe(false);
    expect(fixture.compile).not.toHaveBeenCalled();
    expect(fixture.submit).not.toHaveBeenCalled();
    // The caller can still attach the transfer to its borrowed graph.
    expect(() => fixture.graph.add(transfer)).not.toThrow();
  } finally {
    backend.destroy();
    fixture.cleanup();
  }
});

test.each([
  {rowCount: 3, keySpace: 'row', level: 0},
  {rowCount: 257, keySpace: 'row', level: 1},
  {rowCount: 3, keySpace: 'group', level: 0}
])('a $keySpace reduction scratch collision at level $level leaves transfer nodes available', ({
  rowCount,
  keySpace,
  level
}) => {
  const fixture = makeFixture(rowCount);
  const target = fixture.importValues('target', new Uint32Array(2));
  const indices = fixture.importValues(
    'indices',
    Uint32Array.from({length: rowCount}, (_, index) => index % 2)
  );
  const resourceId = `fake-filter-selection-count-${keySpace}-level-${level}-values`;
  const collision = fixture.importValues(resourceId, new Uint32Array(1));
  const transfer = new GPUTransferMask({
    id: 'transfer',
    source: fixture.output.view,
    target: target.view,
    relation: {layout: 'index', targets: indices.view}
  });
  const backend = new GPUCrossfilterSelectionBackend({
    crossfilter: fixture.crossfilter,
    minimumKeyCount: 0,
    keySpaces: {
      row: {keyCount: rowCount, dimensions: {map: 'brush'}},
      group: {keyCount: 2, dimensions: {}}
    },
    relations: {groups: {from: 'row', to: 'group', transfer, output: target.view}}
  });
  try {
    for (let attempt = 0; attempt < 2; attempt++) {
      expect(() => backend.getMask('row')).toThrow(
        `GPUCommandGraph resource id "${resourceId}" is already in use`
      );
    }
    expect(collision.buffer.destroyed).toBe(false);
    expect(fixture.compile).not.toHaveBeenCalled();
    expect(fixture.submit).not.toHaveBeenCalled();
    expect(() => fixture.graph.add(transfer)).not.toThrow();
  } finally {
    backend.destroy();
    fixture.cleanup();
  }
});
