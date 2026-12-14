// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUTransferMask} from '@luma-contributors/analysis/computation-record';
import {expect, test, vi} from 'vitest';
import {requireTestDevice} from '../../../../analysis/src/testing/require-test-device';
import {
  createCSRRelation,
  createFunctionRelation
} from '../../../src/computation-views/coordinator/key-relations';
import {LadderCoordinator} from '../../../src/computation-views/coordinator/ladder-coordinator';
import {GPUCrossfilterMaskBackend} from '../../../src/computation-views/coordinator/mask-resolution/gpu-crossfilter-mask-backend';
import type {
  GPUSelectionMaskResolutionResult,
  GPUSelectionViewBinding
} from '../../../src/computation-views/coordinator/mask-resolution/mask-resolution-types';
import type {SelectionClause} from '../../../src/computation-views/types';
import {referenceSelectionMask} from './selection-mask-oracle';
import {createSelectionMaskTestGraph} from './selection-mask-test-graph';

const ROW_VALUES = [10, 20, 30, 40];
const GROUP_VALUES = [8, 9, 10, 11];
const RELATED_GROUPS = [[0, 0], [0], [1], [2]];
const ROW_IDENTITY = [[0], [1], [2], [3]];
const LEFT_RANGE = [10, 10] as const;
const RIGHT_RANGE = [20, 30] as const;
const NATIVE_RANGE = [10, 10] as const;

function requireMask(result: GPUSelectionMaskResolutionResult) {
  expect(result.status).toBe('ok');
  if (result.status !== 'ok') throw new Error(JSON.stringify(result));
  return result.mask;
}

async function readMaskWords(buffer: Buffer): Promise<number[]> {
  const bytes = await buffer.readAsync();
  return Array.from(new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4));
}

test.each([
  'float32',
  'uint32'
] as const)('one %s range writes its persistent mask directly', async format => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, importValues, destroy} = createSelectionMaskTestGraph(device, 'direct-range');
  const compile = vi.spyOn(graph, 'compile');
  const values = format === 'float32' ? Float32Array.of(1, 2, 3) : Uint32Array.of(1, 2, 3);
  const input = importValues('values', values, format).view;
  const output = importValues('output', Uint32Array.of(77, 9, 9, 9, 88), 'uint32', 1, 3);
  const backend = new GPUCrossfilterMaskBackend({
    keySpaces: {rows: 3},
    views: [
      {
        selectionId: 'filter',
        keySpace: 'rows',
        graph,
        output: output.view,
        clauses: [{source: 'map', keySpace: 'rows', field: 'value', input}]
      }
    ]
  });
  try {
    const resolve = (predicate: SelectionClause['predicate']) =>
      requireMask(
        backend.resolveSelectionMask({
          selectionId: 'filter',
          keySpace: 'rows',
          keyCount: 3,
          resolution: 'intersect',
          clauses: [
            {clause: {source: 'map', keySpace: 'rows', label: 'range', predicate}, path: []}
          ]
        })
      );
    expect(resolve({kind: 'range', field: 'value', range: [2, 3]}).buffer).toBe(output.view);
    expect(await readMaskWords(output.buffer)).toEqual([77, 0, 1, 1, 88]);
    if (format === 'float32') {
      const inexact = 1 + 2 ** -25;
      resolve({kind: 'range', field: 'value', range: [inexact, inexact]});
      expect(await readMaskWords(output.buffer)).toEqual([77, 0, 0, 0, 88]);
    }
    resolve({kind: 'all'});
    expect(await readMaskWords(output.buffer)).toEqual([77, 1, 1, 1, 88]);
    expect(compile).toHaveBeenCalledOnce();
    const compiled: ReturnType<typeof graph.compile> = compile.mock.results[0].value;
    expect(backend.estimatedCommandNodeCount).toBe(format === 'float32' ? 2 : 1);
    expect(compiled.stats.nodeOrder).toEqual([
      'gpu-crossfilter-mask-backend-clause-0-range',
      ...(format === 'float32' ? ['gpu-crossfilter-mask-backend-clause-0-zero'] : [])
    ]);
  } finally {
    backend.destroy();
    destroy();
    compile.mockRestore();
  }
});

test('resident selection composes in the target domain and preserves independent view outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const createBuffer = device.createBuffer.bind(device);
  const readbacks: {count: () => number; restore: () => void}[] = [];
  const monitorBuffers = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    const mapRead = vi.spyOn(buffer, 'mapAndReadAsync');
    readbacks.push({count: () => mapRead.mock.calls.length, restore: () => mapRead.mockRestore()});
    return buffer;
  });
  const submit = vi.spyOn(device, 'submit');
  let expectedReadbacks = 0;
  const assertNoReadbacks = () => {
    expect(readbacks.reduce((count, spy) => count + spy.count(), 0)).toBe(expectedReadbacks);
  };
  const readOutput = async (buffer: Buffer) => {
    const words = await readMaskWords(buffer);
    expectedReadbacks++;
    assertNoReadbacks();
    return words;
  };
  const offsets = [0, 2, 3, 4, 5];
  const neighbors = RELATED_GROUPS.flat();
  const relation = createCSRRelation({
    id: 'row-groups',
    from: 'rows',
    to: 'groups',
    offsets,
    targets: neighbors,
    toCount: 4
  });
  const resources: ReturnType<typeof createSelectionMaskTestGraph>[] = [];
  const createGroupBinding = (viewId: string) => {
    const owned = createSelectionMaskTestGraph(device, `mask-${viewId}`);
    resources.push(owned);
    const {graph, importValues} = owned;
    const values = importValues('row-values', new Float32Array(ROW_VALUES), 'float32');
    const groupValues = importValues('group-values', new Uint32Array(GROUP_VALUES), 'uint32');
    const relationOffsets = importValues('offsets', new Uint32Array(offsets), 'uint32');
    const relationTargets = importValues('neighbors', new Uint32Array(neighbors), 'uint32');
    const output = importValues('output', Uint32Array.of(77, 9, 9, 9, 9, 88), 'uint32', 1, 4);
    const createClause = (source: string) => {
      const sourceMask = importValues(`${source}-mask`, new Uint32Array(4), 'uint32').view;
      const mapped = importValues(`${source}-mapped`, new Uint32Array(4), 'uint32').view;
      const transfer = new GPUTransferMask({
        id: `transfer-${source}`,
        source: sourceMask,
        target: mapped,
        relation: {layout: 'csr', offsets: relationOffsets.view, neighbors: relationTargets.view},
        mode: 'count'
      });
      return {
        source,
        keySpace: 'rows',
        field: 'value',
        input: values.view,
        sourceMask,
        transfers: [{relation, from: 'rows', to: 'groups', transfer, output: mapped}]
      };
    };
    const binding: GPUSelectionViewBinding = {
      selectionId: 'filter',
      viewId,
      keySpace: 'groups',
      graph,
      output: output.view,
      clauses: [
        createClause('left'),
        {source: 'native', keySpace: 'groups', field: 'value', input: groupValues.view},
        createClause('right')
      ]
    };
    return {binding, output, compile: vi.spyOn(graph, 'compile')};
  };
  let backend: GPUCrossfilterMaskBackend | undefined;
  let coordinator: LadderCoordinator | undefined;
  try {
    const table = createGroupBinding('table');
    const overview = createGroupBinding('overview');
    const rows = createSelectionMaskTestGraph(device, 'mask-rows');
    resources.push(rows);
    const rowValues = rows.importValues('values', new Float32Array(ROW_VALUES), 'float32');
    const rowMask = rows.importValues('output', Uint32Array.of(7, 7, 7, 7), 'uint32');
    const rowBinding: GPUSelectionViewBinding = {
      selectionId: 'filter',
      viewId: 'row-view',
      keySpace: 'rows',
      graph: rows.graph,
      output: rowMask.view,
      clauses: ['left', 'right'].map(source => ({
        source,
        keySpace: 'rows',
        field: 'value',
        input: rowValues.view
      }))
    };
    backend = new GPUCrossfilterMaskBackend({
      keySpaces: {rows: 4, groups: 4},
      views: [table.binding, overview.binding, rowBinding]
    });
    coordinator = new LadderCoordinator({maskBackend: backend});
    const current = coordinator;
    current.addRelations([relation]);
    current.registerKeySpace('rows', 4, () => ROW_VALUES);
    current.registerKeySpace('groups', 4, () => GROUP_VALUES);
    const resolve = (viewId: string, keySpace = 'groups') =>
      requireMask(current.resolveMask('filter', keySpace, {viewId, keyCount: 4}));
    const left: SelectionClause = {
      source: 'left',
      keySpace: 'rows',
      label: 'First row',
      predicate: {kind: 'range', field: 'value', range: LEFT_RANGE}
    };
    const right: SelectionClause = {
      source: 'right',
      keySpace: 'rows',
      label: 'Middle rows',
      clients: ['table', 'row-view'],
      predicate: {kind: 'range', field: 'value', range: RIGHT_RANGE}
    };
    current.addClause('filter', left);
    current.addClause('filter', right);
    current.addClause('filter', {
      source: 'table',
      keySpace: 'groups',
      label: 'Own clause',
      clients: ['table'],
      predicate: {kind: 'keys', keys: [3]}
    });
    const tableMask = resolve('table');
    expect(tableMask.buffer).toBe(table.output.view);
    expect(resolve('overview').buffer).toBe(overview.output.view);
    expect(resolve('row-view', 'rows').buffer).toBe(rowMask.view);
    assertNoReadbacks();

    const readTable = async (expected: number[]) =>
      expect(await readOutput(table.output.buffer)).toEqual([77, ...expected, 88]);
    const rowClauses = [
      {values: ROW_VALUES, range: LEFT_RANGE, targets: ROW_IDENTITY},
      {values: ROW_VALUES, range: RIGHT_RANGE, targets: ROW_IDENTITY}
    ];
    const groupClauses = rowClauses.map(clause => ({...clause, targets: RELATED_GROUPS}));
    await readTable(referenceSelectionMask(4, 'intersect', groupClauses));
    expect(await readOutput(overview.output.buffer)).toEqual([
      77,
      ...referenceSelectionMask(4, 'intersect', groupClauses.slice(0, 1)),
      88
    ]);
    expect(await readOutput(rowMask.buffer)).toEqual(
      referenceSelectionMask(4, 'intersect', rowClauses)
    );

    current.addClause('filter', {
      source: 'native',
      keySpace: 'groups',
      label: 'Local group',
      clients: ['table'],
      predicate: {kind: 'range', field: 'value', range: NATIVE_RANGE}
    });
    current.defineSelection('filter', 'union');
    expect(resolve('table')).toMatchObject({buffer: tableMask.buffer, generation: 2});
    assertNoReadbacks();
    await readTable(
      referenceSelectionMask(4, 'union', [
        ...groupClauses,
        {values: GROUP_VALUES, range: NATIVE_RANGE, targets: ROW_IDENTITY}
      ])
    );
    expect(await readOutput(overview.output.buffer)).toEqual([77, 1, 0, 0, 0, 88]);

    // Last applicable source was native, although the configured last GPU slot is right.
    current.defineSelection('filter', 'single');
    resolve('table');
    assertNoReadbacks();
    await readTable([0, 0, 1, 0]);
    current.clearClauses('filter', 'native');
    resolve('table');
    assertNoReadbacks();
    await readTable(referenceSelectionMask(4, 'single', groupClauses));

    current.addClause('filter', {
      ...right,
      predicate: {kind: 'range', field: 'value', range: [50, 60]}
    });
    resolve('table');
    assertNoReadbacks();
    await readTable([0, 0, 0, 0]);
    resolve('row-view', 'rows');
    assertNoReadbacks();
    expect(await readOutput(rowMask.buffer)).toEqual([0, 0, 0, 0]);
    rowValues.buffer.write(Float32Array.of(55), 0);
    resolve('row-view', 'rows');
    assertNoReadbacks();
    expect(await readOutput(rowMask.buffer)).toEqual([1, 0, 0, 0]);

    current.addClause('filter', {...left, predicate: {kind: 'all'}});
    resolve('table');
    assertNoReadbacks();
    await readTable([1, 1, 1, 0]);
    current.clearClauses('filter');
    const submissions = submit.mock.calls.length;
    expect(current.resolveMask('filter', 'groups', {viewId: 'table', keyCount: 4})).toEqual({
      status: 'empty'
    });
    expect(submit).toHaveBeenCalledTimes(submissions);
    expect(table.compile).toHaveBeenCalledTimes(1);
    expect(overview.compile).toHaveBeenCalledTimes(1);
  } finally {
    coordinator?.destroy();
    backend?.destroy();
    for (const resource of resources) resource.destroy();
    for (const spy of readbacks) spy.restore();
    submit.mockRestore();
    monitorBuffers.mockRestore();
  }
});

test('float32 closed ranges agree with the CPU resolver at inexact endpoints', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, importValues, destroy} = createSelectionMaskTestGraph(device, 'range-endpoints');
  let backend: GPUCrossfilterMaskBackend | undefined;
  let coordinator: LadderCoordinator | undefined;
  try {
    const values = Float32Array.of(1, 1 + 2 ** -23, 2, 3);
    const input = importValues('values', values, 'float32').view;
    const output = importValues('output', Uint32Array.of(7, 7, 7, 7), 'uint32');
    backend = new GPUCrossfilterMaskBackend({
      keySpaces: {rows: 4},
      views: [
        {
          selectionId: 'selection',
          keySpace: 'rows',
          graph,
          output: output.view,
          clauses: ['covering', 'brush'].map(source => ({
            source,
            keySpace: 'rows',
            field: 'value',
            input
          }))
        }
      ]
    });
    const current = new LadderCoordinator({maskBackend: backend});
    coordinator = current;
    current.registerKeySpace('rows', values.length, () => values);
    const options = {keyCount: values.length};
    const verify = async (expected: number[]) => {
      const cpu = current.resolve('selection', 'rows', options);
      if (cpu.status !== 'ok') throw new Error(JSON.stringify(cpu));
      const cpuFlags = Array.from(values, (_, key) => Number(cpu.keys.has(key)));
      expect(cpuFlags).toEqual(expected);
      expect(requireMask(current.resolveMask('selection', 'rows', options)).buffer).toBe(
        output.view
      );
      expect(await readMaskWords(output.buffer)).toEqual(cpuFlags);
    };
    const inexactBound = 1 + 2 ** -25;
    for (const {range, expected} of [
      {range: [inexactBound, 2], expected: [0, 1, 1, 0]},
      {range: [0, 1 - 2 ** -26], expected: [0, 0, 0, 0]},
      {range: [1, 1], expected: [1, 0, 0, 0]},
      {range: [inexactBound, inexactBound], expected: [0, 0, 0, 0]}
    ] as const) {
      current.addClause('selection', {
        source: 'brush',
        keySpace: 'rows',
        label: 'Brush',
        predicate: {kind: 'range', field: 'value', range}
      });
      await verify([...expected]);
    }
    current.addClause('selection', {
      source: 'covering',
      keySpace: 'rows',
      label: 'Third row',
      predicate: {kind: 'range', field: 'value', range: [2, 2]}
    });
    current.defineSelection('selection', 'union');
    await verify([0, 0, 1, 0]);
    current.defineSelection('selection', 'intersect');
    await verify([0, 0, 0, 0]);
  } finally {
    coordinator?.destroy();
    backend?.destroy();
    destroy();
  }
});

test('overlapping view outputs reject distinct wrappers over one native GPU buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const usage = Buffer.STORAGE;
  const original = device.createBuffer({id: 'native-output', byteLength: 260, usage});
  const wrapper = device.createBuffer({
    id: 'wrapped-output',
    handle: original.handle,
    byteLength: 260,
    usage
  });
  try {
    expect(wrapper).not.toBe(original);
    expect(wrapper.handle).toBe(original.handle);
    const firstGraph = new GPUCommandGraph(device, {id: 'first-native-output'});
    const secondGraph = new GPUCommandGraph(device, {id: 'second-native-output'});
    const originalHandle = firstGraph.importBuffer(
      {id: original.id, byteLength: original.byteLength, usage},
      original
    );
    const wrappedHandle = secondGraph.importBuffer(
      {id: wrapper.id, byteLength: wrapper.byteLength, usage},
      wrapper
    );
    const view = (
      viewId: string,
      graph: GPUCommandGraph,
      output: GPUSelectionViewBinding['output']
    ) => ({selectionId: 'filter', keySpace: 'rows', viewId, graph, output, clauses: []});
    const firstView = view(
      'first',
      firstGraph,
      firstGraph.createDataView(originalHandle, {format: 'uint32', length: 1})
    );
    const createBackend = (byteOffset: number) =>
      new GPUCrossfilterMaskBackend({
        keySpaces: {rows: 1},
        views: [
          firstView,
          view(
            'second',
            secondGraph,
            secondGraph.createDataView(wrappedHandle, {format: 'uint32', length: 1, byteOffset})
          )
        ]
      });
    expect(() => createBackend(0)).toThrow(/disjoint writable storage range/);
    const disjoint = createBackend(256);
    disjoint.destroy();
  } finally {
    wrapper.destroy();
    original.destroy();
  }
});

test('selection uses the prebound inverse relation followed by a forward relation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, importValues, destroy} = createSelectionMaskTestGraph(device, 'directed-chain');
  const createBuffer = device.createBuffer.bind(device);
  let controlWrites = 0;
  const monitorControls = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    if (buffer.id.endsWith('-range-state')) {
      const write = buffer.write.bind(buffer);
      vi.spyOn(buffer, 'write').mockImplementation((...args) => {
        controlWrites++;
        write(...args);
      });
    }
    return buffer;
  });
  const submit = vi.spyOn(device, 'submit');
  let backend: GPUCrossfilterMaskBackend | undefined;
  let coordinator: LadderCoordinator | undefined;
  try {
    const input = importValues('groups', Int32Array.of(-2, 5), 'sint32').view;
    const sourceMask = createTransientView(graph, 'source-mask', 'uint32', 2);
    const rowMask = createTransientView(graph, 'row-mask', 'uint32', 3);
    const markMask = createTransientView(graph, 'mark-mask', 'uint32', 3);
    const output = importValues('output', new Uint32Array(3), 'uint32');
    const offsets = importValues('inverse-offsets', Uint32Array.of(0, 2, 3), 'uint32').view;
    const neighbors = importValues('inverse-neighbors', Uint32Array.of(0, 1, 2), 'uint32').view;
    const targets = importValues('row-marks', Uint32Array.of(0, 1, 1), 'uint32').view;
    const inverse = new GPUTransferMask({
      id: 'groups-to-rows',
      source: sourceMask,
      target: rowMask,
      relation: {layout: 'csr', offsets, neighbors}
    });
    const forward = new GPUTransferMask({
      id: 'rows-to-marks',
      source: rowMask,
      target: markMask,
      relation: {layout: 'index', targets}
    });
    const rowGroups = createCSRRelation({
      id: 'row-groups',
      from: 'rows',
      to: 'groups',
      offsets: [0, 1, 2, 3],
      targets: [0, 0, 1],
      toCount: 2
    });
    const rowMarks = createFunctionRelation({
      id: 'row-marks',
      from: 'rows',
      to: 'marks',
      cardinality: 'N:1',
      fromCount: 3,
      map: row => Number(row > 0)
    });
    backend = new GPUCrossfilterMaskBackend({
      keySpaces: {groups: 2, rows: 3, marks: 3},
      views: [
        {
          selectionId: 'selection',
          keySpace: 'marks',
          graph,
          output: output.view,
          clauses: [
            {
              source: 'group-brush',
              keySpace: 'groups',
              field: 'value',
              input,
              sourceMask,
              transfers: [
                {
                  relation: rowGroups,
                  from: 'groups',
                  to: 'rows',
                  transfer: inverse,
                  output: rowMask
                },
                {relation: rowMarks, from: 'rows', to: 'marks', transfer: forward, output: markMask}
              ]
            }
          ]
        }
      ]
    });
    coordinator = new LadderCoordinator({maskBackend: backend});
    coordinator.addRelations([rowGroups, rowMarks]);
    coordinator.registerKeySpace('rows', 3);
    for (const range of [
      [-2, -2],
      [5, 5],
      [-2, 5],
      [5, 5]
    ] as const) {
      coordinator.addClause('selection', {
        source: 'group-brush',
        keySpace: 'groups',
        label: 'Group values',
        predicate: {kind: 'range', field: 'value', range}
      });
      const result = requireMask(coordinator.resolveMask('selection', 'marks', {keyCount: 3}));
      expect(result.buffer).toBe(output.view);
      expect(await readMaskWords(output.buffer)).toEqual(
        referenceSelectionMask(3, 'single', [{values: [-2, 5], range, targets: [[0, 1], [1]]}])
      );
    }
    const previousControlWrites = controlWrites;
    const previousSubmits = submit.mock.calls.length;
    expect(previousControlWrites).toBeGreaterThan(0);
    // The final brush selects group 1, which reaches mark 1 only through row 2.
    coordinator.registerKeySpace('rows', 2);
    expect(coordinator.resolveMask('selection', 'marks', {keyCount: 3})).toMatchObject({
      status: 'unknown',
      reason: expect.stringContaining('path keyCount for "rows" must be 3, received 2')
    });
    expect(controlWrites).toBe(previousControlWrites);
    expect(submit.mock.calls.length).toBe(previousSubmits);
  } finally {
    coordinator?.destroy();
    backend?.destroy();
    destroy();
    monitorControls.mockRestore();
    submit.mockRestore();
  }
});
