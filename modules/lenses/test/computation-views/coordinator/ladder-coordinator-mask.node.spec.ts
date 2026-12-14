// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder} from '@luma.gl/core';
import {
  createTransientView,
  GPUGraphDataView as GraphDataView,
  type CompiledGPUCommandGraph,
  type GPUCommandGraph
} from '@luma.gl/graph/api';
import {GPUTransferMask} from '@luma-contributors/analysis/computation-record';
import {expect, test, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../../../analysis/src/testing/index';
import {
  createFunctionRelation,
  createUnavailableRelation
} from '../../../src/computation-views/coordinator/key-relations';
import {LadderCoordinator} from '../../../src/computation-views/coordinator/ladder-coordinator';
import {GPUCrossfilterMaskBackend} from '../../../src/computation-views/coordinator/mask-resolution/gpu-crossfilter-mask-backend';
import type {
  GPUCrossfilterMaskBackendProps,
  GPUSelectionViewBinding
} from '../../../src/computation-views/coordinator/mask-resolution/mask-resolution-types';
import {getSelectionTransferBindings} from '../../../src/computation-views/coordinator/mask-resolution/selection-transfer-bindings';
import type {SelectionClause} from '../../../src/computation-views/types';
import {referenceSelectionMask} from './selection-mask-oracle';
import {createSelectionMaskTestGraph} from './selection-mask-test-graph';

const VALUES = [10, 20, 30];
const TARGET_KEYS = [0, 0, 1];
const RANGE_CLAUSE: SelectionClause = {
  source: 'brush',
  keySpace: 'rows',
  label: 'Brush values',
  predicate: {kind: 'range', field: 'value', range: [10, 10]}
};

function createFixture() {
  const device = createNullWebGPUDevice();
  const {graph, importValues, destroy} = createSelectionMaskTestGraph(device, 'mask-node');
  const input = importValues('values', new Float32Array(VALUES), 'float32').view;
  const sourceMask = importValues('source-mask', new Uint32Array(3), 'uint32').view;
  const mapped = importValues('mapped-mask', new Uint32Array(2), 'uint32').view;
  const output = importValues('output', new Uint32Array(2), 'uint32').view;
  const targets = importValues('targets', new Uint32Array(TARGET_KEYS), 'uint32').view;
  const transfer = new GPUTransferMask({
    id: 'rows-to-groups',
    source: sourceMask,
    target: mapped,
    relation: {layout: 'index', targets}
  });
  const relation = createFunctionRelation({
    id: 'groups',
    from: 'rows',
    to: 'groups',
    cardinality: 'N:1',
    fromCount: 3,
    map: key => TARGET_KEYS[key]
  });
  const view: GPUSelectionViewBinding = {
    selectionId: 'filter',
    viewId: 'table',
    keySpace: 'groups',
    graph,
    output,
    clauses: [
      {
        source: 'brush',
        keySpace: 'rows',
        field: 'value',
        input,
        sourceMask,
        transfers: [{relation, from: 'rows', to: 'groups', transfer, output: mapped}]
      }
    ]
  };
  const props: GPUCrossfilterMaskBackendProps = {keySpaces: {rows: 3, groups: 2}, views: [view]};
  return {
    device,
    graph,
    view,
    props,
    relation,
    importValues,
    sourceMask,
    mapped,
    targets,
    destroy: () => {
      destroy();
      device.destroy();
    }
  };
}

test('the CPU witness oracle distinguishes source intersection from target intersection', () => {
  const targets = TARGET_KEYS.map(group => [group]);
  const first = {values: VALUES, range: [10, 10] as const, targets};
  const second = {values: VALUES, range: [20, 30] as const, targets};
  expect(referenceSelectionMask(3, 'intersect', [first, second])).toEqual([1, 0, 0]);
  expect(referenceSelectionMask(3, 'union', [first, second])).toEqual([1, 1, 0]);
  expect(referenceSelectionMask(3, 'single', [second, first])).toEqual([1, 0, 0]);
  expect(referenceSelectionMask(3, 'intersect', [{values: VALUES, targets}])).toEqual([1, 1, 0]);
});

test('construction rejects invalid extents, destinations and directed bindings without compiling', () => {
  const fixture = createFixture();
  const {graph, props, view, importValues} = fixture;
  const compile = vi.spyOn(graph, 'compile');
  const [clause] = view.clauses;
  const binding = clause.transfers?.[0];
  if (!binding) throw new Error('Test requires a prebound transfer');
  const withView = (options: Partial<GPUSelectionViewBinding>) => ({
    ...props,
    views: [{...view, ...options}]
  });
  const withTransfer = (options: Partial<typeof binding>) =>
    withView({clauses: [{...clause, transfers: [{...binding, ...options}]}]});
  try {
    const shortOutput = importValues('short', new Uint32Array(1), 'uint32').view;
    const transient = createTransientView(graph, 'transient-output', 'uint32', 2);
    const wrongSource = importValues('other-source', new Uint32Array(3), 'uint32').view;
    const wrongTarget = importValues('other-target', new Uint32Array(2), 'uint32').view;
    const wrongGraph = createSelectionMaskTestGraph(fixture.device, 'different-graph');
    try {
      const differentOutput = wrongGraph.importValues('output', new Uint32Array(2), 'uint32').view;
      const cases: [GPUCrossfilterMaskBackendProps, string][] = [
        [{...props, keySpaces: {rows: -1}}, 'keySpaces[rows] must be an integer'],
        [
          withView({clauses: Array.from({length: 5000}, () => clause)}),
          'estimated command node count must be at most 32768'
        ],
        [withView({keySpace: 'unknown'}), 'keySpace must name a declared key space'],
        [withView({output: shortOutput}), 'output must have 2 rows'],
        [withView({output: transient}), 'output must have a live default imported buffer'],
        [withView({output: differentOutput}), 'output views must belong to the target graph'],
        [
          withView({clauses: [clause, clause]}),
          'clauses[1] must have a unique source and key space'
        ],
        [withView({clauses: [{...clause, input: shortOutput}]}), 'input must have 3 rows'],
        [withView({clauses: [{...clause, sourceMask: undefined}]}), 'sourceMask must be supplied'],
        [
          withView({clauses: [{...clause, sourceMask: wrongSource}]}),
          'transfer source must be the preceding mask view'
        ],
        [
          withView({clauses: [{...clause, transfers: []}]}),
          'transfers must end in key space "groups"'
        ],
        [withTransfer({from: 'groups'}), 'transfers[0].from must be "rows"'],
        [
          withTransfer({relation: {...binding.relation, to: 'other'}}),
          'relation endpoints must match'
        ],
        [withTransfer({output: wrongTarget}), 'transfer target must be its declared output view'],
        [
          withView({output: binding.output}),
          'output must use separate storage from selection scratch'
        ],
        [{...props, views: [view, view]}, 'must have a unique selection, view and key space'],
        [
          {...props, views: [view, {...view, viewId: 'other'}]},
          'graph must be dedicated to one view binding'
        ]
      ];
      for (const [options, reason] of cases) {
        const escapedReason = reason.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        expect(() => new GPUCrossfilterMaskBackend(options)).toThrow(
          new RegExp('^gpu-crossfilter-mask-backend .*' + escapedReason)
        );
      }
      expect(compile).not.toHaveBeenCalled();
    } finally {
      wrongGraph.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

test('construction requires resident backing and accepts graph-written transient scratch', () => {
  const fixture = createFixture();
  const {graph, props, view} = fixture;
  const [clause] = view.clauses;
  const declarations = vi.spyOn(graph, 'addComputePass');
  const unbound = (id: string, length: number) =>
    graph.createDataView(
      graph.importBuffer({id, byteLength: Math.max(1, length) * 4, usage: Buffer.STORAGE}),
      {format: 'uint32', length}
    );
  const createBackend = (
    input = clause.input,
    targets = fixture.targets,
    output = view.output,
    sourceMask = fixture.sourceMask,
    mapped = fixture.mapped
  ) =>
    new GPUCrossfilterMaskBackend({
      ...props,
      views: [
        {
          ...view,
          output,
          clauses: [
            {
              ...clause,
              input,
              sourceMask,
              transfers: [
                {
                  relation: fixture.relation,
                  from: 'rows',
                  to: 'groups',
                  output: mapped,
                  transfer: new GPUTransferMask({
                    id: 'storage-plan',
                    source: sourceMask,
                    target: mapped,
                    relation: {layout: 'index', targets}
                  })
                }
              ]
            }
          ]
        }
      ]
    });
  try {
    const unboundOutput = unbound('unbound-output', 2);
    const unboundInput = unbound('unbound-input', 3);
    const unboundAdjacency = unbound('unbound-adjacency', 3);
    const transientInput = createTransientView(graph, 'transient-input', 'float32', 3);
    const transientTargets = createTransientView(graph, 'transient-adjacency', 'uint32', 3);
    expect(() => createBackend(undefined, undefined, unboundOutput)).toThrow(
      /output must have a live default imported buffer/
    );
    for (const input of [unboundInput, transientInput]) {
      expect(() => createBackend(input)).toThrow(/input must have a live default imported buffer/);
    }
    for (const targets of [unboundAdjacency, transientTargets]) {
      expect(() => createBackend(undefined, targets)).toThrow(
        /transfer\.relation\[0\] must have a live default imported buffer/
      );
    }
    expect(() =>
      createBackend(undefined, undefined, undefined, unbound('unbound-scratch', 3))
    ).toThrow(/sourceMask must have a live default imported buffer/);
    expect(
      () =>
        new GPUCrossfilterMaskBackend({
          keySpaces: {empty: 0},
          views: [
            {...view, keySpace: 'empty', output: unbound('unbound-empty-output', 0), clauses: []}
          ]
        })
    ).toThrow(/output must have a live default imported buffer/);

    const sourceMask = createTransientView(graph, 'transient-source-mask', 'uint32', 3);
    const mapped = createTransientView(graph, 'transient-mapped-mask', 'uint32', 2);
    const backend = createBackend(undefined, undefined, undefined, sourceMask, mapped);
    backend.destroy();
    expect(declarations).not.toHaveBeenCalled();
  } finally {
    fixture.destroy();
  }
});

test('structural graph views participate in adjacency alias validation', () => {
  const fixture = createFixture();
  const {graph, props, view, sourceMask, mapped, targets, relation} = fixture;
  try {
    // Model the same public GraphDataView shape from another module condition.
    const foreignTargets = {...targets};
    expect(foreignTargets).not.toBeInstanceOf(GraphDataView);
    const output = graph.createDataView(targets.buffer, {format: 'uint32', length: 2});
    const transfer = new GPUTransferMask({
      id: 'structural-targets',
      source: sourceMask,
      target: mapped,
      relation: {layout: 'index', targets: foreignTargets}
    });
    expect(
      () =>
        new GPUCrossfilterMaskBackend({
          ...props,
          views: [
            {
              ...view,
              output,
              clauses: [
                {
                  ...view.clauses[0],
                  transfers: [{relation, from: 'rows', to: 'groups', transfer, output: mapped}]
                }
              ]
            }
          ]
        })
    ).toThrow(/outputs must not share buffers with inputs.*transfer\.relation\[0\]/);

    const {nodes} = transfer.prepareCommandNodes(graph);
    const [clear, scatter] = nodes;
    const malformedScatter = {
      ...scatter,
      resources: scatter.resources?.map((resource, index) =>
        index === 1 ? {buffer: targets.buffer, usage: 'storage-read' as const} : resource
      )
    };
    expect(() =>
      getSelectionTransferBindings('gpu-crossfilter-mask-backend', [clear, malformedScatter])
    ).toThrow(/transfer resources must be graph data views/);
  } finally {
    fixture.destroy();
  }
});

test('transfer node ID collisions are refused before declaring any graph nodes', () => {
  const fixture = createFixture();
  const {graph, props, view, importValues, targets, relation} = fixture;
  const declarations = vi.spyOn(graph, 'addComputePass');
  const [clause] = view.clauses;
  class TransferWithMaskNodeId extends GPUTransferMask {
    override prepareCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>) {
      const prepared = super.prepareCommandNodes(graph);
      return {
        ...prepared,
        nodes: prepared.nodes.map((node, index) =>
          index === 0 ? {...node, id: 'gpu-crossfilter-mask-backend-clause-1-start'} : node
        )
      };
    }
  }
  try {
    const sourceMask = importValues('second-source', new Uint32Array(3), 'uint32').view;
    const output = importValues('second-mapped', new Uint32Array(2), 'uint32').view;
    const transferProps = {
      id: 'rows-to-groups',
      source: sourceMask,
      target: output,
      relation: {layout: 'index' as const, targets}
    };
    const withSecondTransfer = (transfer: GPUTransferMask) =>
      new GPUCrossfilterMaskBackend({
        ...props,
        views: [
          {
            ...view,
            clauses: [
              clause,
              {
                ...clause,
                source: 'second-brush',
                sourceMask,
                transfers: [{relation, from: 'rows', to: 'groups', transfer, output}]
              }
            ]
          }
        ]
      });
    expect(() => withSecondTransfer(new GPUTransferMask(transferProps))).toThrow(
      /transfer node id "rows-to-groups-clear" must be unique/
    );
    expect(() => withSecondTransfer(new TransferWithMaskNodeId(transferProps))).toThrow(
      /transfer node id "gpu-crossfilter-mask-backend-clause-1-start" must be unique/
    );
    expect(declarations).not.toHaveBeenCalled();
  } finally {
    fixture.destroy();
  }
});

test('the coordinator uses the same applicable clauses for CPU and resident resolution', () => {
  const resolveSelectionMask = vi.fn(() => ({status: 'unknown' as const, reason: 'test resolver'}));
  const coordinator = new LadderCoordinator({maskBackend: {resolveSelectionMask}});
  const options = {viewId: 'chart', keyCount: 3};
  try {
    coordinator.registerKeySpace('rows', 3, () => VALUES);
    coordinator.addClause('selection', RANGE_CLAUSE);
    coordinator.addClause('selection', {...RANGE_CLAUSE, source: 'chart'});
    coordinator.addClause('selection', {...RANGE_CLAUSE, source: 'other', clients: ['table']});
    expect(coordinator.resolve('selection', 'rows', options)).toEqual({
      status: 'ok',
      keys: new Set([0])
    });
    expect(coordinator.resolveMask('selection', 'rows', options).status).toBe('unknown');
    expect(resolveSelectionMask).toHaveBeenLastCalledWith(
      expect.objectContaining({
        resolution: 'single',
        clauses: [{clause: RANGE_CLAUSE, keyCount: 3, path: []}]
      })
    );
    coordinator.clearClauses('selection', 'brush');
    expect(coordinator.resolve('selection', 'rows', options)).toEqual({status: 'empty'});
    expect(coordinator.resolveMask('selection', 'rows', options)).toEqual({status: 'empty'});
    expect(resolveSelectionMask).toHaveBeenCalledTimes(1);
  } finally {
    coordinator.destroy();
  }
});

test('unavailable clauses or relations submit nothing, and valid repeated requests reuse compilation', () => {
  const fixture = createFixture();
  const {graph, device, props, relation, view} = fixture;
  const backend = new GPUCrossfilterMaskBackend(props);
  const coordinator = new LadderCoordinator({maskBackend: backend});
  const encodingError = new Error('encode failed');
  const encode = vi.fn().mockImplementationOnce(() => {
    throw encodingError;
  });
  const compiled = {encode, destroy: vi.fn()} as unknown as CompiledGPUCommandGraph;
  const declarations = vi.spyOn(graph, 'addComputePass');
  const compile = vi.spyOn(graph, 'compile').mockReturnValue(compiled);
  const submit = vi.spyOn(device, 'submit').mockImplementation(() => {});
  const failedEncoder = {finish: vi.fn(), destroy: vi.fn()};
  const successfulEncoder = {finish: vi.fn(), destroy: vi.fn()};
  vi.spyOn(device, 'createCommandEncoder')
    .mockReturnValueOnce(failedEncoder as unknown as CommandEncoder)
    .mockReturnValue(successfulEncoder as unknown as CommandEncoder);
  const options = {viewId: 'table', keyCount: 2};
  const resolve = () => coordinator.resolveMask('filter', 'groups', options);
  try {
    expect(resolve()).toEqual({status: 'empty'});
    coordinator.addClause('filter', RANGE_CLAUSE);
    expect(resolve()).toMatchObject({
      status: 'unknown',
      reason: expect.stringContaining('prebound directed relation path')
    });
    coordinator.addRelations([{...relation, id: 'wrong-relation'}]);
    expect(resolve()).toMatchObject({
      status: 'unknown',
      reason: expect.stringContaining('prebound directed relation path')
    });
    coordinator.removeRelations(['wrong-relation']);
    coordinator.addRelations([{...relation}]);
    expect(resolve()).toMatchObject({
      status: 'unknown',
      reason: expect.stringContaining('prebound directed relation path')
    });
    coordinator.addRelations([
      createUnavailableRelation({...relation, reason: 'uncaptured topology'})
    ]);
    expect(resolve()).toMatchObject({
      status: 'unknown',
      reason: expect.stringContaining('uncaptured topology')
    });
    coordinator.addRelations([relation]);
    coordinator.registerKeySpace('rows', 2);
    expect(resolve()).toMatchObject({
      status: 'unknown',
      reason: expect.stringContaining('keyCount must be 3')
    });
    coordinator.registerKeySpace('rows', 3, () => VALUES);
    expect(coordinator.resolveMask('filter', 'groups', {...options, keyCount: 3})).toMatchObject({
      status: 'unknown',
      reason: expect.stringContaining('keyCount for target "groups" must be 2')
    });
    expect(
      coordinator.resolveMask('filter', 'groups', {viewId: 'missing', keyCount: 2})
    ).toMatchObject({
      status: 'unknown',
      reason: expect.stringContaining('no persistent output')
    });
    for (const [predicate, reason] of [
      [{kind: 'keys', keys: [0]}, 'explicit keys'],
      [{kind: 'range', field: 'wrong', range: [10, 10]}, 'range field must be "value"'],
      [{kind: 'range', field: 'value', range: [10, 5]}, 'ordered, finite endpoints'],
      [{kind: 'range', field: 'value', range: [10, 1e40]}, 'representable as float32']
    ] as const) {
      coordinator.addClause('filter', {...RANGE_CLAUSE, predicate});
      expect(resolve()).toMatchObject({status: 'unknown', reason: expect.stringContaining(reason)});
    }
    coordinator.addClause('filter', RANGE_CLAUSE);
    coordinator.addClause('filter', {...RANGE_CLAUSE, source: 'unbound'});
    expect(resolve()).toMatchObject({
      status: 'unknown',
      reason: expect.stringContaining('has no GPU binding')
    });
    coordinator.clearClauses('filter', 'unbound');
    expect(declarations).not.toHaveBeenCalled();
    expect(compile).not.toHaveBeenCalled();
    expect(submit).not.toHaveBeenCalled();

    expect(coordinator.resolve('filter', 'groups', options)).toEqual({
      status: 'ok',
      keys: new Set([0])
    });
    expect(() => resolve()).toThrow(encodingError);
    expect(failedEncoder.destroy).toHaveBeenCalledTimes(1);
    expect(failedEncoder.finish).not.toHaveBeenCalled();
    expect(submit).not.toHaveBeenCalled();
    expect(resolve()).toEqual({
      status: 'ok',
      mask: {buffer: view.output, keySpace: 'groups', keyCount: 2, generation: 1}
    });
    expect(resolve()).toMatchObject({status: 'ok', mask: {buffer: view.output, generation: 2}});
    expect(compile).toHaveBeenCalledTimes(1);
    expect(submit).toHaveBeenCalledTimes(2);
    expect(successfulEncoder.finish).toHaveBeenCalledTimes(2);
    expect(declarations.mock.calls.length).toBeLessThanOrEqual(backend.estimatedCommandNodeCount);
    backend.destroy();
    expect(compiled.destroy).toHaveBeenCalledTimes(1);
    expect(() => resolve()).toThrow('gpu-crossfilter-mask-backend backend must be live');
  } finally {
    coordinator.destroy();
    backend.destroy();
    fixture.destroy();
  }
});
