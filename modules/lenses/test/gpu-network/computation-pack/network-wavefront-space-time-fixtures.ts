// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {
  createGPUComputationCaptures,
  createGPUComputationRecord,
  type GPUComputationCapture
} from '@luma-contributors/analysis/computation-record';
import reachabilityArchive from '../../../../../docs/lens-records/gpu-network.network-reachability.json?raw';
import {fromRecordedLensFile} from '../../../src/computation-lenses/registry-implementation';
import {ViewRegistry} from '../../../src/computation-views/registry/view-registry';
import {REALIZED_VIEW} from '../../../src/computation-views/views/realized-view';
import {SKELETON_VIEW} from '../../../src/computation-views/views/skeleton-view';
import {NETWORK_WAVEFRONT_SPACE_TIME_VIEW} from '../../../src/gpu-network/computation-pack/views/index';
import {NETWORK_WAVEFRONT_VIEW} from '../../../src/gpu-network/computation-pack/views/network-wavefront-view';
import {ARCHIVED_READBACK_MASKS, ARCHIVED_REPLAY_MASK} from './network-wavefront-archive-fixture';

export function makeWavefrontRegistry() {
  const registry = new ViewRegistry();
  registry.register(NETWORK_WAVEFRONT_VIEW);
  registry.register(NETWORK_WAVEFRONT_SPACE_TIME_VIEW);
  registry.register(REALIZED_VIEW);
  registry.register(SKELETON_VIEW);
  return registry;
}

function makeCosts(
  iteration: number,
  values: ArrayLike<number>,
  provenance: GPUComputationCapture['provenance'] = 'gpu-readback',
  id = provenance === 'gpu-readback' ? `costs-round-${iteration}` : `costs-replay-${iteration}`
): GPUComputationCapture {
  return {id, name: 'costs', keySpace: 'node', elementType: 'f32', values, provenance, iteration};
}

export function makeSparseWavefrontRecord() {
  const record = createGPUComputationRecord({
    id: 'gpu-network.fixture',
    adapter: {backend: 'webgpu', description: 'Fixture GPU'},
    domains: ['gpu-network'],
    createdAt: '2026-12-03T00:00:00Z',
    graphs: [
      {
        id: 'network',
        domain: 'gpu-network',
        form: 'compiled',
        edges: [],
        nodes: [
          {
            id: 'relax',
            label: 'relax',
            namespace: '',
            kind: 'compute',
            reads: [],
            writes: [],
            attrs: {},
            loop: {id: 'relax', iteration: 8, maximumIterations: 11}
          },
          {
            id: 'finalize',
            label: 'finalize',
            namespace: '',
            kind: 'compute',
            reads: [],
            writes: [],
            attrs: {},
            workload: {variant: 'finalize'}
          }
        ]
      }
    ],
    axes: {
      keySpaces: [
        {id: 'node', label: 'node', size: 4},
        {id: 'edge', label: 'edge', size: 2}
      ],
      axes: [
        {id: 'entity', label: 'node', kind: 'data', keySpace: 'node', size: 4},
        {id: 'iteration', label: 'round', kind: 'execution', size: 12}
      ]
    }
  });
  const captures = createGPUComputationCaptures({
    runId: record.runId,
    executionId: record.executionId,
    snapshots: [
      {
        id: 'layout',
        name: 'layout',
        values: [0, 0, 2, 0, 2, 2, 0, 2],
        components: 2,
        elementType: 'f32',
        provenance: 'gpu-readback'
      },
      {
        id: 'offsets',
        name: 'offsets',
        values: [0, 1, 2, 2, 2],
        elementType: 'u32',
        provenance: 'gpu-readback'
      },
      {
        id: 'targets',
        name: 'targets',
        values: [1, 2],
        elementType: 'u32',
        provenance: 'gpu-readback'
      },
      {
        id: 'roads',
        name: 'roads',
        values: [],
        elementType: 'f32',
        provenance: 'gpu-readback',
        role: 'context',
        geometry: {
          kind: 'graph',
          coordinateModel: 'projected',
          layoutCapture: 'layout',
          offsetsCapture: 'offsets',
          targetsCapture: 'targets',
          valuesCapture: 'costs'
        }
      },
      makeCosts(11, [0, NaN, 6, Infinity]),
      makeCosts(9, [0, 2, Infinity, Infinity]),
      makeCosts(4, [0, Infinity, Infinity, Infinity]),
      {
        ...makeCosts(9, [0, 2, Infinity, Infinity], 'gpu-readback', 'second-round-nine'),
        afterNode: 'relax'
      },
      // The final readback has a post-round execution label outside the declared iteration axis.
      {...makeCosts(30, [0, 2, 6, 8], 'gpu-readback', 'costs'), afterNode: 'finalize'},
      // The same execution step label can also lie inside the declared axis.
      {...makeCosts(8, [0, 2, 6, 8]), afterNode: 'finalize'},
      // A short capture cannot support node-wise finiteness; round 10 remains a gap.
      makeCosts(10, [0, 2])
    ],
    stamps: [makeCosts(5, [0, 2, 6, 8])],
    replays: [makeCosts(6, [0, Infinity, 3, 4], 'gpu-replay')]
  });
  return {...record, captures};
}

export function loadEndOnlyReachabilityArchive() {
  return fromRecordedLensFile(JSON.parse(reachabilityArchive));
}

/** Restores only the finite/nonfinite evidence from the early archive, with byte-identical geometry. */
export function makeArchivedWavefrontRecord() {
  const {record} = loadEndOnlyReachabilityArchive();
  const nodeCount = 1199;
  const restoreMask = (mask: string) => {
    const bytes = atob(mask);
    return Float32Array.from({length: nodeCount}, (_, node) =>
      bytes.charCodeAt(Math.floor(node / 8)) & (1 << (node % 8)) ? 0 : Infinity
    );
  };
  const sidecar = record.captures!;
  const endCapture = sidecar.snapshots.find(capture => capture.id === 'costs')!;
  const seriesScope = {graph: endCapture.graph, resource: endCapture.resource};
  return {
    ...record,
    captures: {
      ...sidecar,
      snapshots: [
        ...sidecar.snapshots.filter(capture =>
          ['nodePositions', 'offsets', 'neighbors', 'road-context'].includes(capture.id)
        ),
        ...ARCHIVED_READBACK_MASKS.map(([round, mask]) =>
          round === 270
            ? {...endCapture, iteration: round, values: restoreMask(mask)}
            : {...makeCosts(round, restoreMask(mask)), ...seriesScope}
        )
      ],
      stamps: [],
      replays: [{...makeCosts(18, restoreMask(ARCHIVED_REPLAY_MASK), 'gpu-replay'), ...seriesScope}]
    }
  };
}
