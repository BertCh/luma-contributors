// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {Buffer} from '@luma.gl/core';
import {expect, it, vi} from 'vitest';
import {
  getGPUNetworkSnappingMaximumCandidateEdgeCount,
  GPUNetworkSnapping
} from '../../../src/gpu-network/network-accessibility/gpu-network-snapping';
import {
  createKernelAuditContext,
  getDeclaredNodes
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';

function createFixture(
  points: number,
  edges: number,
  candidateCapacity: number,
  greatCircle = false,
  bindingLimit = 512
) {
  const context = createKernelAuditContext('snapping-preflight');
  const {view, device} = context;
  Object.assign(device.limits, {maxStorageBufferBindingSize: bindingLimit});
  const contributor = new GPUNetworkSnapping({
    positions: view('float32x2', points),
    topology: {
      offsets: view('uint32', edges + 2),
      neighbors: view('uint32', edges),
      nodePositions: view('float32x2', edges + 1)
    },
    maximumSnapDistance: view('float32', 1),
    candidateCapacity,
    spatialContext: greatCircle
      ? {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      : undefined,
    output: {snappedEdges: view('uint32', points), status: {overflow: view('uint32', 1)}}
  });
  return {context, contributor};
}

it('snapping imports nearest-feature search without loading the spatial-join barrel', () => {
  const source = readFileSync(
    new URL(
      '../../../src/gpu-network/network-accessibility/gpu-network-snapping.ts',
      import.meta.url
    ),
    'utf8'
  );
  expect(source).toMatch(
    /import\s*\{[^}]*\bGPUNearestFeatureJoin\b[^}]*\}\s*from\s*'[^']*\/gpu-nearest-feature-join'/
  );
  expect(source).not.toMatch(/from\s*'[^']*\/spatial-join(?:\/index)?'/);
});

it('snapping treats candidateCapacity as total pairs, independently of the point count', () => {
  const {context, contributor} = createFixture(33, 4, 32);
  try {
    const nodes = contributor.getCommandNodes(context.graph);
    for (const {id: name, source, constants} of getParsedKernelSources(nodes).configurations) {
      expect(auditWGSLModule(source, constants), name).toEqual([]);
    }
    expect(() => nodes.forEach(node => context.graph.add(node))).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it.each([
  [500, 16],
  [768, 32],
  [1016, 64]
])('snapping declares the advertised planar BVH maximum at %i binding bytes', (limit, expected) => {
  const accepted = createFixture(2, expected, 4, false, limit);
  const rejected = createFixture(2, expected + 1, 4, false, limit);
  try {
    expect(getGPUNetworkSnappingMaximumCandidateEdgeCount(accepted.context.device)).toBe(expected);
    expect(() => accepted.context.graph.add(accepted.contributor)).not.toThrow();
    expect(() => rejected.context.graph.add(rejected.contributor)).toThrow(
      `topology edges with candidateCapacity must be at most ${expected}`
    );
  } finally {
    rejected.context.device.destroy();
    accepted.context.device.destroy();
  }
});

for (const [name, points, edges, capacity, greatCircle, bindingLimit, expected] of [
  ['candidate geometry', 33, 4, 65, false, 512, /candidates needs 520 bytes/],
  ['rounded BVH', 2, 30, 4, false, 500, /topology edges with candidateCapacity must be at most 16/],
  ['great-circle node table', 50, 4, 4, true, 512, /nodeTable needs 540 bytes/]
] as const) {
  it(`snapping checks ${name} scratch before any graph mutation`, () => {
    const {context, contributor} = createFixture(
      points,
      edges,
      capacity,
      greatCircle,
      bindingLimit
    );
    const create = vi.spyOn(context.graph, 'createTransientBuffer');
    try {
      expect(() => context.graph.add(contributor)).toThrow(expected);
      expect(create).not.toHaveBeenCalled();
      expect(getDeclaredNodes(context)).toHaveLength(0);
    } finally {
      context.device.destroy();
    }
  });
}

it('the great-circle route does not preflight unused planar candidate storage', () => {
  const {context, contributor} = createFixture(2, 4, 10000, true);
  try {
    expect(() => context.graph.add(contributor)).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('snapping ignores unused optional weights without STORAGE usage', () => {
  const {context} = createFixture(2, 4, 4);
  const {view, graph} = context;
  const unused = graph.createTransientBuffer({
    id: 'unused-weights',
    byteLength: 16,
    usage: Buffer.COPY_DST
  });
  try {
    const contributor = new GPUNetworkSnapping({
      positions: view('float32x2', 2),
      topology: {
        offsets: view('uint32', 4),
        neighbors: view('uint32', 4),
        nodePositions: view('float32x2', 3),
        weights: graph.createDataView(unused, {format: 'float32', length: 4})
      },
      output: {snappedEdges: view('uint32', 2)}
    });
    expect(() => graph.add(contributor)).not.toThrow();
  } finally {
    context.device.destroy();
  }
});
