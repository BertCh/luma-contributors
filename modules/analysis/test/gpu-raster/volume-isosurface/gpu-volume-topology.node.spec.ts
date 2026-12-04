// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUVolumeIsosurface,
  type GPUVolumeIsosurfaceProps
} from '../../../src/raster-analysis/volume-isosurface/gpu-volume-isosurface';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  getBodyDiagonalTopology,
  makeCaseThirteenTunnel,
  makeOppositeCheckerboardFaces,
  TOPOLOGY_UNIT_GRID,
  traceRefinedTopology,
  validateTopologyReadbackCount
} from './volume-topology-reference';
import {evaluateTrilinear} from './volume-isosurface-oracle';

function withTopologyGraph(run: (graph: GPUCommandGraph, props: GPUVolumeIsosurfaceProps) => void) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
  try {
    run(graph, {
      id: 'volume-topology-test',
      topology: 'mc33',
      grid: TOPOLOGY_UNIT_GRID,
      values: createTransientView(graph, 'values', 'float32', 8),
      validity: createTransientView(graph, 'validity', 'uint32', 8),
      output: {
        positions: createTransientView(graph, 'positions', 'float32x3', 16),
        normals: createTransientView(graph, 'normals', 'float32x3', 16),
        triangles: createTransientView(graph, 'triangles', 'uint32x3', 36),
        sourceCellRows: createTransientView(graph, 'source-cells', 'uint32', 36),
        status: {
          count: scalar('count'),
          requiredCount: scalar('required-count'),
          vertexCount: scalar('vertex-count'),
          requiredVertexCount: scalar('required-vertices'),
          overflow: scalar('overflow'),
          complete: scalar('complete')
        }
      }
    });
  } finally {
    device.destroy();
  }
}

it.each([
  'classic',
  null
])('rejects unsupported topology %s with the contributor ID and limit', value => {
  withTopologyGraph((_graph, props) => {
    const topology = value as unknown as GPUVolumeIsosurfaceProps['topology'];
    expect(() => new GPUVolumeIsosurface({...props, topology})).toThrow(
      /^volume-topology-test topology must be 'face-decider' or 'mc33'$/
    );
  });
});

it('distinguishes two opposite checkerboard faces whose connections agree at both endpoints', () => {
  expect(traceRefinedTopology(makeOppositeCheckerboardFaces(false).values)).toMatchObject({
    euler: 2,
    components: 2,
    nonManifoldEdges: 0,
    inconsistentEdges: 0
  });
  expect(traceRefinedTopology(makeOppositeCheckerboardFaces(true).values)).toMatchObject({
    euler: 0,
    components: 1,
    nonManifoldEdges: 0,
    inconsistentEdges: 0
  });
});

it.each([
  'mc33',
  'face-decider'
] as const)('snapshots topology %s and declares the matching kernels', topology => {
  withTopologyGraph((graph, props) => {
    props.topology = topology;
    const contributor = new GPUVolumeIsosurface(props);
    props.topology = topology === 'mc33' ? 'face-decider' : 'mc33';
    const nodes = contributor.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const count = sources.get('volume-topology-test-count');
    const triangles = sources.get('volume-topology-test-triangles');
    const status = sources.get('volume-topology-test-triangle-status');
    if (topology === 'mc33') {
      expect(count).toContain('resolveVolumeInterior(samples, isovalue, loops, code)');
      expect(count).toContain('tunnel.length + 2u * tunnel.bridgeCount');
      expect(triangles).toContain('let tunnel = getVolumeTunnel(loops, code);');
      expect(status).toContain('firstDropped[firstDroppedOffset + 1u] == 0xffffffffu');
    } else {
      expect(count).not.toContain('resolveVolumeInterior');
      expect(triangles).not.toContain('getVolumeTunnel');
      expect(status).not.toContain('firstDroppedOffset + 1u');
    }
  });
});

it('uses the analytic separator for a body tunnel narrower than a refinement cell', () => {
  expect(getBodyDiagonalTopology(3 - 1 / 1024)).toEqual({
    euler: 2,
    components: 2,
    boundaryEdges: 6
  });
  expect(getBodyDiagonalTopology(3 + 1 / 1024)).toEqual({
    euler: 0,
    components: 1,
    boundaryEdges: 6
  });
  expect(() => getBodyDiagonalTopology(3)).toThrow('requires a regular level');
});

it('distinguishes the two skewed body diagonals by their off-center slice', () => {
  // At depth 3/4 the two negative diagonal entries are -61/4 and -1/2.
  // The restriction to the diagonal is a negative definite quadratic since
  // their product is 61/8 and the off-diagonal entry is 1.
  const skewed = Float32Array.of(-64, 1, 1, 1, 1, 1, 1, -1);
  expect(evaluateTrilinear(skewed, [0, 0, 0.75])).toBe(-61 / 4);
  expect(evaluateTrilinear(skewed, [1, 1, 0.75])).toBe(-1 / 2);
  // The center average is negative, but 10 - 28t + 20t² remains positive at its minimum.
  expect(traceRefinedTopology(Float32Array.of(-9, 1, 1, 1, 1, 1, 1, -1))).toMatchObject({
    euler: 2,
    components: 2
  });
});

it('establishes which corner joins in the published 13.5.2 counterexample', () => {
  const {values} = makeCaseThirteenTunnel();
  const firstPositive = evaluateTrilinear(values, [1, 0, 0.75]);
  const secondPositive = evaluateTrilinear(values, [0, 1, 0.75]);
  const firstOther = evaluateTrilinear(values, [0, 0, 0.75]);
  const secondOther = evaluateTrilinear(values, [1, 1, 0.75]);
  expect(firstPositive).toBeGreaterThan(0);
  expect(secondPositive).toBeGreaterThan(0);
  // Along the B–D diagonal this makes the quadratic form positive definite.
  // The two positive sites (upper corners 5 and 6) can be joined at this height.
  expect(firstPositive * secondPositive).toBeGreaterThan(firstOther * secondOther);

  // Corner 1's slice value turns positive before t=0.07. Before then, A and C
  // are both positive and their product exceeds the largest possible negative B*D.
  expect(evaluateTrilinear(values, [1, 0, 0.07])).toBeGreaterThan(0);
  const lowerBound =
    evaluateTrilinear(values, [0, 0, 0.07]) * evaluateTrilinear(values, [1, 1, 0.07]);
  expect(lowerBound).toBeGreaterThan(values[1] * values[2]);
  expect(traceRefinedTopology(values)).toMatchObject({
    euler: 1,
    components: 2,
    nonManifoldEdges: 0,
    inconsistentEdges: 0
  });
});

it.each([
  'count',
  'vertexCount'
] as const)('rejects an unwritten or excessive live %s before decoding', name => {
  expect(() => validateTopologyReadbackCount(name, 0x7fc12345, 12)).toThrow(`test ${name}`);
  expect(() => validateTopologyReadbackCount(name, 13, 12)).toThrow(`test ${name}`);
  expect(() => validateTopologyReadbackCount(name, 12, 12)).not.toThrow();
  expect(() => validateTopologyReadbackCount(name, 0, 0)).not.toThrow();
});
