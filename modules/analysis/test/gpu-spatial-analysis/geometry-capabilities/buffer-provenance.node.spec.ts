// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUBufferSurfaceWithMembership,
  type GPUBufferSurfaceWithMembershipProps
} from '../../../src/gpu-spatial-analysis/geometry-capabilities/buffer-provenance/gpu-buffer-surface-with-membership';
import {
  createInputBuffer,
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {makeBufferMembershipOutput} from './buffer-provenance-fixture';
import {
  BUFFER_DISTANCES,
  BUFFER_SOURCES,
  bufferRectangleOnCPU,
  bufferRectanglesOnCPU,
  triangleInradiusOnCPU
} from './buffer-provenance-oracle';

function makeFixture(featureCount = 4) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const allocate = <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x4'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props: GPUBufferSurfaceWithMembershipProps = {
    id: 'test-buffer',
    geometry: {
      kind: 'polygons',
      positions: allocate('positions', 'float32x2', 4 * featureCount),
      featureOffsets: allocate('features', 'uint32', featureCount + 1),
      polygonOffsets: allocate('polygons', 'uint32', featureCount + 1),
      ringOffsets: allocate('rings', 'uint32', featureCount + 1)
    },
    distances: allocate('distances', 'float32', featureCount),
    parameters: allocate('parameters', 'float32', 4),
    joinStyle: 'mitre',
    capacity: {intersections: 256, nodedSegments: 512},
    vertexTolerance: 1 / 64,
    output: makeBufferMembershipOutput(allocate)
  };
  return {graph, allocate, props};
}

it('derives signed rectangular buffers, interior-only source intersections and union components', () => {
  expect(bufferRectangleOnCPU([0, 0, 2, 2], -1)).toBeUndefined();
  expect(
    bufferRectanglesOnCPU(BUFFER_SOURCES, BUFFER_DISTANCES, false).map(
      ({bounds, area, sources}) => [bounds, area, sources]
    )
  ).toEqual([
    [[-1, -1, 5, 5], 36, [0, 3]],
    [[3, -2, 9, 4], 36, [0, 1]],
    [[14, 1, 16, 3], 4, [2]],
    [[1, 1, 2, 2], 1, [0, 3]]
  ]);
  expect(
    bufferRectanglesOnCPU(BUFFER_SOURCES, BUFFER_DISTANCES, true).map(({bounds, area, sources}) => [
      bounds,
      area,
      sources
    ])
  ).toEqual([
    [[-1, -2, 9, 5], 62, [0, 1, 3]],
    [[14, 1, 16, 3], 4, [2]]
  ]);
});

it('places the right triangle erosion threshold at the inradius', () => {
  expect(triangleInradiusOnCPU([0, 0], [6, 0], [0, 8])).toBe(2);
});

it('checks distance shape, compact membership, capacity and aliasing at construction', () => {
  const {props, allocate} = makeFixture();
  const output = props.output;
  const membership = output.membership;
  expect(
    () =>
      new GPUBufferSurfaceWithMembership({
        ...props,
        distances: allocate('short', 'float32', 3)
      })
  ).toThrow(/^test-buffer distances.length must be an integer in \[4, 4\]/);
  expect(
    () =>
      new GPUBufferSurfaceWithMembership({
        ...props,
        distances: allocate('wrong-format', 'uint32', 4) as unknown as GraphDataView<'float32'>
      })
  ).toThrow(/^test-buffer distances .*float32/);
  expect(
    () =>
      new GPUBufferSurfaceWithMembership({
        ...props,
        distances: props.parameters
      })
  ).not.toThrow();
  expect(
    () =>
      new GPUBufferSurfaceWithMembership({
        ...props,
        dissolve: 1 as unknown as boolean
      })
  ).toThrow(/^test-buffer dissolve must be a boolean/);
  expect(
    () =>
      new GPUBufferSurfaceWithMembership({
        ...props,
        candidateCapacity: 0
      })
  ).toThrow(/^test-buffer candidateCapacity must be an integer in \[1,/);
  expect(
    () =>
      new GPUBufferSurfaceWithMembership({
        ...props,
        capacity: {...props.capacity, nodedSegments: 0}
      })
  ).toThrow(/^test-buffer capacity.nodedSegments must be an integer in \[1,/);
  expect(
    () =>
      new GPUBufferSurfaceWithMembership({
        ...props,
        output: {
          ...output,
          membership: {...membership, rightRows: allocate('short-pairs', 'uint32', 2)}
        }
      })
  ).toThrow(/^test-buffer output.membership.rightRows.length must be an integer in \[16, 16\]/);
  expect(
    () =>
      new GPUBufferSurfaceWithMembership({
        ...props,
        output: {
          ...output,
          membership: {
            ...membership,
            status: {
              ...membership.status,
              complete: allocate('vector-complete', 'uint32', 2)
            }
          }
        }
      })
  ).toThrow(/^test-buffer output.membership.status.complete.length must be an integer in \[1, 1\]/);
  expect(
    () =>
      new GPUBufferSurfaceWithMembership({
        ...props,
        output: {
          ...output,
          membership: {...membership, status: {...membership.status, complete: output.status.count}}
        }
      })
  ).toThrow(/test-buffer .*output.membership.status.complete/);
  expect(
    () =>
      new GPUBufferSurfaceWithMembership({
        ...props,
        output: {
          ...output,
          membership: {
            ...membership,
            status: {
              ...membership.status,
              invalidCount: allocate('invalid-count', 'uint32', 1)
            }
          }
        }
      } as GPUBufferSurfaceWithMembershipProps)
  ).toThrow(/^test-buffer output.membership.status.invalidCount has no writer/);
});

it('bounds the number of arrangements at construction', () => {
  const {props} = makeFixture(8);
  expect(() => new GPUBufferSurfaceWithMembership(props)).toThrow(
    /^test-buffer estimated command node count .*32768/
  );
});

it('captures per-frame views and declares feature buffers, dissolution and membership in order', () => {
  const {graph, props, allocate} = makeFixture();
  const originalMembership = props.output.membership;
  const spatialContext: {coordinateSpace: 'planar'; metric: 'native' | 'none'} = {
    coordinateSpace: 'planar',
    metric: 'native'
  };
  props.spatialContext = spatialContext;
  const contributor = new GPUBufferSurfaceWithMembership(props);
  spatialContext.metric = 'none';
  props.distances = undefined;
  props.dissolve = false;
  props.output.membership = {
    ...originalMembership,
    leftRows: allocate('replacement-pairs', 'uint32', 16)
  };
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(contributor.output.membership.leftRows).toBe(originalMembership.leftRows);
  const identifiers = nodes.map(node => node.id);
  const ordered = [
    'test-buffer-feature-0-slice',
    'test-buffer-feature-0-append-plan',
    'test-buffer-feature-3-advance-prefix',
    'test-buffer-pad-offsets',
    'test-buffer-dissolve-publish',
    'test-buffer-membership-whole-feature-prefix',
    'test-buffer-membership-publish-pairs'
  ].map(name => identifiers.indexOf(name));
  expect(ordered.every(index => index >= 0)).toBe(true);
  expect(ordered).toEqual([...ordered].sort((first, second) => first - second));
  const sourceNodes = nodes.filter(node =>
    [
      'test-buffer-feature-0-slice',
      'test-buffer-feature-0-raw-layout',
      'test-buffer-feature-0-stroke-collapse',
      'test-buffer-feature-0-append-offsets',
      'test-buffer-membership-whole-feature-prefix'
    ].includes(node.id)
  );
  const kernels = getGPUCommandNodeKernelSources(sourceNodes);
  expect(kernels).toHaveLength(5);
  for (const kernel of kernels) expect(() => new WgslReflect(kernel.source)).not.toThrow();
  const sources = kernels.map(kernel => kernel.source);
  for (const snippet of [
    'distances[distancesOffset + sourceRow]',
    'if (index >= 3u * liveRingCount)',
    'let radius = abs(distance) / extentScale;',
    'return radius >= twiceArea / perimeter;',
    'if (!shrinks || !hasEmptyConvexInset(begin, end, origin, extent, distance, isShell))',
    'vertexBase + sourceRings',
    'var omittedFeature = firstTruncated'
  ])
    expect(
      sources.some(source => source.includes(snippet)),
      snippet
    ).toBe(true);
});

it('refuses duplicate physical join inputs before declaring scratch and permits a same-ID retry', () => {
  const {graph, props} = makeFixture();
  const geometry = props.geometry;
  if (geometry.kind !== 'polygons') throw new Error('Expected polygon fixture');
  const offsets = createInputBuffer(graph.device, Uint32Array.of(0, 1, 2, 3, 4));
  try {
    const featureOffsets = importGraphBuffer(graph, 'shared-offsets', offsets, 'uint32');
    const duplicateOffsets = importGraphBuffer(graph, 'duplicate-offsets', offsets, 'uint32');
    const invalid = new GPUBufferSurfaceWithMembership({
      ...props,
      geometry: {...geometry, featureOffsets, polygonOffsets: duplicateOffsets}
    });
    const allocateScratch = vi.spyOn(graph, 'createTransientBuffer');
    try {
      expect(() => invalid.getCommandNodes(graph)).toThrow(
        /test-buffer-membership .*physical buffer must be imported once/
      );
      expect(allocateScratch).not.toHaveBeenCalled();
    } finally {
      allocateScratch.mockRestore();
    }
    const corrected = new GPUBufferSurfaceWithMembership({
      ...props,
      geometry: {...geometry, featureOffsets, polygonOffsets: featureOffsets}
    });
    expect(corrected.getCommandNodes(graph).length).toBeGreaterThan(0);
  } finally {
    offsets.destroy();
  }
});
