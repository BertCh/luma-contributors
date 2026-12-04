// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {GPUVoronoiDiagram} from '../../../src/gpu-spatial-analysis/delaunay-tessellation/gpu-voronoi-diagram';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  clipVoronoiReference,
  containsVoronoiReferencePoint,
  getVoronoiReferenceArea,
  type VoronoiPoint
} from './voronoi-polygon-reference';

function makeProps(graph: GPUCommandGraph) {
  const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
  return {
    id: 'bounded-cells',
    positions: createTransientView(graph, 'positions', 'float32x2', 4),
    triangles: createTransientView(graph, 'triangles', 'uint32x3', 2),
    triangleCount: scalar('triangle-count'),
    clipBounds: createTransientView(graph, 'bounds', 'float32x4', 1),
    output: {
      segments: createTransientView(graph, 'segments', 'float32x4', 6),
      siteIds: createTransientView(graph, 'edge-sites', 'uint32x2', 6),
      status: {
        count: scalar('edge-count'),
        requiredCount: scalar('edge-required'),
        overflow: scalar('edge-overflow')
      },
      polygons: {
        geometry: {
          kind: 'polygons' as const,
          positions: createTransientView(graph, 'vertices', 'float32x2', 32),
          featureOffsets: createTransientView(graph, 'feature-offsets', 'uint32', 5),
          polygonOffsets: createTransientView(graph, 'polygon-offsets', 'uint32', 5),
          ringOffsets: createTransientView(graph, 'ring-offsets', 'uint32', 5)
        },
        sourceFeatureRows: createTransientView(graph, 'site-rows', 'uint32', 4),
        status: {
          count: scalar('cell-count'),
          requiredCount: scalar('cell-required'),
          vertexCount: scalar('vertex-count'),
          requiredVertexCount: scalar('vertex-required'),
          overflow: scalar('cell-overflow'),
          complete: scalar('cell-complete')
        }
      }
    }
  };
}

it('the independent half-plane oracle pins source ownership, tangent exclusion and area', () => {
  const strips = clipVoronoiReference(
    [
      [2, 0],
      [-2, 0],
      [0, 0],
      [-0, 0]
    ],
    [-3, -1, 3, 1]
  );
  // Bisectors x = -1 and x = 1 make three equally sized rectangles in input row order.
  expect(Array.from(strips.keys())).toEqual([0, 1, 2]);
  expect(Array.from(strips.values(), getVoronoiReferenceArea)).toEqual([4, 4, 4]);
  const tangency = clipVoronoiReference(
    [
      [0, 0],
      [2, 0],
      [0, 2]
    ],
    [1, -1, 2, 0]
  );
  expect(Array.from(tangency.keys())).toEqual([1]);
  expect(getVoronoiReferenceArea(tangency.get(1)!)).toBe(1);
});

it('the affine oracle separates two thin cells despite a unit vertical displacement', () => {
  const width = 2 ** -30;
  const split = clipVoronoiReference(
    [
      [0, 0],
      [width, 0]
    ],
    [0, 1, width, 2]
  );
  expect(Array.from(split.keys())).toEqual([0, 1]);
  expect(Array.from(split.values(), getVoronoiReferenceArea)).toEqual([width / 2, width / 2]);
  const probes: VoronoiPoint[] = [
    [width / 4, 1.5],
    [(3 * width) / 4, 1.5]
  ];
  for (const [owner, point] of probes.entries()) {
    expect(
      Array.from(split)
        .filter(([, ring]) => containsVoronoiReferencePoint(ring, point, -width / 32))
        .map(([row]) => row)
    ).toEqual([owner]);
  }
});

it.each([
  {field: 'geometry', message: 'output.polygons.geometry must be a polygon geometry object'},
  {field: 'status', message: 'output.polygons.status must be a status object'}
] as const)('names a missing polygon $field object before snapshotting', ({field, message}) => {
  const device = createNullWebGPUDevice();
  try {
    const props = makeProps(new GPUCommandGraph(device));
    const {[field]: missing, ...partial} = props.output.polygons;
    expect(missing).toBeDefined();
    expect(
      () =>
        new GPUVoronoiDiagram({
          ...props,
          output: {...props.output, polygons: partial as typeof props.output.polygons}
        })
    ).toThrow(`bounded-cells ${message}`);
  } finally {
    device.destroy();
  }
});

it('validates polygon formats, capacities, status and aliases with named limits', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const {polygons} = props.output;
    const make = (replacement: Partial<typeof polygons>) =>
      new GPUVoronoiDiagram({
        ...props,
        output: {...props.output, polygons: {...polygons, ...replacement}}
      });
    expect(() =>
      make({geometry: {...polygons.geometry, kind: 'lines' as unknown as 'polygons'}})
    ).toThrow(/^bounded-cells output\.polygons\.geometry\.kind must be polygons/);
    expect(() =>
      make({
        geometry: {
          ...polygons.geometry,
          positions: createTransientView(
            graph,
            'wrong-format',
            'float32',
            32
          ) as unknown as typeof polygons.geometry.positions
        }
      })
    ).toThrow(/^bounded-cells output\.polygons\.geometry\.positions must be packed.*float32x2/);
    expect(() =>
      make({
        geometry: {
          ...polygons.geometry,
          ringOffsets: createTransientView(graph, 'short', 'uint32', 4)
        }
      })
    ).toThrow(
      /^bounded-cells output\.polygons\.geometry\.ringOffsets must contain sourceFeatureRows\.length \+ 1 rows \(5\)/
    );
    expect(() =>
      make({
        status: {...polygons.status, complete: polygons.geometry.ringOffsets}
      })
    ).toThrow(/^bounded-cells output\.polygons\.status\.complete must contain one uint32 row/);
    const {complete, ...incompleteStatus} = polygons.status;
    expect(() => make({status: incompleteStatus as typeof polygons.status})).toThrow(
      /^bounded-cells output\.polygons\.status\.complete is required/
    );
    const unsupportedStatus = {...polygons.status, approximation: complete};
    expect(() => make({status: unsupportedStatus})).toThrow(
      /^bounded-cells output\.polygons\.status\.approximation has no writer; supported fields/
    );
    expect(() =>
      make({
        status: {...polygons.status, complete: polygons.status.count}
      })
    ).toThrow(/^bounded-cells .*logical byte ranges must not overlap/);
    expect(() => make({status: {...polygons.status, complete: props.output.status.count}})).toThrow(
      /^bounded-cells .*logical byte ranges must not overlap/
    );
    expect(() => make({geometry: {...polygons.geometry, positions: props.positions}})).toThrow(
      /^bounded-cells outputs must not share buffers with inputs: output\.polygons\.geometry\.positions/
    );
    const sharedOffsets = createTransientView(graph, 'co-bound-offsets', 'uint32', 10);
    expect(() =>
      make({
        geometry: {
          ...polygons.geometry,
          featureOffsets: graph.createDataView(sharedOffsets.buffer, {format: 'uint32', length: 5}),
          polygonOffsets: graph.createDataView(sharedOffsets.buffer, {
            format: 'uint32',
            byteOffset: 20,
            length: 5
          })
        }
      })
    ).toThrow(/^bounded-cells .*aligned binding byte ranges must not overlap/);
  } finally {
    device.destroy();
  }
});

it('names each uint32 address bound for polygon input and output shapes', () => {
  const device = createNullWebGPUDevice();
  try {
    // Transient declarations carry logical byte sizes. No GPU buffers are allocated here.
    Object.defineProperty(device.limits, 'maxBufferSize', {value: 2 ** 35});
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const {polygons} = props.output;
    expect(
      () =>
        new GPUVoronoiDiagram({
          ...props,
          positions: createTransientView(graph, 'too-many-sites', 'float32x2', 32_000_000)
        })
    ).toThrow(
      /^bounded-cells positions rows with output\.polygons must be an integer in \[0, 31122951\]/
    );
    expect(
      () =>
        new GPUVoronoiDiagram({
          ...props,
          output: {
            ...props.output,
            polygons: {
              ...polygons,
              geometry: {
                ...polygons.geometry,
                positions: createTransientView(graph, 'too-many-vertices', 'float32x2', 0x80000000)
              }
            }
          }
        })
    ).toThrow(
      /^bounded-cells output\.polygons\.geometry\.positions rows must be an integer in \[0, 2147483647\]/
    );
    expect(
      () =>
        new GPUVoronoiDiagram({
          ...props,
          output: {
            ...props.output,
            polygons: {
              ...polygons,
              sourceFeatureRows: createTransientView(
                graph,
                'too-many-source-rows',
                'uint32',
                0xffffffff
              )
            }
          }
        })
    ).toThrow(
      /^bounded-cells output\.polygons\.sourceFeatureRows rows must be an integer in \[0, 4294967294\]/
    );
  } finally {
    device.destroy();
  }
});

it('refuses polygon scratch above the device binding limit before declaring nodes', () => {
  const device = createNullWebGPUDevice();
  try {
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 512});
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUVoronoiDiagram(makeProps(graph));
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^bounded-cells polygon vertex scratch needs 2208 bytes/
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

it('captures nested polygon destinations and reuses the existing undirected edge sort', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = makeProps(graph);
    const legacy = new GPUVoronoiDiagram({
      ...props,
      id: 'edges-only',
      output: {...props.output, polygons: undefined}
    }).getCommandNodes(graph);
    const positionsOut = props.output.polygons.geometry.positions;
    const contributor = new GPUVoronoiDiagram(props);
    props.output.polygons.geometry.positions = props.positions;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(
      nodes.slice(0, legacy.length).map(node => node.id.replace(/^bounded-cells/, 'edges-only'))
    ).toEqual(legacy.map(node => node.id));
    const link = getWGSLKernelNodeRecord(graph, 'bounded-cells-polygons-link-delaunay-neighbors');
    const classify = getWGSLKernelNodeRecord(graph, 'bounded-cells-classify-edges');
    const polygonEdges = link?.bindings.find(binding => binding.name === 'sortedEdges');
    const legacyEdges = classify?.bindings.find(binding => binding.name === 'sortedCandidates');
    expect(polygonEdges).toBeDefined();
    expect(legacyEdges).toBeDefined();
    expect(polygonEdges?.view).toBe(legacyEdges?.view);
    const publish = getWGSLKernelNodeRecord(graph, 'bounded-cells-polygons-publish-rings');
    const publishedPositions = publish?.bindings.find(binding => binding.name === 'positionsOut');
    expect(publishedPositions).toBeDefined();
    expect(publishedPositions?.view).toBe(positionsOut);

    const shaders = getParsedKernelSources(nodes.slice(legacy.length));
    const ring = shaders.get('bounded-cells-polygons-clip-cells');
    expect(ring).toContain('const MAXIMUM_NEIGHBOR_COUNT: u32 = 64u');
    expect(ring).toContain('vertexCounts[vertexCountsOffset + site] = ring.length + 1u');
    expect(shaders.get('bounded-cells-polygons-select-whole-ring-prefix')).toContain(
      'upperBoundVertexOffsets(0u, 4u, capacity.y)'
    );
    for (const {id, source} of shaders.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
  } finally {
    device.destroy();
  }
});

it('publishes offsets across the full allocation when feature capacity exceeds site count', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = makeProps(graph);
    const positions = createTransientView(graph, 'two-sites', 'float32x2', 2);
    new GPUVoronoiDiagram({...props, positions}).getCommandNodes(graph);
    const offsets = getWGSLKernelNodeRecord(graph, 'bounded-cells-polygons-publish-offsets');
    expect(offsets?.invocationCount).toBe(5);
  } finally {
    device.destroy();
  }
});
