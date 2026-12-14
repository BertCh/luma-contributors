// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {Buffer, type VertexFormat} from '@luma.gl/core';
import {describe, expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  TRIANGLE_PLANE_PREDICATES_WGSL,
  TRIANGLE_SURFACE_BOUNDS_WGSL,
  TRIANGLE_SURFACE_WGSL
} from '../../../src/raster-analysis/voxelization/voxelization-mesh-wgsl';
import {
  FOOTPRINT_COVERAGE_WGSL,
  FOOTPRINT_ROW_WGSL
} from '../../../src/raster-analysis/voxelization/voxelization-footprint-wgsl';
import {VOXEL_GRID_COMPARISON_WGSL} from '../../../src/raster-analysis/voxelization/voxelization-predicates-wgsl';
import {
  GPUVolumeVoxelization,
  getGPUVolumeVoxelizationParameterValues,
  GPU_VOLUME_VOXELIZATION_MAXIMUM_CANDIDATES,
  GPU_VOLUME_VOXELIZATION_MAXIMUM_CROSSINGS,
  GPU_VOLUME_VOXELIZATION_MAXIMUM_FEATURES,
  GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS,
  type GPUVolumeVoxelizationProps,
  type GPUVolumeVoxelizationExtrudedPolygons,
  type GPUVolumeVoxelizationTriangleMesh
} from '../../../src/raster-analysis/voxelization/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  BOUNDARY_POINTS,
  CORNER_TRIANGLE,
  countPointsOnCPU,
  createBoxMesh,
  EXTRUSIONS,
  FACE_TRIANGLE,
  isInsideExtrusionsOnCPU,
  isInsideMeshOnCPU,
  mapVolumeOnCPU,
  MAXIMUM_FINITE_F32,
  NARROW_FOOTPRINT,
  NARROW_SURFACE_TRIANGLE,
  overlapsVoxelOnCPU,
  packOccupancyOnCPU,
  SEPARATED_TRIANGLE,
  SLOPED_TETRAHEDRON,
  TANGENT_TETRAHEDRON,
  THIN_TRIANGLE,
  WRAPPING_FOOTPRINT_POLYGONS
} from './voxelization-oracle';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = <Format extends VertexFormat>(id: string, format: Format, length: number) =>
    createTransientView(graph, id, format, length);
  const grid = {
    dimensions: [3, 3, 3] as [number, number, number],
    parameters: view('parameters', 'float32', 4)
  };
  const mesh: GPUVolumeVoxelizationTriangleMesh = {
    kind: 'mesh',
    mode: 'surface',
    positions: view('mesh-positions', 'float32x3', 3),
    candidateCapacity: 64
  };
  const polygon: GPUVolumeVoxelizationExtrudedPolygons = {
    kind: 'extruded-polygons',
    positions: view('polygon-positions', 'float32x2', 8),
    featureOffsets: view('feature-offsets', 'uint32', 2),
    polygonOffsets: view('polygon-offsets', 'uint32', 2),
    ringOffsets: view('ring-offsets', 'uint32', 3),
    heightRanges: view('height-ranges', 'float32x2', 1),
    crossingCapacity: 32
  };
  const props: GPUVolumeVoxelizationProps = {
    grid,
    input: {kind: 'points', positions: view('point-positions', 'float32x3', 3)},
    output: {
      occupancy: view('occupancy', 'uint32', 1),
      density: view('density', 'uint32', 27),
      status: {
        invalidCount: view('invalid-count', 'uint32', 1),
        candidateOverflow: view('candidate-overflow', 'uint32', 1),
        complete: view('complete', 'uint32', 1)
      }
    }
  };
  return {device, graph, props, grid, view, mesh, polygon};
}

describe('volume voxelization CPU oracles', () => {
  it('matches a box shell and solid, including shared-edge rays and a grid clipped above the base', () => {
    const {triangles} = createBoxMesh(1.25, 4.75);
    const surface = mapVolumeOnCPU([6, 6, 6], minimum =>
      Number(triangles.some(triangle => overlapsVoxelOnCPU(triangle, minimum)))
    );
    const solid = mapVolumeOnCPU([6, 6, 6], (_, center) =>
      Number(isInsideMeshOnCPU(triangles, center))
    );
    expect(surface.filter(Boolean)).toHaveLength(56);
    expect(solid.filter(Boolean)).toHaveLength(64);
    expect(surface[2 + 6 * (2 + 6 * 2)]).toBe(0);
    expect(solid[2 + 6 * (2 + 6 * 2)]).toBe(1);
    expect(isInsideMeshOnCPU(triangles, [2.5, 2.5, 4.75])).toBe(false);
  });

  it('includes both sides of an exact face touch and excludes the empty corner of the triangle AABB', () => {
    const density = mapVolumeOnCPU([3, 3, 3], minimum =>
      Number(overlapsVoxelOnCPU(FACE_TRIANGLE, minimum))
    );
    expect(density.filter(Boolean)).toHaveLength(16);
    expect(density.slice(0, 3)).toEqual([1, 1, 0]);
    expect(density.slice(24, 27)).toEqual([0, 0, 0]);
  });

  it('includes exact corner contact and excludes a parallel triangle just outside the voxel', () => {
    // The first triangle lies in x + y + z = 0 and contains the origin.
    const separated = CORNER_TRIANGLE.map(([x, y, z]) => [
      x - 0.125,
      y,
      z
    ]) as unknown as typeof CORNER_TRIANGLE;
    expect(overlapsVoxelOnCPU(CORNER_TRIANGLE, [0, 0, 0])).toBe(true);
    expect(overlapsVoxelOnCPU(separated, [0, 0, 0])).toBe(false);
  });

  it('interprets surface bounds and plane signs without rounding away a translated triangle', () => {
    const shader = `${VOXEL_GRID_COMPARISON_WGSL}
${TRIANGLE_PLANE_PREDICATES_WGSL}
${TRIANGLE_SURFACE_BOUNDS_WGSL}
${TRIANGLE_SURFACE_WGSL}
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read_write> results: array<i32>;
@compute @workgroup_size(1) fn surface(@builtin(global_invocation_id) invocation: vec3u) {
  let start = invocation.x * 13u;
  let first = vec3f(inputs[start], inputs[start + 1u], inputs[start + 2u]);
  let second = vec3f(inputs[start + 3u], inputs[start + 4u], inputs[start + 5u]);
  let third = vec3f(inputs[start + 6u], inputs[start + 7u], inputs[start + 8u]);
  let origin = vec3f(inputs[start + 9u], inputs[start + 10u], inputs[start + 11u]);
  let size = inputs[start + 12u];
  let triangle = Triangle(first, second, third);
  let unitGrid = isUnitGrid(origin, size);
  let normals = getSurfaceNormalSigns(triangle, unitGrid);
  let span = getSurfaceAxisBounds(vec3f(first.x, second.x, third.x), origin.x, size, 2u);
  let output = 5u * invocation.x;
  results[output] = span.x;
  results[output + 1u] = normals.z;
  results[output + 2u] = orientSurfacePlane(triangle, origin, size, vec3f(1.0, 0.0, 0.0), unitGrid);
  results[output + 3u] = orientSurfacePlane(triangle, origin, size, vec3f(1.0, 0.0, 1.0), unitGrid);
  results[output + 4u] = span.y;
}`;
    const interpreter = new WgslExec(new WgslParser().parse(shader));
    const inputs = new Float32Array([
      ...NARROW_SURFACE_TRIANGLE.flat(),
      -1,
      0,
      0,
      1,
      ...CORNER_TRIANGLE.flat(),
      -1,
      0,
      0,
      1,
      ...CORNER_TRIANGLE.flat(),
      0,
      0,
      0,
      0.75,
      ...NARROW_SURFACE_TRIANGLE.flat(),
      0,
      0,
      0,
      1
    ]);
    const results = new Int32Array(20);
    interpreter.dispatchWorkgroups('surface', [4, 1, 1], {0: {0: inputs, 1: results}});
    expect([...results.slice(0, 5)]).toEqual([0, 1, 1, -1, 1]);
    expect([...results.slice(5, 10)]).toEqual([0, 1, 0, -1, 1]);
    expect([...results.slice(10, 15)]).toEqual([0, 1, -1, -1, 1]);
    expect([...results.slice(15, 20)]).toEqual([0, 1, 1, -1, 0]);
  });

  it('interprets footprint refinement and preserves both sides of translated row centers', () => {
    const shader = `${VOXEL_GRID_COMPARISON_WGSL}
const HEIGHT: u32 = 1u;
const positionsOffset: u32 = 0u;
const polygonOffsetsOffset: u32 = 0u;
const ringOffsetsOffset: u32 = 0u;
${FOOTPRINT_ROW_WGSL}
${FOOTPRINT_COVERAGE_WGSL}
@group(0) @binding(0) var<storage, read> positions: array<f32>;
@group(0) @binding(1) var<storage, read> polygonOffsets: array<u32>;
@group(0) @binding(2) var<storage, read> ringOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;
@compute @workgroup_size(1) fn footprint() {
  let gap = positions[2u];
  result[0] = select(0u, 1u, coversFootprintCenter(0u, 1u, vec2f(-0.5, 0.0), 1.0, vec2f(0.5)));
  result[1] = select(0u, 1u, coversFootprintCenter(0u, 1u, vec2f(-0.5, 0.0), 1.0, vec2f(1.5, 0.5)));
  result[2] = u32(ceil(preserveFootprintRow(-gap, 0.5, -0.5, 1.0) - 0.5));
  result[3] = u32(ceil(preserveFootprintRow(gap, 0.5, -0.5, 1.0) - 0.5));
}`;
    const interpreter = new WgslExec(new WgslParser().parse(shader));
    const result = new Uint32Array(4);
    interpreter.dispatchWorkgroups('footprint', [1, 1, 1], {
      0: {
        0: new Float32Array(NARROW_FOOTPRINT.flat()),
        1: Uint32Array.of(0, 1),
        2: Uint32Array.of(0, 4),
        3: result
      }
    });
    expect([...result]).toEqual([1, 0, 0, 1]);
  });

  it('keeps holes empty and unites height intervals where features overlap', () => {
    const density = mapVolumeOnCPU([6, 6, 4], (_, center) =>
      Number(isInsideExtrusionsOnCPU(EXTRUSIONS, center))
    );
    expect(density.filter(Boolean)).toHaveLength(26);
    expect(density[2 + 6 * 2]).toBe(0);
    expect(density[1 + 6 * (1 + 6 * 3)]).toBe(1);
    expect(density[4 + 6 * (4 + 6 * 2)]).toBe(0);
  });

  it('distinguishes a sloped roof crossing, a tangential apex and separated or thin triangles', () => {
    const center = [0.5, 0.5, 0.5] as const;
    expect(isInsideMeshOnCPU(SLOPED_TETRAHEDRON, center)).toBe(true);
    expect(isInsideMeshOnCPU(TANGENT_TETRAHEDRON, center)).toBe(false);
    expect(overlapsVoxelOnCPU(THIN_TRIANGLE, [0, 0, 0])).toBe(true);
    expect(overlapsVoxelOnCPU(SEPARATED_TRIANGLE, [0, 0, 0])).toBe(false);
    expect(
      countPointsOnCPU(
        [
          [-(2 ** -26), 0, 0],
          [0, 0, 0],
          [2 ** -26, 0, 0]
        ],
        [2, 1, 1],
        [-1, 0, 0],
        1
      )
    ).toEqual([1, 2]);
    expect(Math.fround(0.5 + 2 ** -26)).toBe(0.5);
    expect(Math.fround(1 - 2 ** -26)).toBe(1);
  });

  it('interprets the integer fallback for translated planes and cancellation at float32 extremes', () => {
    const shader = `${VOXEL_GRID_COMPARISON_WGSL}
${TRIANGLE_PLANE_PREDICATES_WGSL}
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read_write> signs: array<i32>;
@compute @workgroup_size(1) fn grid(@builtin(global_invocation_id) invocation: vec3u) {
  let start = invocation.x * 4u;
  signs[invocation.x] = compareVoxelPlane(inputs[start], inputs[start + 1u], inputs[start + 2u], inputs[start + 3u]);
}
@compute @workgroup_size(1) fn plane(@builtin(global_invocation_id) invocation: vec3u) {
  let start = invocation.x * 12u;
  let first = vec3f(inputs[start], inputs[start + 1u], inputs[start + 2u]);
  let second = vec3f(inputs[start + 3u], inputs[start + 4u], inputs[start + 5u]);
  let third = vec3f(inputs[start + 6u], inputs[start + 7u], inputs[start + 8u]);
  let point = vec3f(inputs[start + 9u], inputs[start + 10u], inputs[start + 11u]);
  signs[invocation.x] = orientVoxelPlane(Triangle(first, second, third), point);
}`;
    const interpreter = new WgslExec(new WgslParser().parse(shader));
    const gap = 2 ** -26;
    const maximum = MAXIMUM_FINITE_F32;
    const gridInputs = new Float32Array([
      -gap,
      -1,
      1,
      1,
      gap,
      -0.5,
      1,
      0.5,
      0,
      -0.5,
      1,
      0.5,
      maximum,
      -maximum,
      maximum,
      2,
      maximum,
      -maximum,
      maximum,
      1,
      -maximum,
      maximum,
      maximum,
      -2,
      -(2 ** -149),
      0,
      1,
      0
    ]);
    const gridSigns = new Int32Array(7);
    interpreter.dispatchWorkgroups('grid', [gridSigns.length, 1, 1], {
      0: {0: gridInputs, 1: gridSigns}
    });
    expect([...gridSigns]).toEqual([-1, 1, 0, 0, 1, 0, -1]);

    const planeInputs = new Float32Array([
      ...SLOPED_TETRAHEDRON[0].flat(),
      0.5,
      0.5,
      0.5,
      ...SEPARATED_TRIANGLE.flat(),
      0,
      1,
      0,
      ...SEPARATED_TRIANGLE.flat(),
      0,
      3,
      0
    ]);
    const planeSigns = new Int32Array(3);
    interpreter.dispatchWorkgroups('plane', [planeSigns.length, 1, 1], {
      0: {0: planeInputs, 1: planeSigns}
    });
    expect([...planeSigns]).toEqual([1, -1, 0]);
  });

  it('uses half-open point bins and packs bit 31 and the following word correctly', () => {
    const density = countPointsOnCPU(BOUNDARY_POINTS, [3, 3, 2], [10, -2, 4], 1);
    expect(density[0]).toBe(2);
    expect(density[1]).toBe(2);
    expect(density[17]).toBe(1);
    expect(density.reduce((sum, count) => sum + count, 0)).toBe(5);
    expect(packOccupancyOnCPU([...Array(31).fill(0), 1, 1])).toEqual([0x80000000, 1]);
  });
});

describe('GPUVolumeVoxelization construction', () => {
  it('validates packed parameters, planar context, grid and caller-owned outputs', () => {
    const {device, graph, props, view} = createFixture();
    try {
      const first = {...props, id: 'voxel-check'};
      const make = (overrides: Partial<GPUVolumeVoxelizationProps>) => () =>
        new GPUVolumeVoxelization({...first, ...overrides});
      expect(make({grid: {...props.grid, dimensions: [0, 3, 3]}})).toThrow(
        /^voxel-check grid.dimensions\[0\].*\[1, 8192\]/
      );
      expect(make({grid: {...props.grid, dimensions: [8193, 1, 1]}})).toThrow(
        /^voxel-check grid.dimensions\[0\].*\[1, 8192\]/
      );
      expect(make({grid: {...props.grid, dimensions: [512, 512, 32]}})).toThrow(
        /^voxel-check grid volume bytes.*33554432/
      );
      expect(
        make({grid: {...props.grid, parameters: view('short-parameters', 'float32', 3)}})
      ).toThrow(/^voxel-check grid.parameters must have 4 rows/);
      expect(
        make({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}})
      ).toThrow(/^voxel-check does not support longitude-latitude coordinates/);
      expect(
        make({output: {...props.output, occupancy: view('large-occupancy', 'uint32', 2)}})
      ).toThrow(/^voxel-check output.occupancy must have 1 rows/);
      expect(
        make({output: {...props.output, density: view('short-density', 'uint32', 26)}})
      ).toThrow(/^voxel-check output.density must have 27 rows/);
      expect(
        make({
          output: {
            ...props.output,
            status: {...props.output.status, complete: view('wide-complete', 'uint32', 2)}
          }
        })
      ).toThrow(/^voxel-check output.status.complete must have 1 rows/);
      const unsupported = {
        ...props.output.status,
        overflow: view('unsupported-status', 'uint32', 1)
      };
      expect(make({output: {...props.output, status: unsupported}})).toThrow(
        /^voxel-check output.status.overflow has no writer/
      );
      expect(
        make({
          output: {
            ...props.output,
            status: {...props.output.status, complete: props.output.occupancy}
          }
        })
      ).toThrow(/^voxel-check.*output.occupancy.*output.status.complete/);
      const aliased = {
        kind: 'points',
        positions: graph.createDataView(props.output.density.buffer, {
          format: 'float32x3',
          length: 3
        })
      } as const;
      expect(make({input: aliased})).toThrow(/^voxel-check.*output.density.*input.positions/);
    } finally {
      device.destroy();
    }
  });

  it('validates geometry views and route budgets', () => {
    const {device, props, view, mesh, polygon} = createFixture();
    try {
      const make = (input: GPUVolumeVoxelizationProps['input']) => () =>
        new GPUVolumeVoxelization({...props, input});
      expect(
        make({
          kind: 'points',
          positions: view(
            'wrong-point-format',
            'float32x2',
            3
          ) as unknown as GraphDataView<'float32x3'>
        })
      ).toThrow(/^volume-voxelization input.positions.*packed.*float32x3/);
      expect(
        make({
          kind: 'points',
          positions: view(
            'huge-point-input',
            'float32x3',
            GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS + 1
          )
        })
      ).toThrow(/^volume-voxelization input.positions.length.*1048576/);
      expect(make({...mesh, positions: view('partial-triangle', 'float32x3', 2)})).toThrow(
        /^volume-voxelization input.positions.*multiple of 3/
      );
      expect(
        make({...mesh, candidateCapacity: GPU_VOLUME_VOXELIZATION_MAXIMUM_CANDIDATES + 1})
      ).toThrow(/^volume-voxelization input.candidateCapacity.*\[0, 33554432\]/);
      expect(
        make({...polygon, crossingCapacity: GPU_VOLUME_VOXELIZATION_MAXIMUM_CROSSINGS + 1})
      ).toThrow(/^volume-voxelization input.crossingCapacity.*\[2, 1048576\]/);
      expect(
        make({
          ...polygon,
          heightRanges: view(
            'too-many-features',
            'float32x2',
            GPU_VOLUME_VOXELIZATION_MAXIMUM_FEATURES + 1
          )
        })
      ).toThrow(/^volume-voxelization input.heightRanges.length.*\[1, 32\]/);
      expect(
        make({...polygon, featureOffsets: view('wrong-feature-offsets', 'uint32', 3)})
      ).toThrow(/^volume-voxelization input.featureOffsets must have 2 rows/);
      expect(make({...polygon, ringOffsets: view('short-ring-offsets', 'uint32', 1)})).toThrow(
        /^volume-voxelization input.ringOffsets.length.*2/
      );
      expect(() =>
        getGPUVolumeVoxelizationParameterValues({origin: [0, 0, Infinity], voxelSize: 1})
      ).toThrow(/^getGPUVolumeVoxelizationParameterValues origin\[2\]/);
      expect(() =>
        getGPUVolumeVoxelizationParameterValues({origin: [0, 0, 0], voxelSize: 0})
      ).toThrow(/^getGPUVolumeVoxelizationParameterValues voxelSize must be a finite number/);
      expect([
        ...getGPUVolumeVoxelizationParameterValues({origin: [1, -2, 3], voxelSize: 0.5})
      ]).toEqual([1, -2, 3, 0.5]);
    } finally {
      device.destroy();
    }
  });

  it('rejects missing ports, unsupported routes, and a point density buffer shared with occupancy', () => {
    const {device, graph, props, view, mesh, polygon} = createFixture();
    try {
      const shared = view('shared-volume', 'uint32', 128);
      const cases: [Partial<GPUVolumeVoxelizationProps>, RegExp][] = [
        [{grid: undefined}, /^volume-voxelization grid must be given/],
        [{output: undefined}, /^volume-voxelization output must be given/],
        [{input: undefined}, /^volume-voxelization input must be given/],
        [
          {grid: {...props.grid, dimensions: [] as unknown as typeof props.grid.dimensions}},
          /^volume-voxelization grid.dimensions must have exactly 3 axes/
        ],
        [
          {output: {...props.output, status: undefined as unknown as typeof props.output.status}},
          /^volume-voxelization output.status must be given/
        ],
        [
          {input: {...mesh, kind: 'unknown'} as unknown as typeof mesh},
          /^volume-voxelization input.kind/
        ],
        [
          {input: {...mesh, mode: 'unknown'} as unknown as typeof mesh},
          /^volume-voxelization input.mode/
        ],
        [
          {
            input: {
              ...mesh,
              positions: view('empty-vertices', 'float32x3', 0),
              indices: view('nonempty-indices', 'uint32x3', 1)
            }
          },
          /^volume-voxelization input.positions must contain at least 1 row/
        ],
        [
          {
            input: {
              ...mesh,
              indices: view(
                'too-many-indices',
                'uint32x3',
                GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS + 1
              )
            }
          },
          /^volume-voxelization input.indices.length.*1048576/
        ],
        [
          {input: {...polygon, positions: view('short-polygon', 'float32x2', 2)}},
          /^volume-voxelization input.positions.length.*\[3, 1048576\]/
        ],
        [
          {
            output: {
              ...props.output,
              occupancy: graph.createDataView(shared.buffer, {format: 'uint32', length: 1}),
              density: graph.createDataView(shared.buffer, {
                format: 'uint32',
                byteOffset: 256,
                length: 27
              })
            }
          },
          /^volume-voxelization output.occupancy must not share a buffer with read-only output.density/
        ]
      ];
      for (const [overrides, diagnostic] of cases) {
        expect(() => new GPUVolumeVoxelization({...props, ...overrides})).toThrow(diagnostic);
      }
      expect(() =>
        getGPUVolumeVoxelizationParameterValues({
          origin: [0, 0] as unknown as typeof props.grid.dimensions,
          voxelSize: 1
        })
      ).toThrow(/^getGPUVolumeVoxelizationParameterValues origin must have exactly 3 coordinates/);
    } finally {
      device.destroy();
    }
  });

  it('rejects duplicate imports of a writable buffer and accepts disjoint offsets under one handle', () => {
    const {device, graph, props} = createFixture();
    const physical = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
    try {
      const first = graph.importBuffer(
        {id: 'status-primary', byteLength: 512, usage: Buffer.STORAGE},
        physical
      );
      const duplicate = graph.importBuffer(
        {id: 'status-duplicate', byteLength: 512, usage: Buffer.STORAGE},
        physical
      );
      const invalidCount = graph.createDataView(first, {format: 'uint32', length: 1});
      const create = (handle: typeof first) =>
        new GPUVolumeVoxelization({
          ...props,
          output: {
            ...props.output,
            status: {
              ...props.output.status,
              invalidCount,
              complete: graph.createDataView(handle, {format: 'uint32', byteOffset: 256, length: 1})
            }
          }
        });
      expect(() => create(duplicate)).toThrow(
        /^volume-voxelization.*physical buffer.*one imported handle/
      );
      expect(() => create(first).getCommandNodes(graph)).not.toThrow();
    } finally {
      physical.destroy();
      device.destroy();
    }
  });

  it('guards large crossing prefixes before the rasterizer can emit', () => {
    const {device, graph, props, polygon, view} = createFixture();
    try {
      const height = 8192;
      const polygons = WRAPPING_FOOTPRINT_POLYGONS;
      const contributor = new GPUVolumeVoxelization({
        ...props,
        grid: {...props.grid, dimensions: [1, height, 1]},
        input: {
          ...polygon,
          crossingCapacity: 2,
          polygonOffsets: view('wrap-polygons', 'uint32', polygons + 1),
          ringOffsets: view('wrap-rings', 'uint32', polygons + 1),
          positions: view('wrap-positions', 'float32x2', polygons * 3)
        },
        output: {
          ...props.output,
          occupancy: view('wrap-occupancy', 'uint32', height / 32),
          density: view('wrap-density', 'uint32', height)
        }
      });
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const guard = nodes.findIndex(node => node.id.endsWith('-guard-footprint-crossings'));
      const mask = nodes.findIndex(node => node.id.endsWith('-mask-footprint'));
      const emit = nodes.findIndex(node => node.id.endsWith('-rasterize-emit'));
      expect(guard).toBeGreaterThanOrEqual(0);
      expect(mask).toBeGreaterThan(guard);
      expect(emit).toBeGreaterThan(mask);
      const parsed = getParsedKernelSources([nodes[guard], nodes[mask]]);
      expect(parsed.get(nodes[mask].id)).toContain('diagnostics[diagnosticsOffset + 1u] == 0u');
      expect(parsed.get(nodes[guard].id)).toContain('>= 16777216u');
      expect((polygons - 1) * height * 2).toBe(2 ** 32);
    } finally {
      device.destroy();
    }
  });

  it('snapshots topology, preserves caller destinations, and audits meshes, points and reused footprint kernels', () => {
    const {device, graph, props, grid, mesh, polygon, view} = createFixture();
    try {
      const destination = props.output.status.complete;
      const surface = new GPUVolumeVoxelization({...props, id: 'surface', input: mesh});
      const solid = new GPUVolumeVoxelization({
        ...props,
        id: 'solid',
        input: {...mesh, mode: 'solid', indices: view('triangles', 'uint32x3', 1)}
      });
      const extrusion = new GPUVolumeVoxelization({
        ...props,
        id: 'extrusion',
        input: {
          ...polygon,
          featureOffsets: view('two-features', 'uint32', 3),
          heightRanges: view('two-height-ranges', 'float32x2', 2)
        }
      });
      const points = new GPUVolumeVoxelization({...props, id: 'points'});
      grid.dimensions[0] = 23;
      mesh.candidateCapacity = 0;
      props.output.status.complete = view('changed-complete', 'uint32', 1);

      const nodesByRoute = [surface, solid, extrusion, points].map(contributor => {
        const nodes = contributor.getCommandNodes(graph);
        expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
        expect(contributor.cellCount).toBe(27);
        const status = nodes.find(node => node.id.endsWith('-publish-status'));
        expect(status?.resources?.some(use => 'buffer' in use && use.buffer === destination)).toBe(
          true
        );
        return nodes;
      });
      const kernels = getParsedKernelSources(nodesByRoute.flat());
      expect(kernels.get('surface-visit-candidates')).toMatch(
        /triangleOverlapsVoxel[\s\S]*atomicOr|atomicOr[\s\S]*triangleOverlapsVoxel/
      );
      expect(kernels.get('solid-visit-candidates')).toContain('atomicXor');
      const rangeKernels = kernels.configurations.filter(kernel =>
        kernel.id.includes('prepare-feature-ranges')
      );
      expect(rangeKernels.map(kernel => kernel.id)).toEqual(['extrusion-prepare-feature-ranges']);
      expect(rangeKernels[0].constants).toMatchObject({INVOCATION_COUNT: 2});
      expect(kernels.get('extrusion-feature-0-mask-footprint')).toContain(
        'const rangesOffset: u32 = 0u;'
      );
      expect(kernels.get('extrusion-feature-1-mask-footprint')).toContain(
        'const rangesOffset: u32 = 6u;'
      );
      expect(kernels.get('extrusion-feature-1-refine-footprint')).toContain(
        'coversFootprintCenter'
      );
      expect(kernels.get('extrusion-feature-1-rasterize-fill')).toContain('atomicMin');
      expect(kernels.get('extrusion-feature-1-rasterize-edges')).toMatch(
        /fn findFeature[\s\S]*?var high = 2u/
      );
      expect(kernels.constantsById.get('extrusion-feature-1-fill')).toMatchObject({FEATURE_ROW: 1});
      expect(kernels.get('points-count-points-select')).toContain('atomicAdd');
      expect(kernels.constantsById.get('surface-close-offsets')?.['CANDIDATE_CAPACITY']).toBe(64);
      for (const kernel of kernels.configurations) {
        expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
      }
    } finally {
      device.destroy();
    }
  });
});
