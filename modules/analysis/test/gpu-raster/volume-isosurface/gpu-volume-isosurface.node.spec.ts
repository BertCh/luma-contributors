// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {IS_FINITE_VALUE_WGSL} from '../../../src/analysis-core/kernels/wgsl-common';
import {
  GPUVolumeIsosurface,
  type GPUVolumeIsosurfaceProps
} from '../../../src/raster-analysis/volume-isosurface/gpu-volume-isosurface';
import {VOLUME_ISOSURFACE_EXACT_WGSL} from '../../../src/raster-analysis/volume-isosurface/volume-isosurface-exact-wgsl';
import {
  VOLUME_ISOSURFACE_FIELD_WGSL,
  VOLUME_ISOSURFACE_TOPOLOGY_WGSL,
  VOLUME_ISOSURFACE_VERTEX_WGSL
} from '../../../src/raster-analysis/volume-isosurface/volume-isosurface-kernels';
import {
  getGPUVolumeIsosurfaceParameterValues,
  GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES
} from '../../../src/raster-analysis/volume-isosurface/volume-isosurface-parameters';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {installInterpreterFixes} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  countVolumeMeshEdges,
  getNineEdgeLevelResidual,
  makeSaddleVolume,
  makeSphereVolume,
  makeTorusVolume,
  traceVolumeIsosurface
} from './volume-isosurface-oracle';

const GRID = {nx: 2, ny: 2, nz: 2, origin: [0, 0, 0], spacing: [1, 1, 1]} as const;

function withFixture(
  run: (graph: GPUCommandGraph, props: GPUVolumeIsosurfaceProps) => void,
  grid: GPUVolumeIsosurfaceProps['grid'] = GRID
) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const sampleCount = grid.nx * grid.ny * grid.nz;
  const statusView = (name: string) => createTransientView(graph, name, 'uint32', 1);
  try {
    run(graph, {
      grid,
      values: createTransientView(graph, 'values', 'float32', sampleCount),
      validity: createTransientView(graph, 'validity', 'uint32', sampleCount),
      parameters: createTransientView(graph, 'parameters', 'float32', 7),
      output: {
        positions: createTransientView(graph, 'positions', 'float32x3', 8),
        normals: createTransientView(graph, 'normals', 'float32x3', 8),
        triangles: createTransientView(graph, 'triangles', 'uint32x3', 8),
        sourceCellRows: createTransientView(graph, 'source-cells', 'uint32', 8),
        status: {
          count: statusView('count'),
          requiredCount: statusView('required-count'),
          vertexCount: statusView('vertex-count'),
          requiredVertexCount: statusView('required-vertex-count'),
          overflow: statusView('overflow'),
          complete: statusView('complete')
        }
      }
    });
  } finally {
    device.destroy();
  }
}

it('reports named dimension, affine, isovalue, and coordinate bounds', () => {
  withFixture((_graph, props) => {
    const changedGrid = (
      changes: Partial<typeof GRID> | Partial<GPUVolumeIsosurfaceProps['grid']>
    ) => ({...props, grid: {...GRID, ...changes}});
    const check = (updated: GPUVolumeIsosurfaceProps, message: RegExp) =>
      expect(() => new GPUVolumeIsosurface(updated)).toThrow(message);
    check({...props, grid: undefined!}, /^gpu-volume-isosurface grid must be given/);
    check(changedGrid({origin: undefined!}), /^gpu-volume-isosurface grid\.origin must have three/);
    check(
      changedGrid({spacing: undefined!}),
      /^gpu-volume-isosurface grid\.spacing must have three/
    );
    for (const key of ['origin', 'spacing'] as const) {
      const malformed = 1 as unknown as GPUVolumeIsosurfaceProps['grid'][typeof key];
      check(
        changedGrid({[key]: malformed}),
        new RegExp(`^gpu-volume-isosurface grid[.]${key} must have three coordinates`)
      );
      expect(() => getGPUVolumeIsosurfaceParameterValues({...GRID, [key]: malformed})).toThrow(
        new RegExp(`^gpu-volume-isosurface grid[.]${key} must have three coordinates`)
      );
    }
    check(
      changedGrid({nx: 3, spacing: [2 ** 127, 1, 1]}),
      /^gpu-volume-isosurface grid[.]origin\[0\] and grid[.]spacing\[0\] must give finite/
    );
    check(changedGrid({nx: 1}), /^gpu-volume-isosurface grid\.nx must be an integer.*\[2,/);
    check(changedGrid({ny: 2.5}), /^gpu-volume-isosurface grid\.ny must be an integer.*\[2,/);
    check(changedGrid({nz: Infinity}), /^gpu-volume-isosurface grid\.nz must be an integer.*\[2,/);
    check(
      changedGrid({nx: GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES, ny: 2, nz: 2}),
      /^gpu-volume-isosurface grid\.nx \* grid\.ny \* grid\.nz must be at most 8388608/
    );
    check(changedGrid({origin: [0, NaN, 0]}), /^gpu-volume-isosurface grid\.origin\[1\].*finite/);
    check(
      changedGrid({spacing: [2 ** -127, 1, 1]}),
      /^gpu-volume-isosurface grid\.spacing\[0\].*finite/
    );
    check(
      changedGrid({origin: [0, 0, 2e38], spacing: [1, 1, 2e38]}),
      /^gpu-volume-isosurface grid\.origin\[2\] and grid\.spacing\[2\] must give finite/
    );
    check({...props, isovalue: 4e38}, /^gpu-volume-isosurface isovalue.*finite/);
    check(
      {...props, spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /^gpu-volume-isosurface does not support longitude-latitude coordinates/
    );
    expect(
      getGPUVolumeIsosurfaceParameterValues({...GRID, origin: [-4, 8, 12], spacing: [1, 2, 3]}, 0.5)
    ).toEqual(new Float32Array([-4, 8, 12, 1, 2, 3, 0.5]));
  });
});

it('reports malformed inputs, capacities, status and aliased outputs', () => {
  withFixture((graph, props) => {
    const {output} = props;
    const {status} = output;
    const check = (updated: GPUVolumeIsosurfaceProps, message: RegExp) =>
      expect(() => new GPUVolumeIsosurface(updated)).toThrow(message);
    check({...props, output: undefined!}, /^gpu-volume-isosurface output must be given/);
    check(
      {...props, output: {...output, status: undefined!}},
      /^gpu-volume-isosurface output\.status must provide all six status views/
    );
    const wrongFloat = status.count as unknown as GraphDataView<'float32'>;
    const wrongUnsigned = props.values as unknown as GraphDataView<'uint32'>;
    check({...props, values: wrongFloat}, /^gpu-volume-isosurface values must be packed.*float32/);
    check({...props, values: props.parameters!}, /^gpu-volume-isosurface values must have 8 rows/);
    check(
      {...props, validity: wrongUnsigned},
      /^gpu-volume-isosurface validity must be packed.*uint32/
    );
    check({...props, validity: status.count}, /^gpu-volume-isosurface validity must have 8 rows/);
    check(
      {...props, parameters: wrongFloat},
      /^gpu-volume-isosurface parameters must be packed.*float32/
    );
    check(
      {...props, parameters: props.values},
      /^gpu-volume-isosurface parameters must have 7 rows/
    );

    const checkOutput = (changes: Partial<typeof output>, message: RegExp) =>
      check({...props, output: {...output, ...changes}}, message);
    checkOutput(
      {positions: output.triangles as unknown as GraphDataView<'float32x3'>},
      /^gpu-volume-isosurface output\.positions must be packed.*float32x3/
    );
    checkOutput(
      {normals: output.triangles as unknown as GraphDataView<'float32x3'>},
      /^gpu-volume-isosurface output\.normals must be packed.*float32x3/
    );
    checkOutput(
      {triangles: output.positions as unknown as GraphDataView<'uint32x3'>},
      /^gpu-volume-isosurface output\.triangles must be packed.*uint32x3/
    );
    checkOutput(
      {sourceCellRows: wrongUnsigned},
      /^gpu-volume-isosurface output\.sourceCellRows must be packed.*uint32/
    );
    checkOutput(
      {positions: createTransientView(graph, 'oversized-pos', 'float32x3', 11_184_811)},
      /^gpu-volume-isosurface output\.positions\.length must be an integer in \[0, 11184810\]/
    );
    checkOutput(
      {triangles: createTransientView(graph, 'oversized-triangles', 'uint32x3', 11_184_811)},
      /^gpu-volume-isosurface output\.triangles\.length must be an integer in \[0, 11184810\]/
    );
    checkOutput(
      {normals: createTransientView(graph, 'short-normals', 'float32x3', 7)},
      /^gpu-volume-isosurface output\.normals must have 8 rows/
    );
    checkOutput(
      {sourceCellRows: status.count},
      /^gpu-volume-isosurface output\.sourceCellRows must have 8 rows/
    );
    checkOutput(
      {status: {...status, count: wrongUnsigned}},
      /^gpu-volume-isosurface output\.status\.count must be packed.*uint32/
    );
    checkOutput(
      {status: {...status, vertexCount: output.sourceCellRows}},
      /^gpu-volume-isosurface output\.status\.vertexCount must have 1 rows/
    );
    checkOutput(
      {status: {...status, complete: undefined!}},
      /^gpu-volume-isosurface output\.status\.complete must be one packed view/
    );
    const unsupportedStatus = {...status, converged: status.count};
    checkOutput(
      {status: unsupportedStatus},
      /^gpu-volume-isosurface output\.status\.converged must be one of/
    );
    for (const hiddenStatus of [
      Object.defineProperty({...status}, 'converged', {value: status.count}),
      Object.assign(Object.create({converged: status.count}), status)
    ]) {
      checkOutput(
        {status: hiddenStatus},
        /^gpu-volume-isosurface output\.status\.converged must be one of/
      );
    }
    checkOutput(
      {sourceCellRows: props.validity},
      /^gpu-volume-isosurface outputs must not share buffers with inputs: output\.sourceCellRows conflicts with validity/
    );
    checkOutput(
      {normals: output.positions},
      /^gpu-volume-isosurface .*output\.(?:positions|normals).*output\.(?:normals|positions).*logical/
    );
    checkOutput(
      {status: {...status, complete: status.vertexCount}},
      /^gpu-volume-isosurface .*output\.status\..*output\.status\..*logical/
    );
    checkOutput(
      {
        status: {
          ...status,
          count: graph.createDataView(status.complete.buffer, {format: 'uint32', length: 1})
        }
      },
      /^gpu-volume-isosurface .*output\.status\..*output\.status\..*logical/
    );
  });
});

it('declares bounded WGSL, snapshots nested ports, and counts with zero geometry capacity', () => {
  withFixture((graph, props) => {
    const {output} = props;
    const contributor = new GPUVolumeIsosurface(props);
    props.grid = {...GRID, nx: 99};
    props.validity = undefined;
    output.status.complete = output.status.overflow;
    output.triangles = createTransientView(graph, 'zero-triangles', 'uint32x3', 0);

    const nodes = contributor.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    expect(sources.constantsById.get('gpu-volume-isosurface-count')).toMatchObject({
      VOLUME_COLUMNS: 2,
      EDGE_SLOT_COUNT: 24
    });
    expect(sources.get('gpu-volume-isosurface-count')).toContain('validity[validityOffset');
    expect(sources.get('gpu-volume-isosurface-triangles')).toContain('atomicMin');
    expect(sources.get('gpu-volume-isosurface-triangle-status')).toContain('firstDropped');
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  });

  withFixture((graph, props) => {
    const {output} = props;
    const emptyVertices = createTransientView(graph, 'empty-vertices', 'float32x3', 0);
    const contributor = new GPUVolumeIsosurface({
      ...props,
      parameters: undefined,
      validity: undefined,
      output: {
        ...output,
        positions: emptyVertices,
        normals: emptyVertices,
        triangles: createTransientView(graph, 'empty-triangles', 'uint32x3', 0),
        sourceCellRows: createTransientView(graph, 'empty-sources', 'uint32', 0)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    expect(sources.has('gpu-volume-isosurface-triangles')).toBe(false);
    expect(sources.has('gpu-volume-isosurface-vertices')).toBe(false);
    expect(sources.get('gpu-volume-isosurface-triangle-status')).toContain('let kept = 0u;');
  });
});

it('bounds the hierarchical scan node estimate at the maximum supported sample count', () => {
  withFixture(
    (graph, props) => {
      const contributor = new GPUVolumeIsosurface(props);
      expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
        contributor.estimatedCommandNodeCount
      );
    },
    {...GRID, nx: 256, ny: 256, nz: 128}
  );
});

it('interpolates a single negative corner with positive-field winding in world coordinates', () => {
  const result = traceVolumeIsosurface({
    grid: {...GRID, origin: [10, 20, 30], spacing: [2, 4, 8]},
    isovalue: 0.5,
    values: new Float32Array([-1.5, 6.5, 6.5, 6.5, 6.5, 6.5, 6.5, 6.5])
  });
  expect(result.positions).toEqual([
    [10.5, 20, 30],
    [10, 21, 30],
    [10, 20, 32]
  ]);
  expect(result.triangles).toEqual([[0, 1, 2]]);
  expect(result.sourceCellRows).toEqual([0]);
});

it('follows both bilinear saddle decisions on the connecting face', () => {
  const first = traceVolumeIsosurface(makeSaddleVolume([-3, 1, -2, 1]));
  const second = traceVolumeIsosurface(makeSaddleVolume([-1, 3, -1, 2]));
  const faceSegments = ({positions, triangles}: typeof first) =>
    countVolumeMeshEdges(triangles).filter(edge =>
      edge.vertices.every(vertex => positions[vertex][0] === 1)
    );
  const firstFace = faceSegments(first);
  const secondFace = faceSegments(second);
  expect(firstFace).toHaveLength(2);
  expect(secondFace).toHaveLength(2);
  for (const edge of [...firstFace, ...secondFace]) {
    expect(edge.count).toBe(2);
    expect(edge.direction).toBe(0);
  }
  const points = (mesh: typeof first, edge: (typeof firstFace)[number]) =>
    edge.vertices.map(index => mesh.positions[index]);
  // Connect around the weaker corner at (1,1,0) in the first field and at (1,0,0) in the second.
  expect(
    firstFace.some(
      edge =>
        points(first, edge).some(point => point[2] === 0 && point[1] === 0.75) &&
        points(first, edge).some(point => point[1] === 1 && point[2] === 1 / 3)
    )
  ).toBe(true);
  expect(
    secondFace.some(
      edge =>
        points(second, edge).some(point => point[2] === 0 && point[1] === 0.25) &&
        points(second, edge).some(point => point[1] === 0 && point[2] === 1 / 3)
    )
  ).toBe(true);
});

it('builds closed sphere and genus-one torus meshes with shared indices', () => {
  for (const [fixture, expectedEuler] of [
    [makeSphereVolume(), 2],
    [makeTorusVolume(), 0]
  ] as const) {
    const {positions, triangles, edgeVertices} = traceVolumeIsosurface(fixture);
    const edges = countVolumeMeshEdges(triangles);
    expect(triangles.length).toBeGreaterThan(100);
    expect(edges.every(edge => edge.count === 2 && edge.direction === 0)).toBe(true);
    expect(positions.length - edges.length + triangles.length).toBe(expectedEuler);
    for (const {lower, fraction, axis} of edgeVertices) {
      const {nx, ny} = fixture.grid;
      const first = lower[0] + nx * (lower[1] + ny * lower[2]);
      const second = first + [1, nx, nx * ny][axis];
      expect(
        Math.abs(
          fixture.values[first] +
            fraction * (fixture.values[second] - fixture.values[first]) -
            fixture.isovalue
        )
      ).toBeLessThan(1e-12);
      expect(fraction).toBeGreaterThan(0);
      expect(fraction).toBeLessThan(1);
    }
  }
});

it('places the private nine-edge fan vertex at the trilinear level', () => {
  const mesh = traceVolumeIsosurface({
    grid: GRID,
    values: new Float32Array([-1, -1, 1, -1, 1, -1, -1, 1]),
    isovalue: 0
  });
  expect(mesh.edgeVertices).toHaveLength(9);
  expect(mesh.positions).toHaveLength(10);
  const point = mesh.positions[9];
  expect(Math.abs(getNineEdgeLevelResidual(point))).toBeLessThan(1e-12);
  // On this bracket y=1-x and z=11x/7. The level is 7-50x+102x²-66x³=0.
  const [horizontal, vertical, depth] = point;
  expect(horizontal).toBeCloseTo(0.23705031066698112, 12);
  expect(vertical).toBeCloseTo(1 - horizontal, 12);
  expect(depth).toBeCloseTo((11 * horizontal) / 7, 12);
  expect(mesh.triangles).toHaveLength(9);
  expect(mesh.triangles.every(triangle => triangle[0] === 9)).toBe(true);
});

it('bounds every cube case and balances interior winding on simple vertex fans', () => {
  for (let mask = 0; mask < 256; mask++) {
    const values = Float32Array.from({length: 8}, (_, corner) => (mask & (1 << corner) ? -1 : 1));
    const mesh = traceVolumeIsosurface({grid: GRID, values, isovalue: 0});
    expect(mesh.edgeVertices.length).toBeLessThanOrEqual(12);
    expect(mesh.triangles.length).toBeLessThanOrEqual(12);
    expect(mesh.positions.length - mesh.edgeVertices.length).toBeLessThanOrEqual(3);
    for (const edge of countVolumeMeshEdges(mesh.triangles)) {
      expect(edge.count === 1 || (edge.count === 2 && edge.direction === 0)).toBe(true);
    }
  }
});

it('retains the unit crossing of a world-space plane bracketed by large opposite values', () => {
  const magnitude = 2 ** 60;
  const result = traceVolumeIsosurface({
    grid: {...GRID, origin: [-magnitude, 0, 0], spacing: [2 * magnitude, 1, 1]},
    values: Float32Array.from({length: 8}, (_, index) =>
      index % 2 === 0 ? -magnitude : magnitude
    ),
    isovalue: 1
  });
  expect(result.positions.map(position => position[0])).toEqual([1, 1, 1, 1]);
});

it('decodes WGSL field scales as unbiased exponents', () => {
  // Execute the production exponent extraction. Relative interpolation cancels a common
  // bias, but division of an absolute-coordinate numerator by the field span does not.
  const program = new WgslExec(
    new WgslParser().parse(`
    ${VOLUME_ISOSURFACE_EXACT_WGSL}
    ${VOLUME_ISOSURFACE_FIELD_WGSL}
    @group(0) @binding(0) var<storage, read> samples: array<f32>;
    @group(0) @binding(1) var<storage, read_write> exponents: array<i32>;
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) invocation: vec3u) {
      exponents[invocation.x] = getVolumeExponent(samples[invocation.x]);
    }
  `)
  );
  const samples = Float32Array.of(8, 3, -(2 ** 60), 2 ** -126, 2 ** -149, 2 ** 127);
  const exponents = new Int32Array(samples.length);
  program.dispatchWorkgroups('main', [samples.length, 1, 1], {0: {0: samples, 1: exponents}});
  expect([...exponents]).toEqual([3, 1, 60, -126, -126, 127]);
});

it('rounds the executed WGSL edge quotient using its exact remainder', () => {
  const source = `
    ${IS_FINITE_VALUE_WGSL}
    ${VOLUME_ISOSURFACE_EXACT_WGSL}
    ${VOLUME_ISOSURFACE_FIELD_WGSL}
    ${VOLUME_ISOSURFACE_TOPOLOGY_WGSL}
    ${VOLUME_ISOSURFACE_VERTEX_WGSL}
    @group(0) @binding(0) var<storage, read> inputs: array<f32>;
    @group(0) @binding(1) var<storage, read_write> positions: array<f32>;
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) invocation: vec3u) {
      let index = 5u * invocation.x;
      positions[invocation.x] = getVolumeCrossingCoordinate(
        inputs[index], inputs[index + 1u], 0u, inputs[index + 2u], inputs[index + 3u],
        inputs[index + 4u]
      );
    }
  `;
  // Adapt hexadecimal floats, unsigned shifts and missing builtins in the Node WGSL interpreter.
  const executable = source
    // Dereference initializers alias storage in wgsl_reflect. Force a value read so the
    // carry/borrow comparison still sees the previous limb after updating the accumulator.
    .replace('let previous = (*accumulator)[word];', 'let previous = (*accumulator)[word] + 0u;')
    .replace(/\bfrexp\(/g, 'testFrexp(')
    .replace(/\bldexp\(/g, 'testLdexp(')
    .replace(/\bextractBits\((lowerWord|aligned),/g, 'testExtractBits($1,')
    .replace(/\b(\w+) >> 16u/g, '(($1 >> 16u) & 0xffffu)')
    // The interpreter also sign-extends vector right shifts. Keep only the shifted spill bits.
    .replace(
      'vec4u(0u, magnitude) >> vec4u(32u - bit)',
      '(vec4u(0u, magnitude) >> vec4u(32u - bit)) & vec4u((1u << bit) - 1u)'
    )
    .replace(/0x([0-9a-f]+)(?:\.([0-9a-f]+))?p(-?\d+)f/g, (_, whole, fraction = '', exponent) => {
      const magnitude =
        Number.parseInt(whole + fraction, 16) * 2 ** (exponent - 4 * fraction.length);
      return `${magnitude.toExponential()}f`;
    });
  const program = new WgslExec(
    new WgslParser().parse(`${executable}
    struct TestFraction { fract: f32, exp: i32 }
    fn testFrexp(value: f32) -> TestFraction {
      if (value == 0.0) { return TestFraction(0.0, 0); }
      let bits = bitcast<u32>(value);
      return TestFraction(bitcast<f32>((bits & 0x807fffffu) | 0x3f000000u),
        i32((bits >> 23u) & 255u) - 126);
    }
    fn testLdexp(value: f32, exponent: i32) -> f32 {
      return value * exp2(f32(exponent));
    }
    fn testExtractBits(value: u32, offset: u32, width: u32) -> u32 {
      return (value >> offset) & ((1u << width) - 1u);
    }
  `)
  );
  const unit = 2 ** -23;
  const cases = [
    {inputs: [3, 1, -(2 ** -60), 0.1, 0], expectedWord: 0x40400000},
    {inputs: [1, unit, -1, 1, 0], expectedWord: 0x3f800000},
    {inputs: [1 + unit, unit, -1, 1, 0], expectedWord: 0x3f800002},
    {inputs: [-(1 + unit), unit, 1, -1, 0], expectedWord: 0xbf800000},
    // The rounded numerator and span seed 1. The exact crossing is above 1 + unit / 2.
    {inputs: [1, unit, -1, 1 - unit / 2, 0], expectedWord: 0x3f800001}
  ];
  const inputs = Float32Array.from(cases.flatMap(test => test.inputs));
  const positions = new Float32Array(cases.length);
  const restoreInterpreter = installInterpreterFixes();
  try {
    program.dispatchWorkgroups('main', [positions.length, 1, 1], {0: {0: inputs, 1: positions}});
  } finally {
    restoreInterpreter();
  }
  expect([...new Uint32Array(positions.buffer)]).toEqual(cases.map(test => test.expectedWord));
});
