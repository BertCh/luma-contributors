// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AXIS_CELLS,
  GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH,
  GPUPointCloudRasterize,
  getGPUPointCloudRasterizeParameterValues,
  type GPUPointCloudRasterizeProps
} from '../../../src/pointcloud-analysis/rasterize/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  BIN_GRID,
  BIN_POINTS,
  CANCELLATION_ORDERS,
  CANCELLATION_SETTINGS,
  RASTERIZE_REVIEW_CASES,
  RADIUS_GRID,
  RADIUS_POINTS,
  WEIGHTED_CANCELLATION_ORDERS,
  WEIGHTED_CANCELLATION_SETTINGS,
  rasterizePointCloudOnCPU
} from './pointcloud-rasterize-oracle';

function makeDeclaration() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let sequence = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `rasterize-test-${sequence++}`, format, length);
  const props: GPUPointCloudRasterizeProps = {
    positions: view('float32x3', 6),
    grid: {...RADIUS_GRID},
    output: {
      pointCount: view('uint32', 4),
      minimum: view('float32', 4),
      maximum: view('float32', 4),
      mean: view('float32', 4),
      standardDeviation: view('float32', 4),
      idw: view('float32', 4),
      validity: view('uint32', 4),
      status: {complete: view('uint32', 1)}
    }
  };
  return {graph, view, props};
}

it('applies half-open bin edges in affine order and divides population variance by count', () => {
  const result = rasterizePointCloudOnCPU({
    grid: BIN_GRID,
    positions: BIN_POINTS,
    mode: 'bin',
    emptyCellValue: -321
  });
  expect(result.pointCount).toEqual([3, 1, 0, 1, 0, 0]);
  expect(result.validity).toEqual([1, 1, 0, 1, 0, 0]);
  expect(result.minimum).toEqual([-1, 9, -321, -3, -321, -321]);
  expect(result.maximum).toEqual([5, 9, -321, -3, -321, -321]);
  expect(result.mean).toEqual([5 / 3, 9, -321, -3, -321, -321]);
  expect(result.standardDeviation[0]).toBeCloseTo(Math.sqrt(56) / 3, 12);
  expect(result.standardDeviation.slice(1)).toEqual([0, -321, 0, -321, -321]);
  expect(result.idw).toEqual([5, 9, -321, -3, -321, -321]);
});

it('uses neighboring and exterior points for all radius statistics and gives exact matches priority', () => {
  const result = rasterizePointCloudOnCPU({
    grid: RADIUS_GRID,
    positions: RADIUS_POINTS,
    radius: 1.25,
    power: 2
  });
  expect(result.pointCount).toEqual([4, 4, 1, 0]);
  expect(result.validity).toEqual([1, 1, 1, 0]);
  expect(result.minimum).toEqual([-4, -4, 8, -9999]);
  expect(result.maximum).toEqual([99, 99, 8, -9999]);
  expect(result.mean).toEqual([107 / 4, 105 / 4, 8, -9999]);
  expect(result.idw[0]).toBe(2);
  expect(result.idw[1]).toBeCloseTo((101 + 8 * (16 / 9) - 4 * 16) / (2 + 16 / 9 + 16), 12);
  expect(result.idw.slice(2)).toEqual([8, -9999]);
  expect(result.standardDeviation[0]).toBeCloseTo(
    Math.sqrt((10 ** 2 + 2 ** 2 + 99 ** 2 + 4 ** 2) / 4 - (107 / 4) ** 2),
    10
  );
});

it('packs PDAL radius and power defaults and supports bin-only settings', () => {
  expect(getGPUPointCloudRasterizeParameterValues({grid: RADIUS_GRID})).toEqual(
    Float32Array.of(Math.SQRT2, 1, -9999, -2, 0, 0, 0)
  );
  expect(
    getGPUPointCloudRasterizeParameterValues({grid: BIN_GRID, mode: 'bin', emptyCellValue: -22})
  ).toEqual(Float32Array.of(0, 1, -22, -3, 1, 0, 0));
});

it('packs the affine origin residual separately from the rounded origin', () => {
  expect(
    getGPUPointCloudRasterizeParameterValues({
      grid: {...BIN_GRID, affine: [1, 0, 16777217, 0, -1, -16777217]},
      mode: 'bin'
    })
  ).toEqual(Float32Array.of(0, 1, -9999, 16777216, -16777216, 1, -1));
});

it('refuses invalid grid geometry, modes and numeric settings with named limits', () => {
  const {props, view} = makeDeclaration();
  const grid = props.grid;
  const badGrid = (change: Partial<typeof grid>) => ({grid: {...grid, ...change}});
  const checks: [Partial<GPUPointCloudRasterizeProps>, RegExp][] = [
    [{grid: undefined}, /grid must be provided/],
    [{output: undefined}, /output must be provided/],
    [badGrid({width: 0}), /grid\.width must be an integer in \[1, 131072\]/],
    [
      badGrid({height: GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AXIS_CELLS + 1}),
      /grid\.height must be an integer in \[1, 131072\]/
    ],
    [badGrid({width: 2048, height: 2048}), /grid cell count must be at most 1157049/],
    [
      badGrid({pixelInterpretation: 'invalid' as 'area'}),
      /grid\.pixelInterpretation must be 'area' or 'point'/
    ],
    [
      badGrid({affine: [] as unknown as typeof grid.affine}),
      /grid\.affine must contain six coefficients/
    ],
    [badGrid({affine: [1, 0, Infinity, 0, -1, 0]}), /grid\.affine\[2\] must be a finite number/],
    [badGrid({affine: [1, 1, 0, 1, 1, 0]}), /grid\.affine must be invertible in float32/],
    [
      badGrid({affine: [1, 0, 0, 0, 1 / 64, 0]}),
      /grid\.affine condition number must be at most 32/
    ],
    [
      badGrid({affine: [1, 0, 2e38, 0, 1, 0]}),
      /grid\.affine must have normal finite inverse axis norms/
    ],
    [{mode: 'invalid' as 'bin'}, /mode must be 'radius' or 'bin'/],
    [{cellSizeMode: 'geographic'}, /cellSizeMode must be 'uniform'/],
    [
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /does not support longitude-latitude coordinates/
    ],
    [
      {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
      /does not support the none metric/
    ],
    [
      {radius: 0},
      /radius must be a finite number in \[1\.1754943508222875e-38, 1\.7014118346046923e\+38\]/
    ],
    [{radius: 17}, /radius projected onto either grid axis in cells must be at most 16/],
    [{power: 9}, /power must be a finite number in \[1\.1754943508222875e-38, 8\]/],
    [{emptyCellValue: Infinity}, /emptyCellValue must be a finite number/],
    [
      {radius: 3, parameters: view('float32', GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH)},
      /parameters must be supplied without inline radius/
    ]
  ];
  for (const [changes, message] of checks) {
    expect(() => new GPUPointCloudRasterize({...props, ...changes, id: 'raster-test'})).toThrow(
      new RegExp(`^raster-test ${message.source}`)
    );
  }
});

it('refuses wrong packed layouts, lengths and overlapping writer views', () => {
  const {graph, props, view} = makeDeclaration();
  const output = (changes: Partial<typeof props.output>) => ({
    output: {...props.output, ...changes}
  });
  const shared = view('float32', 6);
  const checks: [Partial<GPUPointCloudRasterizeProps>, RegExp][] = [
    [
      {positions: view('float32', 6) as unknown as typeof props.positions},
      /positions must be packed, uint32-aligned float32x3/
    ],
    [
      {positions: {...props.positions, length: GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_POINT_COUNT + 1}},
      /positions\.length must be an integer in \[0, 11184810\]/
    ],
    [{mask: view('uint32', 5)}, /mask must have exactly positions\.length rows/],
    [{values: view('float32', 5)}, /values must have exactly positions\.length rows/],
    [
      {mask: view('float32', 6) as unknown as GraphDataView<'uint32'>},
      /mask must be packed, uint32-aligned uint32/
    ],
    [
      {
        parameters: view(
          'uint32',
          GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH
        ) as unknown as GraphDataView<'float32'>
      },
      /parameters must be packed, uint32-aligned float32/
    ],
    [{parameters: view('float32', 2)}, /parameters must have 7 rows/],
    [output({validity: undefined}), /output\.validity must be one packed view/],
    [
      output({mean: view('uint32', 4) as unknown as GraphDataView<'float32'>}),
      /output\.mean must be packed, uint32-aligned float32/
    ],
    [output({maximum: view('float32', 3)}), /output\.maximum must have at least 4 rows/],
    [
      output({status: {overflow: view('uint32', 1)} as typeof props.output.status}),
      /output\.status\.overflow has no writer; supported fields: complete/
    ],
    [
      output({status: {complete: view('uint32', 2)}}),
      /output\.status\.complete must have exactly one row/
    ],
    [
      output({idw: props.output.mean}),
      /.*output\.(?:idw|mean).*overlap|.*overlap.*output\.(?:idw|mean)/
    ],
    [
      {values: shared, ...output({idw: shared})},
      /outputs must not share buffers with inputs: output\.idw conflicts with values/
    ]
  ];
  for (const [changes, message] of checks) {
    expect(() => new GPUPointCloudRasterize({...props, ...changes})).toThrow(
      new RegExp(`^gpu-pointcloud-rasterize (?:${message.source})`)
    );
  }
  const otherGraph = new GPUCommandGraph(graph.device);
  expect(() => new GPUPointCloudRasterize(props).getCommandNodes(otherGraph)).toThrow(
    /^gpu-pointcloud-rasterize views must belong to the target graph/
  );
});

it('refuses inherited and non-enumerable writable status destinations without a writer', () => {
  const {props, view} = makeDeclaration();
  const supported = {complete: view('uint32', 1)};
  const overflow = view('uint32', 1);
  const inherited = Object.assign(Object.create({overflow}), supported) as typeof supported;
  const hidden = Object.defineProperty({...supported}, 'overflow', {value: overflow});
  for (const status of [inherited, hidden]) {
    expect(() => new GPUPointCloudRasterize({...props, output: {...props.output, status}})).toThrow(
      /^gpu-pointcloud-rasterize output\.status\.overflow has no writer; supported fields: complete/
    );
  }
});

it('snapshots grid and output maps and declares bounded, portable shader configurations', () => {
  const {graph, props, view} = makeDeclaration();
  const affine = [...props.grid.affine] as [number, number, number, number, number, number];
  props.grid.affine = affine;
  props.mask = view('uint32', 6);
  props.values = view('float32', 6);
  const contributor = new GPUPointCloudRasterize(props);
  const declaredMean = props.output.mean;
  props.output.mean = view('float32', 4);
  props.grid.width = 128;
  props.mode = 'bin';
  affine[0] = 0;

  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(
    nodes
      .at(-1)
      ?.resources?.some(resource => 'buffer' in resource && resource.buffer === declaredMean)
  ).toBe(true);
  const kernels = getParsedKernelSources(nodes);
  expect(kernels.size).toBe(6);
  for (const {source, constants} of kernels.configurations) {
    expect(auditWGSLModule(source, constants)).toEqual([]);
    expect(Array.from(source.matchAll(/@binding\(/g)).length).toBeLessThanOrEqual(8);
  }
  const scatter = kernels.get('gpu-pointcloud-rasterize-population');
  expect(scatter).toContain('const GRID_WIDTH = 4u');
  expect(scatter).toContain('const MAXIMUM_STENCIL_WIDTH = 37u');
  expect(scatter).toContain('!isInsideRasterRadius(refinedDisplacement, radius)');
  expect(scatter).toContain('let radiusParts = getRasterizeParts(radius);');
  expect(scatter).toContain('ldexp(parts.fraction, parts.exponent + shift)');
  expect(scatter).not.toContain('frexp(radius).exp');
  expect(scatter).toContain('let exponent = getRasterizeParts(magnitude).exponent;');
  expect(scatter).toContain('ldexp(length(scaledDelta), exponent)');
  expect(scatter).not.toContain('delta / magnitude');
  expect(scatter).toContain('atomicMin(&population[base + EXACT_ROW_WORD], rowIndex)');
  expect(kernels.get('gpu-pointcloud-rasterize-sums')).toContain('addRasterizeWideSum');
  expect(kernels.get('gpu-pointcloud-rasterize-deviations')).toContain('residual * residual');
  expect(kernels.get('gpu-pointcloud-rasterize-publish')).toContain(
    'squaredResidualMean - residualMean * residualMean'
  );
});

it('declares no data-sized scatter nodes for a zero-length input', () => {
  const {graph, props, view} = makeDeclaration();
  const contributor = new GPUPointCloudRasterize({
    ...props,
    positions: view('float32x3', 0),
    mode: 'bin'
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThan(contributor.estimatedCommandNodeCount);
  expect([...getParsedKernelSources(nodes).keys()]).toEqual([
    'gpu-pointcloud-rasterize-clear',
    'gpu-pointcloud-rasterize-centre',
    'gpu-pointcloud-rasterize-publish'
  ]);
});

it('declares bin assignment without a radius walk and supports borrowed parameters', () => {
  const {graph, props, view} = makeDeclaration();
  const contributor = new GPUPointCloudRasterize({
    ...props,
    mode: 'bin',
    parameters: view('float32', GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH)
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount - 1);
  const kernels = getParsedKernelSources(nodes);
  for (const {source, constants} of kernels.configurations) {
    expect(auditWGSLModule(source, constants)).toEqual([]);
  }
  const scatter = kernels.get('gpu-pointcloud-rasterize-population');
  expect(scatter).toContain('let location = getRasterBin(point, corner);');
  expect(scatter).not.toContain('for (var rowOffset');
});

it('preflights the largest cell scratch binding against the target device', () => {
  const {graph, props} = makeDeclaration();
  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 128});
  const contributor = new GPUPointCloudRasterize(props);
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^gpu-pointcloud-rasterize cell sums needs 464 bytes in one binding \(limit 128\)/
  );
});

for (const {name, settings, positions, pointCount, cell, idw} of RASTERIZE_REVIEW_CASES) {
  it(`matches hand-calculated support and IDW for ${name}`, () => {
    const reference = rasterizePointCloudOnCPU({...settings, positions});
    expect(reference.pointCount).toEqual(pointCount);
    expect(Math.fround(reference.idw[cell])).toBe(idw);
  });
}

it('preserves the same mean and IDW under severe cancellation in both row orders', () => {
  for (const positions of CANCELLATION_ORDERS) {
    const reference = rasterizePointCloudOnCPU({...CANCELLATION_SETTINGS, positions});
    expect(reference.mean).toEqual([1 / 3]);
    expect(reference.idw).toEqual([1 / 3]);
  }
});

it('retains the fractional weighted product in both input orders', () => {
  for (const positions of WEIGHTED_CANCELLATION_ORDERS) {
    const result = rasterizePointCloudOnCPU({...WEIGHTED_CANCELLATION_SETTINGS, positions});
    expect(result.pointCount).toEqual([2]);
    expect(result.idw).toEqual([1 / 7]);
  }
});

it('computes analytic statistics for a single cell with 200,000 observations', () => {
  const pointCount = 200_000;
  const positions = new Float32Array(3 * pointCount);
  for (let point = 0; point < pointCount; point++) {
    positions[3 * point] = 0.25;
    positions[3 * point + 2] = point % 2 === 0 ? 2 : 6;
  }
  expect(rasterizePointCloudOnCPU({...CANCELLATION_SETTINGS, positions})).toEqual({
    pointCount: [pointCount],
    minimum: [2],
    maximum: [6],
    mean: [4],
    standardDeviation: [2],
    idw: [4],
    validity: [1]
  });
});
