// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  findNonFiniteBitcasts,
  findReservedIdentifiers
} from '../../../../../examples/deck/spatial-analysis-showcase/scripts/check-wgsl-identifiers.mjs';
import {getRasterFillDistanceLayout} from '../../../src/raster-analysis/fill-provenance/fill-provenance-distance';
import {
  getGPURasterFillProvenanceAffineParameterValues,
  getGPURasterFillProvenanceVariogramParameterValues,
  GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH,
  GPURasterFillProvenance,
  type GPURasterFillProvenanceProps
} from '../../../src/raster-analysis/fill-provenance/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  adjacentDonors,
  AFFINE_CANCELLATION,
  ANISOTROPIC_NEAREST,
  computeFillProvenanceReference,
  DECIMAL_NODATA,
  DIAGONAL_HOLE,
  GRADIENT,
  LARGE_ORTHOGONAL_AXES,
  makeGrid,
  makeMaximumRadiusFixture,
  MASKED_STRIP,
  NEAREST_TIE,
  OVERFLOWING_FILL,
  QUADRANT_TIE,
  RIGHT_EDGE,
  SHEARED_GRID,
  SMALL_GAUSSIAN_SEMIVARIANCE
} from './fill-provenance-oracle';

function setup(width = 3, height = 3) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  function view<Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    count = width * height
  ) {
    return createTransientView(graph, id, format, count);
  }
  const props: GPURasterFillProvenanceProps = {
    grid: makeGrid(width, height),
    input: {
      id: 'source',
      format: 'float32',
      storage: {kind: 'buffer', values: view('source', 'float32')}
    },
    maximumDistance: 2,
    output: {
      values: view('values', 'float32'),
      validity: view('validity', 'uint32'),
      filled: view('filled', 'uint32'),
      status: {invalidCount: view('invalid-count', 'uint32', 1)},
      provenance: view('provenance', 'uint32'),
      nearestObservedDistance: view('distance', 'float32'),
      sampleCount: view('sample-count', 'uint32'),
      standardDeviation: view('standard-deviation', 'float32')
    }
  };
  return {device, graph, props, view};
}

it('matches closed-form IDW population spread and uses the affine for reported distance', () => {
  const gradient = computeFillProvenanceReference(GRADIENT);
  expect(gradient[4]).toMatchObject({
    value: 4,
    validity: 1,
    filled: 1,
    provenance: 3,
    sampleCount: 4,
    standardDeviation: Math.sqrt(8),
    distance: Math.sqrt(5)
  });
  expect(gradient[0]).toMatchObject({
    value: 9,
    validity: 1,
    filled: 0,
    provenance: 1,
    distance: 0,
    sampleCount: 0,
    standardDeviation: 0
  });
  const unequal = computeFillProvenanceReference({
    grid: makeGrid(5, 1),
    values: Float32Array.of(9, NaN, NaN, 0, NaN),
    maximumDistance: 2
  })[2];
  expect(unequal.value).toBe(3);
  expect(unequal.standardDeviation).toBeCloseTo(Math.sqrt(18), 12);
  expect(unequal.sampleCount).toBe(2);
});

it('keeps the first nearest tie and tracks true bounded distance even for a discarded quadrant donor', () => {
  expect(computeFillProvenanceReference(NEAREST_TIE)[4]).toMatchObject({
    value: 3,
    provenance: 2,
    sampleCount: 1,
    standardDeviation: 0
  });
  expect(computeFillProvenanceReference(QUADRANT_TIE)[4]).toMatchObject({
    value: 30,
    provenance: 4,
    sampleCount: 2,
    distance: 1,
    standardDeviation: 20
  });
  expect(computeFillProvenanceReference(DIAGONAL_HOLE)[0].distance).toBeCloseTo(Math.sqrt(10), 12);
});

it('distinguishes fill support from the global world-distance donor', () => {
  const cell = computeFillProvenanceReference(ANISOTROPIC_NEAREST)[0];
  expect(cell).toMatchObject({value: 7, sampleCount: 1, distance: 2, provenance: 3});
  expect(cell.semivariance).toBeCloseTo(1.48, 12);
  expect(computeFillProvenanceReference(AFFINE_CANCELLATION)[2].distance).toBeCloseTo(
    Math.sqrt(2),
    12
  );
  expect(computeFillProvenanceReference(SHEARED_GRID)[12].distance).toBe(3);
});

it('evaluates the full supported disk and matches the two-population spread', () => {
  const {fixture, hole, standardDeviation} = makeMaximumRadiusFixture();
  const result = computeFillProvenanceReference(fixture)[hole];
  expect(result).toMatchObject({validity: 1, provenance: 3, distance: 1, sampleCount: 205860});
  expect(result.standardDeviation).toBeCloseTo(standardDeviation, 12);
});

it('reports unfilled diagnostics when the delegated float32 numerator overflows', () => {
  expect(computeFillProvenanceReference(OVERFLOWING_FILL)[1]).toEqual({
    value: NaN,
    validity: 0,
    filled: 0,
    provenance: 0,
    distance: NaN,
    sampleCount: 0,
    standardDeviation: NaN,
    semivariance: NaN
  });
});

it('retains spread between adjacent float32 donors and encodes decimal nodata before comparing', () => {
  for (const reverse of [false, true]) {
    expect(computeFillProvenanceReference(adjacentDonors(reverse))[1].standardDeviation).toBe(0.5);
  }
  expect(computeFillProvenanceReference(DECIMAL_NODATA)[0]).toMatchObject({
    value: 7,
    validity: 1,
    filled: 1,
    provenance: 3,
    sampleCount: 1
  });
  const semivariance = computeFillProvenanceReference(SMALL_GAUSSIAN_SEMIVARIANCE)[0].semivariance;
  expect(semivariance / (3 * 2 ** -34)).toBeCloseTo(1, 12);
});

it('counts a clamped right-edge donor once while applying both quadrant weights', () => {
  const edge = computeFillProvenanceReference(RIGHT_EDGE)[2];
  expect(edge).toMatchObject({provenance: 4, sampleCount: 2, distance: 1});
  expect(edge.value).toBeCloseTo(50 / 3, 12);
  expect(edge.standardDeviation).toBeCloseTo(Math.sqrt(800 / 9), 12);
});

it('excludes masked, sentinel and nonfinite donors and never propagates fills down a gap', () => {
  const strip = computeFillProvenanceReference(MASKED_STRIP);
  expect(strip.map(cell => cell.value)).toEqual([5, 5, NaN, 9, 9, 9, NaN]);
  expect(strip.map(cell => cell.sampleCount)).toEqual([0, 1, 0, 1, 0, 1, 0]);
  expect(strip[2]).toMatchObject({provenance: 0, distance: NaN, standardDeviation: NaN});
});

it('rejects invalid fill settings, source layout and affine with the contributor ID', () => {
  const {device, props, view} = setup();
  try {
    for (const maximumDistance of [0, 1.5, 257, NaN, Infinity]) {
      expect(
        () => new GPURasterFillProvenance({...props, id: 'fill-check', maximumDistance})
      ).toThrow(/^fill-check maximumDistance must be an integer in \[1, 256\]/);
    }
    expect(() => new GPURasterFillProvenance({...props, method: 'average' as never})).toThrow(
      /^raster-fill-provenance method must be 'nearest', 'inverse-distance' or 'gdal-four-quadrant'/
    );
    expect(
      () => new GPURasterFillProvenance({...props, grid: LARGE_ORTHOGONAL_AXES.grid})
    ).not.toThrow();
    expect(
      () => new GPURasterFillProvenance({...props, grid: makeGrid(3, 3, [2e38, 0, 0, 0, 1e38, 0])})
    ).toThrow(/^raster-fill-provenance grid.affine search extent must fit in a finite float32/);
    expect(() =>
      getRasterFillDistanceLayout('raster-fill-provenance', makeGrid(2 ** 24, 1))
    ).toThrow(/^raster-fill-provenance grid padded distance tile count/);
    expect(
      () =>
        new GPURasterFillProvenance({
          ...props,
          grid: makeGrid(3, 3, [1.1, 1.1 + 2 ** -52, 0, 1, 1, 0])
        })
    ).toThrow(
      /^raster-fill-provenance grid.affine relative displacement error after double-single packing/
    );
    expect(
      () =>
        new GPURasterFillProvenance({
          ...props,
          input: {...props.input, validity: view('short-mask', 'uint32', 8)}
        })
    ).toThrow(
      /^raster-fill-provenance input source validity must contain exactly one flag per pixel/
    );
    for (const field of ['scale', 'offset'] as const) {
      expect(
        () => new GPURasterFillProvenance({...props, input: {...props.input, [field]: 1e40}})
      ).toThrow(`raster-fill-provenance input.${field} must be a finite number`);
    }
  } finally {
    device.destroy();
  }
});

it('bounds command count for the published level-wise BVH refit', () => {
  const {device, graph, props} = setup(65, 65);
  try {
    const contributor = new GPURasterFillProvenance(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.some(node => node.id === 'raster-fill-provenance-observations-load-leaves')).toBe(
      true
    );
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});

it('refuses an affine with positive lags below the normal float32 range', () => {
  const {device, props} = setup(2, 1);
  try {
    const tinyGrid = makeGrid(2, 1, [2 ** -160, 0, 0, 0, 1, 0]);
    expect(() => new GPURasterFillProvenance({...props, grid: tinyGrid})).toThrow(
      /^raster-fill-provenance grid.affine minimum displacement bound/
    );
    expect(() => getGPURasterFillProvenanceAffineParameterValues(tinyGrid, 1)).toThrow(
      /^getGPURasterFillProvenanceAffineParameterValues grid.affine minimum displacement bound/
    );
    const normalGrid = makeGrid(2, 1, [2 ** -126, 0, 0, 0, 1, 0]);
    expect(() => new GPURasterFillProvenance({...props, grid: normalGrid})).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('resolves native planar distance and refuses ground-distance requests', () => {
  const {device, props} = setup(2, 1);
  try {
    const grid = makeGrid(2, 1, [1, 0, 0, 0, -1, 60]);
    expect(
      () =>
        new GPURasterFillProvenance({
          ...props,
          grid,
          cellSizeMode: 'geographic',
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'great-circle',
            units: 'meters'
          }
        })
    ).toThrow(/^raster-fill-provenance does not support longitude-latitude coordinates/);
    expect(() => new GPURasterFillProvenance({...props, cellSizeMode: 'web-mercator'})).toThrow(
      /^raster-fill-provenance cellSizeMode must be uniform/
    );
    expect(new GPURasterFillProvenance(props).props.spatialContext).toMatchObject({
      coordinateSpace: 'planar',
      metric: 'native'
    });
  } finally {
    device.destroy();
  }
});

it('packs a new frame affine and binds the caller-owned view without an upload node', () => {
  const {device, graph, props, view} = setup();
  try {
    const length = GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH;
    const affineParameters = view('caller-affine', 'float32', length);
    const frameGrid = makeGrid(3, 3, [2, 0, 5, 0, -2, 10]);
    const original = getGPURasterFillProvenanceAffineParameterValues(props.grid, 2);
    const changed = getGPURasterFillProvenanceAffineParameterValues(frameGrid, 2);
    expect(changed.slice(0, 8)).toEqual(original.slice(0, 8));
    expect(Array.from(changed.slice(8))).toEqual([1, 1]);
    const contributor = new GPURasterFillProvenance({...props, affineParameters});
    expect(contributor.props.affineParameters).toBe(affineParameters);
    expect(contributor.getCommandNodes(graph).some(node => node.id.includes('-affine'))).toBe(
      false
    );
    expect(
      () => new GPURasterFillProvenance({...props, affineParameters: view('short', 'float32', 9)})
    ).toThrow(/^raster-fill-provenance affineParameters must hold at least 10 entries/);
    expect(
      () =>
        new GPURasterFillProvenance({
          ...props,
          affineParameters: view('integer', 'uint32', length) as never
        })
    ).toThrow(/^raster-fill-provenance affineParameters must have format float32/);
  } finally {
    device.destroy();
  }
});

it('rejects invalid output formats, lengths, aliasing, and unwritten status words', () => {
  const {device, props, view} = setup();
  try {
    const construct = (output: Partial<GPURasterFillProvenanceProps['output']>) =>
      new GPURasterFillProvenance({...props, output: {...props.output, ...output}});
    expect(() => construct({provenance: undefined})).toThrow(
      /^raster-fill-provenance output.provenance must be a data graph view of uint32/
    );
    expect(() => construct({provenance: props.output.values as never})).toThrow(
      /^raster-fill-provenance output.provenance must have format uint32/
    );
    for (const field of ['nearestObservedDistance', 'standardDeviation'] as const) {
      expect(() => construct({[field]: view(`short-${field}`, 'float32', 8)})).toThrow(
        `raster-fill-provenance output.${field} must hold at least 9 entries`
      );
    }
    expect(() => construct({sampleCount: view('short-count', 'uint32', 8)})).toThrow(
      'raster-fill-provenance output.sampleCount must hold at least 9 entries'
    );
    expect(() => construct({status: undefined})).toThrow(
      /^raster-fill-provenance output.status must be an object with optional invalidCount/
    );
    expect(() => construct({status: {invalidCount: view('wide-status', 'uint32', 2)}})).toThrow(
      /^raster-fill-provenance invalidCount must contain one uint32 row/
    );
    expect(() =>
      construct({status: {complete: props.output.status.invalidCount} as never})
    ).toThrow(
      /^raster-fill-provenance output.status.complete has no writer; supported fields: invalidCount/
    );
    expect(() => construct({sampleCount: props.output.filled})).toThrow(
      /^raster-fill-provenance.*logical byte ranges must not overlap/
    );
  } finally {
    device.destroy();
  }
});

it('checks variogram port pairing, format, length, and the packed model limits', () => {
  const {device, props, view} = setup();
  try {
    const variogramParameters = view('model', 'float32', 4);
    const semivariance = view('semivariance', 'float32', 9);
    expect(() => new GPURasterFillProvenance({...props, variogramParameters})).toThrow(
      /^raster-fill-provenance variogramParameters and output.semivariance must be supplied together/
    );
    expect(
      () => new GPURasterFillProvenance({...props, output: {...props.output, semivariance}})
    ).toThrow(
      /^raster-fill-provenance variogramParameters and output.semivariance must be supplied together/
    );
    const construct = (parameters: typeof variogramParameters, result = semivariance) =>
      new GPURasterFillProvenance({
        ...props,
        variogramParameters: parameters,
        output: {...props.output, semivariance: result}
      });
    expect(() => construct(view('short-model', 'float32', 3))).toThrow(
      'raster-fill-provenance variogramParameters must hold at least 4 entries'
    );
    expect(() => construct(view('integer-model', 'uint32', 4) as never)).toThrow(
      /^raster-fill-provenance variogramParameters must have format float32/
    );
    expect(() => construct(variogramParameters, view('short-semivariance', 'float32', 8))).toThrow(
      'raster-fill-provenance output.semivariance must hold at least 9 entries'
    );
    const model = {model: 'matern-5/2', nugget: 1, sill: 2, range: 3} as const;
    expect(Array.from(getGPURasterFillProvenanceVariogramParameterValues(model))).toEqual([
      4, 1, 2, 3
    ]);
    expect(() =>
      getGPURasterFillProvenanceVariogramParameterValues({...model, model: 'invalid' as never})
    ).toThrow(
      /^getGPURasterFillProvenanceVariogramParameterValues variogram.model must be spherical/
    );
    expect(() =>
      getGPURasterFillProvenanceVariogramParameterValues({...model, range: 1e-44})
    ).toThrow(
      /^getGPURasterFillProvenanceVariogramParameterValues variogram.range must be a finite number/
    );
    expect(() =>
      getGPURasterFillProvenanceVariogramParameterValues({...model, nugget: -1})
    ).toThrow(
      /^getGPURasterFillProvenanceVariogramParameterValues variogram.nugget must be a finite number/
    );
    expect(() => getGPURasterFillProvenanceVariogramParameterValues({...model, sill: NaN})).toThrow(
      /^getGPURasterFillProvenanceVariogramParameterValues variogram.sill must be a finite number/
    );
    expect(() =>
      getGPURasterFillProvenanceVariogramParameterValues({...model, nugget: 2e38, sill: 2e38})
    ).toThrow(
      /^getGPURasterFillProvenanceVariogramParameterValues variogram.nugget \+ variogram.sill must be a finite number/
    );
    expect(() =>
      getGPURasterFillProvenanceVariogramParameterValues(model, new Float32Array(3))
    ).toThrow(
      /^getGPURasterFillProvenanceVariogramParameterValues destination must hold at least 4 float32 values/
    );
  } finally {
    device.destroy();
  }
});

it.each([
  'nearest',
  'inverse-distance',
  'gdal-four-quadrant'
] as const)('declares portable bounded kernels for %s using the captured graph ports', method => {
  const {device, graph, props, view} = setup();
  try {
    const semivariance = view('semivariance', 'float32');
    props.method = method;
    props.maximumDistance = 256;
    props.variogramParameters = view('model', 'float32', 4);
    props.output.semivariance = semivariance;
    const contributor = new GPURasterFillProvenance(props);
    props.maximumDistance = 1;
    props.method = method === 'nearest' ? 'inverse-distance' : 'nearest';
    props.output.semivariance = undefined;
    props.output.status.invalidCount = undefined;
    const nodes = contributor.getCommandNodes(graph);
    const kernels = getParsedKernelSources(nodes);
    const diagnostics = kernels.get('raster-fill-provenance-diagnostics');
    expect(diagnostics).toContain('const SEARCH_RADIUS: i32 = 256i;');
    expect(diagnostics?.includes('fillMask[fillMaskOffset + donorIndex] != 0u')).toBe(
      method !== 'nearest'
    );
    expect(kernels.get('raster-fill-provenance-world-distance')).toContain('sum_fp64(high, low)');
    expect(kernels.get('raster-fill-provenance-world-distance')).not.toContain('SEARCH_RADIUS');
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(diagnostics?.includes('chooseQuadrantDonor')).toBe(method === 'gdal-four-quadrant');
    expect(diagnostics?.includes('includeDonor')).toBe(method !== 'nearest');
    expect(kernels.get('raster-fill-provenance-semivariance')).toContain('getVariogramModelShape');
    expect(kernels.has('raster-fill-provenance-unresolved-count')).toBe(true);
    for (const kernel of kernels.configurations) {
      expect(getStorageBindingCount(kernel.source)).toBeLessThanOrEqual(8);
      expect(findNonFiniteBitcasts(kernel.source), kernel.id).toEqual([]);
      expect(findReservedIdentifiers(kernel.source), kernel.id).toEqual([]);
    }
    expect(() =>
      new GPURasterFillProvenance({...props, variogramParameters: undefined}).getCommandNodes(
        new GPUCommandGraph(device)
      )
    ).toThrow(/^raster-fill-provenance views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});
