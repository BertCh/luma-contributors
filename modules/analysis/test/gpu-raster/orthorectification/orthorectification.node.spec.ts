// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../src/analysis-core/kernels/wgsl-common';
import {
  getGPURasterOrthorectificationParameterValues,
  GPURasterOrthorectification,
  GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH,
  type GPURasterOrthorectificationGeoid,
  type GPURasterOrthorectificationProps
} from '../../../src/raster-analysis/orthorectification/index';
import {getImageSampler} from '../../../src/raster-analysis/orthorectification/orthorectification-kernels';
import {ORTHORECTIFICATION_PARAMETER_OFFSET} from '../../../src/raster-analysis/orthorectification/orthorectification-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  CAMERA,
  computeFixtureReference,
  DEGREE,
  DESTINATION_GRID,
  ELEVATION_GRID,
  GDAL_WARP,
  GEOID_GRID,
  GEOID_UNDULATION,
  IMAGE_HEIGHT,
  IMAGE_ORIGIN,
  IMAGE_WIDTH,
  METHODS,
  sampleRasterReference,
  sharesGDALStencil
} from './orthorectification-oracle';

function createProps() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const imageValues = createTransientView(graph, 'image-values', 'float32', 72);
  const elevationValues = createTransientView(graph, 'elevation-values', 'float32', 32);
  const geoid: GPURasterOrthorectificationGeoid = {
    sourceVerticalDatum: 'EPSG:5773',
    grid: GEOID_GRID,
    samples: createTransientView(graph, 'geoid-samples', 'float32x3', 6),
    validity: createTransientView(graph, 'geoid-validity', 'uint32', 6)
  };
  const props = {
    id: 'orthorectification-test',
    imageWidth: IMAGE_WIDTH,
    imageHeight: IMAGE_HEIGHT,
    input: {
      id: 'image',
      format: 'float32',
      storage: {kind: 'buffer', values: imageValues},
      validity: createTransientView(graph, 'image-validity', 'uint32', 72)
    },
    elevation: {
      id: 'elevation',
      format: 'float32',
      storage: {kind: 'buffer', values: elevationValues},
      validity: createTransientView(graph, 'elevation-validity', 'uint32', 32)
    },
    elevationVerticalDatum: 'ellipsoidal',
    elevationGrid: {...ELEVATION_GRID},
    destinationGrid: {...DESTINATION_GRID},
    parameters: createTransientView(
      graph,
      'parameters',
      'float32',
      GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH
    ),
    output: {
      values: createTransientView(graph, 'ortho-values', 'float32', 24),
      validity: createTransientView(graph, 'ortho-validity', 'uint32', 24)
    }
  } satisfies GPURasterOrthorectificationProps;
  return {graph, props, geoid};
}

it('the independent camera and strict sampler agree with frozen GDAL warp interiors and outside-image cells', () => {
  GDAL_WARP.forEach((warp, index) => {
    for (const method of METHODS) {
      const reference = computeFixtureReference(method, {
        undulation: () => index * GEOID_UNDULATION
      });
      warp[method].forEach((expected, cell) => {
        if (!sharesGDALStencil(method, cell, expected)) return;
        if (expected === -9999) expect(reference[cell]).toBeNaN();
        else expect(Math.abs(reference[cell] - expected)).toBeLessThan(4e-5);
      });
    }
  });
  // Center cell: column 4 and line 3.5. Near picks row 4; bilinear is (150+232)/2.
  // Keys reproduces the image quadratic at line 3.5, which gives 188.5.
  expect(METHODS.map(method => computeFixtureReference(method)[11])).toEqual([232, 191, 188.5]);
  expect(computeFixtureReference('nearest', {undulation: () => GEOID_UNDULATION})[18]).toBe(288);
  expect(computeFixtureReference('nearest', {undulation: () => -GEOID_UNDULATION})[18]).toBe(192);
});

it('rebases longitude across the antimeridian before narrowing to float32', () => {
  const model = {...CAMERA, groundOffset: [180 - 2 * DEGREE, 40, 100] as const};
  const destinationGrid = {
    ...DESTINATION_GRID,
    width: 2,
    height: 2,
    pixelInterpretation: 'point' as const,
    affine: [DEGREE, 0, -180, 0, -DEGREE, 40] as const
  };
  const packed = getGPURasterOrthorectificationParameterValues({
    model,
    destinationGrid,
    elevationGrid: destinationGrid
  });
  const offset = ORTHORECTIFICATION_PARAMETER_OFFSET.longitudeDelta;
  expect(Array.from(packed.slice(offset, offset + 3))).toEqual([DEGREE, 0, 2 * DEGREE]);
  expect(() =>
    getGPURasterOrthorectificationParameterValues({
      model,
      elevationGrid: destinationGrid,
      destinationGrid: {
        ...destinationGrid,
        affine: [-DEGREE, 0, 180 - 2 * DEGREE - 270, 0, -DEGREE, 40]
      }
    })
  ).toThrow(
    /raster-orthorectification destinationGrid cell center longitudes must be finite and stay on one RPC longitude branch/
  );
});

it('rejects invalid nonzero-weight taps, keeps zero-weight taps out and never clamps an exterior center', () => {
  const samples = [2, 6, 10, 14];
  const validity = [1, 0, 1, 1];
  expect(sampleRasterReference(samples, validity, 2, 2, 0.5, 0.5, 'nearest')).toBe(14);
  expect(sampleRasterReference(samples, validity, 2, 2, 0.5, 0.5, 'bilinear')).toBeNaN();
  for (const method of METHODS) {
    expect(sampleRasterReference(samples, validity, 2, 2, 0, 0, method)).toBe(2);
    expect(sampleRasterReference(samples, validity, 2, 2, -0.51, 0, method)).toBeNaN();
  }
  expect(sampleRasterReference(samples, undefined, 2, 2, 0.5, 0.5, 'cubic')).toBeNaN();
});

it('applies the cubic magnitude limit only to participating taps', () => {
  const samples = [2 ** 122, 2 ** 123];
  expect(sampleRasterReference(samples, [1, 1], 2, 1, 0, 0, 'cubic')).toBe(2 ** 122);
  expect(sampleRasterReference(samples, [1, 1], 2, 1, 1, 0, 'cubic')).toBeNaN();
});

it.each([
  'nearest',
  'cubic'
] as const)('uses integer bounds at the last center of a wide %s image', method => {
  const lastColumn = 2 ** 23;
  // Keep only the final source pixel in the test binding. Rebase the loads, leaving tap indices
  // and bounds at the full image width where subtracting a float32 half-cell rounds to the center.
  const sampler = getImageSampler(method, lastColumn + 1, 1)
    .replace('sourceOffset + sampleIndex', `sampleIndex - ${lastColumn}u`)
    .replace('sourceValidityOffset + sampleIndex', `sampleIndex - ${lastColumn}u`);
  expect(sampler).toContain(
    method === 'nearest' ? `sampleCell.x >= ${lastColumn + 1}` : `sampleColumn >= ${lastColumn + 1}`
  );
  const source = /* wgsl */ `
@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read> sourceValidity: array<u32>;
@group(0) @binding(2) var<storage, read_write> valuesOut: array<f32>;
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${sampler}
@compute @workgroup_size(1) fn main() {
  valuesOut[0] = sampleImage(vec2f(${lastColumn}.0, 0.0));
  valuesOut[1] = sampleImage(vec2f(${lastColumn + 1}.0, 0.0));
}`;
  const values = new Float32Array(2);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', [1, 1, 1], {
    0: {0: Float32Array.of(19), 1: Uint32Array.of(1), 2: values}
  });
  expect(values[0]).toBe(19);
  expect(values[1]).toBeNaN();
});

it('packs source area coordinates in the sample-center frame before narrowing', () => {
  const options = {
    model: CAMERA,
    imageOrigin: IMAGE_ORIGIN,
    elevationGrid: ELEVATION_GRID,
    destinationGrid: DESTINATION_GRID
  };
  expect(
    getGPURasterOrthorectificationParameterValues({...options, pixelInterpretation: 'area'})
  ).toEqual(
    getGPURasterOrthorectificationParameterValues({...options, pixelInterpretation: 'point'})
  );
  expect(() =>
    getGPURasterOrthorectificationParameterValues({
      ...options,
      pixelInterpretation: 'invalid' as never
    })
  ).toThrow(/^raster-orthorectification pixelInterpretation must be point/);
});

it('packs composed area-to-point coordinates, including sheared affine and negative row step', () => {
  const destinationGrid = {
    ...DESTINATION_GRID,
    width: 2,
    height: 2,
    affine: [DEGREE, DEGREE / 2, -120, DEGREE / 4, -DEGREE, 40] as const
  };
  const elevationGrid = {
    ...ELEVATION_GRID,
    pixelInterpretation: 'point' as const,
    affine: [DEGREE, 0, -120, 0, -DEGREE, 40] as const
  };
  const packed = getGPURasterOrthorectificationParameterValues({
    model: CAMERA,
    destinationGrid,
    elevationGrid,
    imageOrigin: IMAGE_ORIGIN
  });
  const {elevationColumn, elevationRow, latitudeNormalized} = ORTHORECTIFICATION_PARAMETER_OFFSET;
  expect(packed).toHaveLength(GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH);
  expect(Array.from(packed.slice(elevationColumn, elevationColumn + 3))).toEqual([1, 0.5, 0.75]);
  expect(Array.from(packed.slice(elevationRow, elevationRow + 3))).toEqual([-0.25, 1, 0.375]);
  expect(Array.from(packed.slice(latitudeNormalized, latitudeNormalized + 3))).toEqual([
    0.25, -1, -0.375
  ]);
  expect(() =>
    getGPURasterOrthorectificationParameterValues({
      model: CAMERA,
      elevationGrid,
      destinationGrid: {...destinationGrid, affine: [DEGREE, 0, -120, 0, -DEGREE, 91]}
    })
  ).toThrow(/raster-orthorectification destinationGrid cell center latitudes must lie in/);
  expect(() =>
    getGPURasterOrthorectificationParameterValues({
      model: CAMERA,
      elevationGrid,
      destinationGrid,
      denominatorTolerance: 1
    })
  ).toThrow(/raster-orthorectification denominatorTolerance/);
});

it('packs an exact identity for coincident sheared area-grid centers', () => {
  const grid = {
    width: 2,
    height: 2,
    pixelInterpretation: 'area',
    affine: [0.2, 0.5, 0, 0, 1, 0]
  } as const;
  const packed = getGPURasterOrthorectificationParameterValues({
    model: CAMERA,
    elevationGrid: grid,
    destinationGrid: grid,
    imageOrigin: IMAGE_ORIGIN
  });
  const {elevationColumn, elevationRow} = ORTHORECTIFICATION_PARAMETER_OFFSET;
  expect(Array.from(packed.slice(elevationColumn, elevationRow + 3))).toEqual([1, 0, 0, 0, 1, 0]);
});

it('packs both the camera and grid normalization from one read of each caller field', () => {
  const fields = Object.keys(CAMERA) as (keyof typeof CAMERA)[];
  const reads = new Map<keyof typeof CAMERA, number>();
  const model = {...CAMERA};
  for (const field of fields) {
    Object.defineProperty(model, field, {
      get() {
        const count = (reads.get(field) ?? 0) + 1;
        reads.set(field, count);
        if (count > 1 && field === 'groundScale') return [DEGREE, -DEGREE, 32];
        if (count > 1 && field === 'groundOffset') return [-120, 41, 100];
        return CAMERA[field];
      }
    });
  }
  const options = {
    elevationGrid: ELEVATION_GRID,
    destinationGrid: DESTINATION_GRID,
    imageOrigin: IMAGE_ORIGIN
  };
  const packed = getGPURasterOrthorectificationParameterValues({model, ...options});
  for (const field of fields) expect(reads.get(field), field).toBe(1);
  const {latitudeNormalized} = ORTHORECTIFICATION_PARAMETER_OFFSET;
  expect(Array.from(packed.slice(latitudeNormalized, latitudeNormalized + 3))).toEqual([0, -1, 1]);
  expect(packed).toEqual(
    getGPURasterOrthorectificationParameterValues({model: CAMERA, ...options})
  );
});

it('validates caller outputs, named budgets, geographic grids and the explicit height declaration', () => {
  const {graph, props, geoid} = createProps();
  const shortValues = createTransientView(graph, 'short-values', 'float32', 23);
  const shortValidity = createTransientView(graph, 'short-validity', 'uint32', 23);
  const shortParameters = createTransientView(graph, 'short-parameters', 'float32', 1);
  const alias = graph.createDataView(props.input.storage.values.buffer, {
    format: 'float32',
    length: 24
  });
  const cases: [Partial<GPURasterOrthorectificationProps>, RegExp][] = [
    [{method: 'other' as 'nearest'}, /method must be nearest, bilinear or cubic/],
    [{imageWidth: 0}, /imageWidth must be an integer in/],
    [{imageHeight: 2 ** 24 + 1}, /imageHeight must be an integer in/],
    [{imageWidth: 8192, imageHeight: 8192}, /imageWidth \* imageHeight/],
    [{imageWidth: 10}, /input values must cover the raster grid/],
    [{imageWidth: 8}, /input.validity must have 64 rows/],
    [{input: {...props.input, validity: shortValidity}}, /input.validity must have 72 rows/],
    [{input: {...props.input, scale: 2 ** 128}}, /input.scale must be a finite number/],
    [
      {elevationGrid: {...ELEVATION_GRID, affine: [1, 1, 0, 1, 1, 0]}},
      /elevationGrid affine determinant must be finite and nonzero/
    ],
    [{elevationGrid: {...ELEVATION_GRID, width: 2 ** 24 + 1, height: 1}}, /elevationGrid.width/],
    [{elevationGrid: {...ELEVATION_GRID, width: 8192, height: 8192}}, /elevationGrid cell count/],
    [
      {destinationGrid: {...DESTINATION_GRID, width: 8192, height: 8192}},
      /destinationGrid cell count/
    ],
    [
      {destinationGrid: {...DESTINATION_GRID, pixelInterpretation: 'other' as 'area'}},
      /destinationGrid pixelInterpretation must be area or point/
    ],
    [
      {destinationGrid: {...DESTINATION_GRID, coordinateReferenceSystem: {authority: 'EPSG:4326'}}},
      /must share a coordinate reference system/
    ],
    [
      {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
      /spatialContext does not support planar/
    ],
    [
      {elevationVerticalDatum: ''},
      /elevationVerticalDatum must be ellipsoidal or a named orthometric datum/
    ],
    [
      {elevation: {...props.elevation, verticalDatum: 'EPSG:3855'}},
      /elevation.verticalDatum must match elevationVerticalDatum/
    ],
    [{elevationVerticalDatum: 'EPSG:5773'}, /geoid must be supplied for an orthometric/],
    [{geoid}, /geoid must be supplied for an orthometric.*omitted for ellipsoidal/],
    [{parameters: shortParameters}, /parameters must have .* rows/],
    [{parameters: shortValidity as unknown as typeof props.parameters}, /parameters.*float32/],
    [{output: {...props.output, values: shortValues}}, /output.values must have 24 rows/],
    [{output: {...props.output, validity: shortValidity}}, /output.validity must have 24 rows/],
    [{output: {...props.output, values: alias}}, /logical byte ranges must not overlap/]
  ];
  for (const [override, expected] of cases) {
    expect(() => new GPURasterOrthorectification({...props, ...override})).toThrow(
      new RegExp(`^orthorectification-test .*${expected.source}`)
    );
  }
});

it('requires an identified geographic WGS84 CRS and compatible camera datum', () => {
  const {props} = createProps();
  const gridCRS = {authority: 'EPSG:3857'};
  const projected = {
    ...props,
    elevationGrid: {...ELEVATION_GRID, coordinateReferenceSystem: gridCRS},
    destinationGrid: {...DESTINATION_GRID, coordinateReferenceSystem: gridCRS}
  };
  expect(() => new GPURasterOrthorectification(projected)).toThrow(
    /orthorectification-test elevationGrid.coordinateReferenceSystem must identify WGS84/
  );
  expect(() =>
    getGPURasterOrthorectificationParameterValues({
      model: CAMERA,
      elevationGrid: projected.elevationGrid,
      destinationGrid: projected.destinationGrid
    })
  ).toThrow(
    /raster-orthorectification elevationGrid.coordinateReferenceSystem must identify WGS84/
  );
  const geographic = {
    ...props,
    elevationGrid: {...ELEVATION_GRID, coordinateReferenceSystem: {authority: 'OGC:CRS84'}},
    destinationGrid: {...DESTINATION_GRID, coordinateReferenceSystem: {authority: 'OGC:CRS84'}},
    spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none', datum: 'WGS84'} as const
  };
  expect(() => new GPURasterOrthorectification(geographic)).not.toThrow();
  expect(
    () =>
      new GPURasterOrthorectification({
        ...geographic,
        spatialContext: {...geographic.spatialContext, datum: 'EPSG:4269'}
      })
  ).toThrow(/orthorectification-test spatialContext.datum must be WGS84/);
});

it.each([
  'GEODCRS',
  'GEODETICCRS'
] as const)('matches a %s DEM to an authority-only geographic destination', keyword => {
  const {props} = createProps();
  const wellKnownText = `${keyword}["WGS 84",
    DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],
    CS[ellipsoidal,2],AXIS["latitude",north],AXIS["longitude",east],
    ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",4326]]`;
  const elevationGrid = {
    ...ELEVATION_GRID,
    coordinateReferenceSystem: {authority: 'EPSG:4326', wellKnownText}
  };
  const destinationGrid = {
    ...DESTINATION_GRID,
    coordinateReferenceSystem: {authority: 'EPSG:4326'}
  };
  expect(
    () => new GPURasterOrthorectification({...props, elevationGrid, destinationGrid})
  ).not.toThrow();
  const packed = getGPURasterOrthorectificationParameterValues({
    model: CAMERA,
    elevationGrid,
    destinationGrid
  });
  expect(packed).toEqual(
    getGPURasterOrthorectificationParameterValues({
      model: CAMERA,
      elevationGrid: ELEVATION_GRID,
      destinationGrid: DESTINATION_GRID
    })
  );
  expect(
    () =>
      new GPURasterOrthorectification({
        ...props,
        elevationGrid,
        destinationGrid: {...destinationGrid, coordinateReferenceSystem: {authority: 'OGC:CRS84'}}
      })
  ).not.toThrow();

  const cartesian = `${keyword}["Cartesian frame",CS[Cartesian,3],ID["EPSG",4326]]`;
  const radians = wellKnownText.replace(
    'ANGLEUNIT["degree",0.0174532925199433]',
    'ANGLEUNIT["radian",1]'
  );
  for (const [definition, message] of [
    [cartesian, /wellKnownText must describe a geographic CRS with two ellipsoidal axes/],
    [radians, /wellKnownText must use degrees/]
  ] as const) {
    expect(
      () =>
        new GPURasterOrthorectification({
          ...props,
          destinationGrid,
          elevationGrid: {
            ...elevationGrid,
            coordinateReferenceSystem: {
              ...elevationGrid.coordinateReferenceSystem,
              wellKnownText: definition
            }
          }
        })
    ).toThrow(message);
  }
});

it('matches supplementary geographic PROJJSON only when its declared axes use degrees', () => {
  const {props} = createProps();
  const destinationGrid = {
    ...DESTINATION_GRID,
    coordinateReferenceSystem: {authority: 'EPSG:4326'}
  };
  const elevationGrid = (unit: string) => ({
    ...ELEVATION_GRID,
    coordinateReferenceSystem: {
      authority: 'EPSG:4326',
      projectionJson: {
        type: 'GeographicCRS',
        id: {authority: 'EPSG', code: 4326},
        coordinate_system: {subtype: 'ellipsoidal', axis: [{unit}, {unit}]}
      }
    }
  });
  expect(
    () =>
      new GPURasterOrthorectification({
        ...props,
        destinationGrid,
        elevationGrid: elevationGrid('degree')
      })
  ).not.toThrow();
  expect(
    () =>
      new GPURasterOrthorectification({
        ...props,
        destinationGrid,
        elevationGrid: elevationGrid('radian')
      })
  ).toThrow(/projectionJson must use degrees/);
});

it.each([
  'input',
  'elevation'
] as const)('preflights oversized %s conversions before registering scratch', name => {
  const {graph, props} = createProps();
  const smallBand = {
    id: 'small-integer',
    format: 'uint32',
    storage: {
      kind: 'buffer',
      values: createTransientView(graph, 'small-integer-values', 'uint32', 72)
    }
  } as const;
  const width = 524281;
  const wideBand = {
    ...smallBand,
    id: 'wide-integer',
    storage: {
      kind: 'buffer' as const,
      values: createTransientView(graph, 'wide-integer-values', 'uint32', width)
    }
  };
  const retry = {...props, input: smallBand};
  const oversized =
    name === 'input'
      ? {...retry, input: wideBand, imageWidth: width, imageHeight: 1}
      : {...retry, elevation: wideBand, elevationGrid: {...ELEVATION_GRID, width, height: 1}};
  expect(() => new GPURasterOrthorectification(oversized).getCommandNodes(graph)).toThrow(
    new RegExp(
      `orthorectification-test ${name} conversion horizontal workgroup count must be at most 65535`
    )
  );
  expect(new GPURasterOrthorectification(retry).getCommandNodes(graph)).toHaveLength(2);
});

it('checks final sample binding capacity before declaring conversion scratch', () => {
  const {graph, props, geoid} = createProps();
  const conversion = {
    ...props,
    input: {...props.input, scale: 2},
    elevationVerticalDatum: 'EPSG:5773',
    geoid
  };
  Object.assign(graph.device.limits, {maxStorageBuffersPerShaderStage: 7});
  expect(() => new GPURasterOrthorectification(conversion).getCommandNodes(graph)).toThrow(
    /orthorectification-test sample storage binding count must be at most 7/
  );
  Object.assign(graph.device.limits, {maxStorageBuffersPerShaderStage: 8});
  expect(new GPURasterOrthorectification(conversion).getCommandNodes(graph)).toHaveLength(4);
});

it('validates the signed geoid lattice and snapshots grid shapes and optional bindings', () => {
  const {graph, props, geoid} = createProps();
  const cases: [Partial<typeof geoid>, RegExp][] = [
    [
      {sourceVerticalDatum: 'EPSG:3855'},
      /geoid.sourceVerticalDatum must match elevationVerticalDatum/
    ],
    [{grid: {...geoid.grid, width: 1}}, /geoid.grid.width must be an integer in/],
    [{grid: {...geoid.grid, height: 1}}, /geoid.grid.height must be an integer in/],
    [{grid: {...geoid.grid, height: 8192, width: 8192}}, /geoid.grid cell count/],
    [
      {grid: {...geoid.grid, origin: [] as unknown as typeof geoid.grid.origin}},
      /geoid.grid.origin must have length 2/
    ],
    [
      {grid: {...geoid.grid, spacing: [0, GEOID_GRID.spacing[1]]}},
      /geoid.grid.spacing\[0\] must be nonzero/
    ],
    [
      {grid: {...geoid.grid, spacing: [Infinity, GEOID_GRID.spacing[1]]}},
      /geoid.grid.spacing\[0\] must be a finite/
    ],
    [{grid: {...geoid.grid, width: 2}}, /geoid.samples must have 4 rows/],
    [{samples: props.parameters as unknown as typeof geoid.samples}, /geoid.samples.*float32x3/],
    [{validity: props.output.validity}, /geoid.validity must have 6 rows/]
  ];
  for (const [override, expected] of cases) {
    expect(
      () =>
        new GPURasterOrthorectification({
          ...props,
          elevationVerticalDatum: 'EPSG:5773',
          geoid: {...geoid, ...override}
        })
    ).toThrow(new RegExp(`^orthorectification-test .*${expected.source}`));
  }
  const originalValues = props.output.values;
  const mutable = {...props, elevationVerticalDatum: 'EPSG:5773', method: 'cubic' as const, geoid};
  const contributor = new GPURasterOrthorectification(mutable);
  mutable.destinationGrid.width = 1;
  mutable.output.values = props.elevation.storage.values;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(3);
  const writableViews = nodes[2].resources?.flatMap(resource =>
    'buffer' in resource && resource.usage === 'storage-read-write' ? [resource.buffer] : []
  );
  expect(writableViews?.some(view => view === originalValues)).toBe(true);
  expect(writableViews?.some(view => view === props.elevation.storage.values)).toBe(false);
  const sources = [...getParsedKernelSources(nodes).values()];
  expect(sources[0]).toContain('index % 8u');
  expect(sources[1]).toContain('sampleDatum');
  expect(sources[2]).toContain('evaluateRPC00BLocal');
  expect(sources[2]).toContain('reprojectionWeight');
  expect(sources[2]).toMatch(/if \(!isFiniteValue\(sampleValue\)\).*\n.*if \(abs\(sampleValue\)/);
  expect(sources[2]).toContain('geoidLowOffset + 3u * index + 2u');
});
