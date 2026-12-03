// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  type GPURepresentationDescriptor,
  type GPURepresentationField,
  validateGPURepresentationDescriptor
} from '../../../src/analysis-core/representation-contract/index';
import {POINT_CLOUD_DESCRIPTOR} from './point-cloud-descriptor';
import {sampleSplatCentresOnCPU} from './point-cloud-reference';

const ID = 'representation-test';
const {fields, frame} = POINT_CLOUD_DESCRIPTOR;
const pointViews = {
  positions: {format: 'float32x3', byteStride: 12, rowByteLength: 12},
  sourceRows: {format: 'uint32', byteStride: 4, rowByteLength: 4},
  validity: {format: 'uint32', byteStride: 4, rowByteLength: 4}
} as const;
const RASTER_DESCRIPTOR = {
  kind: 'raster',
  fields: {elevation: {...fields.validity, format: 'float32', rowDomain: 'cells', unit: 'meters'}},
  frame: {
    id: 'map',
    axes: ['east', 'north'],
    units: ['meters', 'meters'],
    coordinateReferenceSystem: {authority: 'EPSG:3857'}
  },
  grid: {
    kind: 'raster',
    metadata: {width: 3, height: 2, affine: [2, 1, 11, 0, -3, 7], pixelInterpretation: 'area'}
  }
} as const satisfies GPURepresentationDescriptor;
const VOLUME_DESCRIPTOR = {
  ...POINT_CLOUD_DESCRIPTOR,
  kind: 'voxel',
  fields: {density: {...fields.validity, rowDomain: 'cells', unit: 'count'}},
  grid: {
    kind: 'volume',
    metadata: {
      dimensions: [3, 2, 1],
      origin: [1, 2, 3],
      spacing: [2, 4, 6],
      sampleLocation: 'cell-center'
    }
  }
} as const satisfies GPURepresentationDescriptor;

function changePositions(change: Partial<GPURepresentationField>): GPURepresentationDescriptor {
  return {
    ...POINT_CLOUD_DESCRIPTOR,
    fields: {...fields, positions: {...fields.positions, ...change}}
  };
}

function changeFrame(change: Record<string, unknown>) {
  return {...POINT_CLOUD_DESCRIPTOR, frame: {...frame, ...change}};
}

function replaceField(name: string, field: unknown) {
  return {...POINT_CLOUD_DESCRIPTOR, fields: {...fields, [name]: field}};
}

function changeGrid(
  descriptor: typeof RASTER_DESCRIPTOR | typeof VOLUME_DESCRIPTOR,
  change: Record<string, unknown>
) {
  return {
    ...descriptor,
    grid: {...descriptor.grid, metadata: {...descriptor.grid.metadata, ...change}}
  };
}

const invalidDescriptors: [string, unknown][] = [
  ['descriptor must be given', undefined],
  ['descriptor.kind must be one of', {...POINT_CLOUD_DESCRIPTOR, kind: 'image'}],
  ['frame.id must be nonempty', changeFrame({id: ' '})],
  ['frame.axes must contain two or three distinct', changeFrame({axes: ['x', 'x', 'z']})],
  ['frame.units must contain one', changeFrame({units: ['native', 'native']})],
  ['frame.verticalDatum must be nonempty', changeFrame({verticalDatum: ''})],
  ['frame.spatialContext must be given', changeFrame({spatialContext: null})],
  [
    'frame.spatialContext metric native is incompatible',
    changeFrame({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'native'}})
  ],
  ['fields must be given', {...POINT_CLOUD_DESCRIPTOR, fields: null}],
  ['fields must declare at least one', {...POINT_CLOUD_DESCRIPTOR, fields: {}}],
  ['fields keys must be nonempty', replaceField(' ', fields.positions)],
  ['fields.positions must be given', replaceField('positions', null)],
  [
    'fields.positions.format must be a supported',
    replaceField('positions', {...fields.positions, format: 'float32x5'})
  ],
  ['fields.positions.format must be a supported', changePositions({format: 'uint8x3-webgl'})],
  [
    'fields.positions.byteStride must be a safe integer of at least 12',
    changePositions({byteStride: 8})
  ],
  [
    'fields.positions.byteStride must be a safe integer of at least 12',
    changePositions({byteStride: 14})
  ],
  ['fields.positions.rowDomain must be nonempty', changePositions({rowDomain: ''})],
  ['fields.positions.unit must be nonempty', changePositions({unit: ''})],
  [
    'fields.positions.empty.kind must be',
    replaceField('positions', {...fields.positions, empty: {kind: 'zero'}})
  ],
  [
    'fields.positions.empty.field must name a distinct',
    changePositions({empty: {kind: 'validity', field: 'unknown'}})
  ],
  [
    'fields.positions.empty.field must name a distinct',
    changePositions({empty: {kind: 'validity', field: 'positions'}})
  ],
  ['fields.positions.empty.field must name a distinct', changePositions({rowDomain: 'vertices'})],
  [
    'fields.positions.empty.field must name a distinct',
    changePositions({empty: {kind: 'validity', field: 'sourceRows'}})
  ],
  [
    'fields.positions.empty.invalidValue must be a number',
    replaceField('positions', {
      ...fields.positions,
      empty: {...fields.positions.empty, invalidValue: 'NaN'}
    })
  ],
  [
    'fields.sourceRows.empty.value must be an integer in [0, 4294967295]',
    replaceField('sourceRows', {...fields.sourceRows, empty: {kind: 'sentinel', value: NaN}})
  ],
  [
    'fields.positions.empty.value must exactly match a unorm8x4 decoded level',
    changePositions({format: 'unorm8x4', byteStride: 4, empty: {kind: 'sentinel', value: 255}})
  ],
  [
    'fields.positions.empty.value must exactly match a unorm8x4 decoded level',
    changePositions({format: 'unorm8x4', byteStride: 4, empty: {kind: 'sentinel', value: 0.5}})
  ],
  [
    'fields.positions.empty.value must exactly match a unorm10-10-10-2 decoded level',
    changePositions({
      format: 'unorm10-10-10-2',
      byteStride: 4,
      empty: {kind: 'sentinel', value: Math.fround(1 / 1023)}
    })
  ],
  [
    'fields.positions.empty.value must be exactly representable in float16',
    changePositions({format: 'float16', byteStride: 2, empty: {kind: 'sentinel', value: 2049}})
  ],
  [
    'fields.positions.empty.invalidValue must be exactly representable in float32x3',
    changePositions({empty: {kind: 'validity', field: 'validity', invalidValue: 0.1}})
  ],
  ['grid.kind must be raster or volume', {...RASTER_DESCRIPTOR, grid: {kind: 'cylindrical'}}],
  ['frame.axes must have two axes', {...RASTER_DESCRIPTOR, frame}],
  ['grid.metadata must be given', {...RASTER_DESCRIPTOR, grid: {kind: 'raster'}}],
  ['grid.width must be an integer in [1, 4294967295]', changeGrid(RASTER_DESCRIPTOR, {width: 0})],
  [
    'grid cells must be an integer in [1, 4294967295]',
    changeGrid(RASTER_DESCRIPTOR, {width: 0xffffffff})
  ],
  [
    'grid.metadata.affine must have six finite coefficients',
    changeGrid(RASTER_DESCRIPTOR, {affine: [2, 1, 11, 0, -3, Infinity]})
  ],
  [
    'grid.affine must be invertible (finite nonzero determinant)',
    changeGrid(RASTER_DESCRIPTOR, {width: 2, affine: [1, 0, 0, 0, 0, 0]})
  ],
  [
    'grid.affine relative to localOrigin must be finite and invertible in float32',
    changeGrid(RASTER_DESCRIPTOR, {affine: [1, 1, 0, 1, 1 + 2 ** -25, 0]})
  ],
  [
    'grid.pixelInterpretation must be area or point',
    changeGrid(RASTER_DESCRIPTOR, {pixelInterpretation: 'edge'})
  ],
  ['frame.axes must have three axes', {...VOLUME_DESCRIPTOR, frame: RASTER_DESCRIPTOR.frame}],
  ['grid.metadata must be given', {...VOLUME_DESCRIPTOR, grid: {kind: 'volume'}}],
  [
    'grid.metadata.dimensions must have three positive safe integers',
    changeGrid(VOLUME_DESCRIPTOR, {dimensions: [3, 2, 0]})
  ],
  [
    'grid.metadata cell count must be at most 9007199254740991',
    changeGrid(VOLUME_DESCRIPTOR, {dimensions: [Number.MAX_SAFE_INTEGER, 2, 1]})
  ],
  [
    'grid.metadata.origin must have three finite coordinates',
    changeGrid(VOLUME_DESCRIPTOR, {origin: [1, 2, NaN]})
  ],
  [
    'grid.metadata.spacing must have three positive finite lengths',
    changeGrid(VOLUME_DESCRIPTOR, {spacing: [0, 4, 6]})
  ],
  [
    'grid.metadata.sampleLocation must be lattice-point or cell-center',
    changeGrid(VOLUME_DESCRIPTOR, {sampleLocation: 'upper-corner'})
  ]
];

it.each(invalidDescriptors)('refuses %s', (message, descriptor) => {
  expect(() =>
    validateGPURepresentationDescriptor(ID, descriptor as GPURepresentationDescriptor)
  ).toThrow(`${ID} ${message}`);
});

it('accepts packed, padded, affine-raster and center-sampled-volume declarations', () => {
  validateGPURepresentationDescriptor(ID, POINT_CLOUD_DESCRIPTOR, pointViews);
  validateGPURepresentationDescriptor(ID, RASTER_DESCRIPTOR);
  validateGPURepresentationDescriptor(ID, VOLUME_DESCRIPTOR);
  validateGPURepresentationDescriptor(ID, changePositions({byteStride: 16}), {
    ...pointViews,
    positions: {...pointViews.positions, byteStride: 16}
  });
});

it.each([
  ['unorm8x4', 4, Math.fround(128 / 255)],
  ['snorm8x4', 4, Math.fround(-64 / 127)],
  ['unorm10-10-10-2', 4, Math.fround(1 / 3)],
  ['float16', 2, 2050],
  ['float16', 2, 2 ** -24],
  ['float16', 2, NaN],
  ['float32x3', 12, Infinity]
] as const)('accepts a representable %s empty value', (format, byteStride, value) => {
  validateGPURepresentationDescriptor(
    ID,
    changePositions({format, byteStride, empty: {kind: 'sentinel', value}})
  );
});

it('checks the bound format, stride and row width or reports a missing field', () => {
  const missingViews = null as unknown as typeof pointViews;
  expect(() =>
    validateGPURepresentationDescriptor(ID, POINT_CLOUD_DESCRIPTOR, missingViews)
  ).toThrow(`${ID} views must be a field map when supplied`);
  expect(() => validateGPURepresentationDescriptor(ID, POINT_CLOUD_DESCRIPTOR, {})).toThrow(
    `${ID} views.positions must be given`
  );
  expect(() =>
    validateGPURepresentationDescriptor(ID, POINT_CLOUD_DESCRIPTOR, {
      ...pointViews,
      positions: {...pointViews.positions, format: 'uint32x3'}
    })
  ).toThrow(`${ID} views.positions.format must be float32x3`);
  expect(() =>
    validateGPURepresentationDescriptor(ID, POINT_CLOUD_DESCRIPTOR, {
      ...pointViews,
      positions: {...pointViews.positions, byteStride: 16}
    })
  ).toThrow(`${ID} views.positions.byteStride must be 12`);
  expect(() =>
    validateGPURepresentationDescriptor(ID, POINT_CLOUD_DESCRIPTOR, {
      ...pointViews,
      positions: {...pointViews.positions, rowByteLength: 4}
    })
  ).toThrow(`${ID} views.positions.rowByteLength must be an integer in [12, 12]`);
});

it('distinguishes a masked nonzero center from a valid origin', () => {
  expect(sampleSplatCentresOnCPU([4, -5, 6, 0, 0, 0], [0, 7])).toEqual({
    positions: [NaN, NaN, NaN, 0, 0, 0],
    sourceRows: [0xffffffff, 1],
    validity: [0, 1],
    count: 1
  });
});
