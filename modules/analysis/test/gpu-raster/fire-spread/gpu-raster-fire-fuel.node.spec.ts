// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterFireFuelParameterValues,
  GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH
} from '../../../src/raster-analysis/fire-spread/fuel-to-spread-rate/fire-fuel-parameters';
import {
  GPURasterFireFuel,
  type GPURasterFireFuelProps
} from '../../../src/raster-analysis/fire-spread/fuel-to-spread-rate/gpu-raster-fire-fuel';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {calculateReferenceFireFuel} from './fire-fuel-oracle';

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const grid = makeGPURasterMetadata({width: 2, height: 2});
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    length = 4
  ) => createTransientView(graph, name, format, length);
  const props = {
    id: 'fire-fuel',
    grid,
    fuelLoad: {
      id: 'load',
      format: 'float32',
      storage: {kind: 'buffer', values: view('load', 'float32')},
      validity: view('load-validity', 'uint32')
    },
    fuelMoisture: {
      id: 'moisture',
      format: 'float32',
      storage: {kind: 'buffer', values: view('moisture', 'float32')},
      validity: view('moisture-validity', 'uint32')
    },
    windVelocity: view('wind', 'float32x2'),
    slopeGradient: view('slope', 'float32x2'),
    mask: view('mask', 'uint32'),
    parameters: view('parameters', 'float32', GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH),
    output: {
      headRate: view('rate', 'float32'),
      lengthToBreadth: view('ratio', 'float32'),
      headDirectionRadians: view('angle', 'float32'),
      validity: view('validity', 'uint32'),
      status: {approximation: view('approximation', 'uint32', 1)}
    }
  } satisfies GPURasterFireFuelProps;
  return {graph, props, view};
}

it('checks hand-calculated optimum-packing calm and opposing-wind rates in SI', () => {
  // At σ = 1000 ft⁻¹ and β = βopt, Γ′ ≈ 13.32/min, ξ ≈ 0.02681 and the dry rate
  // is about 5.17 ft/min. A ±1 mph wind adds the same factor of about 2.19 to each rate.
  const calm = calculateReferenceFireFuel();
  expect(calm.headRate).toBeCloseTo(0.0263, 4);
  expect(calm.lengthToBreadth).toBe(1);
  expect(calm.headDirectionRadians).toBe(0);
  const positive = calculateReferenceFireFuel({windFeetPerMinute: [0, 88]});
  const negative = calculateReferenceFireFuel({windFeetPerMinute: [0, -88]});
  expect(positive.headRate).toBeCloseTo(0.084, 3);
  expect(negative.headRate).toBe(positive.headRate);
  expect(positive.lengthToBreadth).toBeCloseTo(1.25, 12);
  expect(negative.lengthToBreadth).toBe(positive.lengthToBreadth);
  expect(positive.headDirectionRadians).toBeCloseTo(Math.PI / 2, 12);
  expect(negative.headDirectionRadians).toBeCloseTo(-Math.PI / 2, 12);
});

it('checks well-defined wet, bare, slope-driven and wind-limited reference outputs', () => {
  const dry = calculateReferenceFireFuel();
  const moist = calculateReferenceFireFuel({moisture: 0.125});
  expect(moist.headRate / dry.headRate).toBeCloseTo((0.5425 * 250) / 389.5, 12);
  for (const cell of [{moisture: 0.25}, {loadPoundsPerSquareFoot: 0}]) {
    expect(calculateReferenceFireFuel(cell)).toEqual({
      headRate: 0,
      lengthToBreadth: 1,
      headDirectionRadians: 0
    });
  }
  const slope = calculateReferenceFireFuel({slopeGradient: [-0.25, 0]});
  expect(slope.headRate).toBeGreaterThan(dry.headRate);
  expect(Math.abs(slope.headDirectionRadians)).toBeCloseTo(Math.PI, 12);
  const lowLoad = {loadPoundsPerSquareFoot: 0.004};
  const highWind = calculateReferenceFireFuel({...lowLoad, windFeetPerMinute: [1000, 0]});
  const higherWind = calculateReferenceFireFuel({...lowLoad, windFeetPerMinute: [2000, 0]});
  expect(highWind).toEqual(higherWind);
  expect(highWind.lengthToBreadth).toBeGreaterThan(1);
  expect(highWind.lengthToBreadth).toBeLessThan(1.25);
});

it('packs exactly three replay words and refuses out-of-domain settings before writing', () => {
  const settings = {
    fuelBedDepthMeters: 0.25,
    surfaceAreaToVolumePerMeter: 1000,
    moistureOfExtinction: 0.25
  };
  const target = new Float32Array([123, 123, 123, 123]);
  expect(getGPURasterFireFuelParameterValues(settings, target)).toBe(target);
  expect([...target]).toEqual([0.25, 1000, 0.25, 123]);
  for (const [changes, message] of [
    [
      {fuelBedDepthMeters: 0},
      /^getGPURasterFireFuelParameterValues fuelBedDepthMeters .+\[0.015625, 2\]/
    ],
    [
      {surfaceAreaToVolumePerMeter: 10001},
      /^getGPURasterFireFuelParameterValues surfaceAreaToVolumePerMeter .+\[100, 10000\]/
    ],
    [
      {moistureOfExtinction: NaN},
      /^getGPURasterFireFuelParameterValues moistureOfExtinction .+\[0.0625, 1\]/
    ]
  ] as const) {
    const sentinels = [17, 29, 41, 53];
    target.set(sentinels);
    expect(() => getGPURasterFireFuelParameterValues({...settings, ...changes}, target)).toThrow(
      message
    );
    expect([...target]).toEqual(sentinels);
  }
  expect(() => getGPURasterFireFuelParameterValues(settings, new Float32Array(2))).toThrow(
    /^getGPURasterFireFuelParameterValues target must hold 3 values/
  );
});

it('refuses incompatible grids, units, views, aliases and unwritten status fields', () => {
  const {props, view} = createFixture();
  const build = (changes: Partial<GPURasterFireFuelProps>) =>
    new GPURasterFireFuel({...props, ...changes});
  const missingGrid = undefined as unknown as GPURasterFireFuelProps['grid'];
  const missingAffine = null as unknown as GPURasterFireFuelProps['grid']['affine'];
  const missingOutput = undefined as unknown as GPURasterFireFuelProps['output'];
  expect(() => build({grid: missingGrid})).toThrow(
    /^fire-fuel grid must be an orthogonal raster grid descriptor/
  );
  expect(() => build({grid: {...props.grid, affine: missingAffine}})).toThrow(
    /^fire-fuel grid\.affine must contain six finite values/
  );
  expect(() => build({output: missingOutput})).toThrow(
    /^fire-fuel output must be an object containing the caller-owned result views/
  );
  expect(() => build({grid: {...props.grid, width: 0}})).toThrow(
    /^fire-fuel grid dimensions must be positive integers/
  );
  expect(() => build({grid: {...props.grid, width: 2 ** 29, height: 3}})).toThrow(
    /^fire-fuel grid cell count .*1073741824/
  );
  expect(() => build({grid: {...props.grid, affine: [1, 0, Infinity, 0, -1, 0]}})).toThrow(
    /^fire-fuel grid affine must be six finite values/
  );
  expect(() => build({grid: {...props.grid, affine: [0, 0, 0, 0, -1, 0]}})).toThrow(
    /^fire-fuel grid.affine pixel-axis lengths must be positive and finite/
  );
  expect(() => build({grid: {...props.grid, affine: [1, 1, 0, 0, -1, 0]}})).toThrow(
    /^fire-fuel grid.affine must have orthogonal pixel axes/
  );

  const invalidBand = {...props.fuelLoad, format: 'uint32'} as unknown as typeof props.fuelLoad;
  expect(() => build({fuelLoad: invalidBand})).toThrow(
    /^fire-fuel fuelLoad must be a buffer-backed float32 raster band/
  );
  expect(() => build({fuelLoad: {...props.fuelLoad, id: ''}})).toThrow(
    /^fire-fuel fuelLoad.id must be a nonempty band identifier/
  );
  expect(() => build({fuelLoad: {...props.fuelLoad, scale: 2}})).toThrow(
    /^fire-fuel fuelLoad.scale must be 1/
  );
  expect(() => build({fuelMoisture: {...props.fuelMoisture, offset: -1}})).toThrow(
    /^fire-fuel fuelMoisture.offset must be 0/
  );
  expect(() => build({fuelLoad: {...props.fuelLoad, noDataValue: -9999}})).toThrow(
    /^fire-fuel fuelLoad.noDataValue must be omitted/
  );

  const wrongWind = view('wrong-wind', 'float32') as unknown as GraphDataView<'float32x2'>;
  expect(() => build({windVelocity: wrongWind})).toThrow(
    /^fire-fuel windVelocity must be packed, uint32-aligned float32x2/
  );
  expect(() => build({slopeGradient: view('short-slope', 'float32x2', 3)})).toThrow(
    /^fire-fuel slopeGradient must have 4 rows/
  );
  expect(() => build({parameters: view('short-parameters', 'float32', 2)})).toThrow(
    /^fire-fuel parameters must have 3 rows/
  );
  expect(() => build({mask: undefined, windVelocity: undefined})).toThrow(
    /^fire-fuel windVelocity must be a packed float32x2 view with 4 rows/
  );
  const missingStatus = undefined as unknown as GPURasterFireFuelProps['output']['status'];
  expect(() => build({output: {...props.output, status: missingStatus}})).toThrow(
    /^fire-fuel output.status must provide the approximation view/
  );
  const unsupportedStatus = {...props.output.status, complete: props.output.status.approximation};
  expect(() => build({output: {...props.output, status: unsupportedStatus}})).toThrow(
    /^fire-fuel output.status.complete is not supported/
  );
  expect(() => build({output: {...props.output, status: {approximation: props.mask}}})).toThrow(
    /^fire-fuel output.status.approximation must have 1 rows/
  );
  expect(() => build({output: {...props.output, headRate: props.fuelLoad.storage.values}})).toThrow(
    /^fire-fuel output.headRate must use a buffer distinct from fuelLoad.storage.values/
  );
  expect(() => build({output: {...props.output, validity: props.mask}})).toThrow(
    /^fire-fuel output.validity must use a buffer distinct from mask/
  );
  expect(() => build({output: {...props.output, lengthToBreadth: props.output.headRate}})).toThrow(
    /^fire-fuel output.lengthToBreadth must use a buffer distinct from output.headRate/
  );
});

it('rejects writable aliases across distinct imports of the same native buffer', () => {
  const {graph, props} = createFixture();
  const descriptor = {byteLength: 4 * Float32Array.BYTES_PER_ELEMENT, usage: Buffer.STORAGE};
  const firstBuffer = graph.device.createBuffer(descriptor);
  const secondBuffer = graph.device.createBuffer(descriptor);
  try {
    const headRate = importGraphBuffer(graph, 'imported-head-rate', firstBuffer, 'float32');
    const secondView = importGraphBuffer(graph, 'second-import', secondBuffer, 'float32');
    const fuelLoad = {...props.fuelLoad, storage: {...props.fuelLoad.storage, values: secondView}};
    const output = {...props.output, headRate};
    const inputAlias = {...props, fuelLoad, output};
    const outputAlias = {...props, output: {...output, lengthToBreadth: secondView}};
    expect(() => new GPURasterFireFuel(inputAlias)).not.toThrow();
    expect(() => new GPURasterFireFuel(outputAlias)).not.toThrow();

    const nativeHandle = {};
    Object.defineProperty(firstBuffer, 'handle', {value: nativeHandle});
    Object.defineProperty(secondBuffer, 'handle', {value: nativeHandle});
    expect(() => new GPURasterFireFuel(inputAlias)).toThrow(
      /^fire-fuel fuelLoad\.storage\.values and output\.headRate must use one graph handle for the same writable physical buffer$/
    );
    expect(() => new GPURasterFireFuel(outputAlias)).toThrow(
      /^fire-fuel output\.lengthToBreadth and output\.headRate must use one graph handle for the same writable physical buffer$/
    );

    const fuelMoisture = {
      ...props.fuelMoisture,
      storage: {...props.fuelMoisture.storage, values: headRate}
    };
    expect(() => new GPURasterFireFuel({...props, fuelLoad, fuelMoisture})).not.toThrow();
  } finally {
    firstBuffer.destroy();
    secondBuffer.destroy();
  }
});

it('captures caller port maps and emits three bounded kernels within eight storage bindings', () => {
  const {graph, props, view} = createFixture();
  const producer = new GPURasterFireFuel(props);
  expect(() => producer.getCommandNodes(new GPUCommandGraph(createNullWebGPUDevice()))).toThrow(
    /^fire-fuel views must belong to the target graph/
  );
  const originalLoad = props.fuelLoad.storage.values;
  const replacementLoad = view('replacement-load', 'float32');
  props.grid.width = 1;
  props.fuelLoad.storage.values = replacementLoad;
  props.output.status.approximation = props.mask;
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(3);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  const fuelBedNode = nodes.find(node => node.id === 'fire-fuel-fuel-bed');
  expect(
    fuelBedNode?.resources?.some(
      resource =>
        'buffer' in resource &&
        resource.usage === 'storage-read' &&
        resource.buffer === originalLoad
    )
  ).toBe(true);
  expect(
    fuelBedNode?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === replacementLoad
    )
  ).toBe(false);
  const sources = getParsedKernelSources(nodes);
  const fuelBed = sources.get('fire-fuel-fuel-bed') ?? '';
  const directionalSpread = sources.get('fire-fuel-directional-spread') ?? '';
  expect(getStorageBindingCount(fuelBed)).toBe(7);
  expect(getStorageBindingCount(directionalSpread)).toBe(8);
  expect(fuelBed).toContain('fuelMoistureValidity[fuelMoistureValidityOffset + index]');
  expect(directionalSpread).toContain('fuelStateOffset + 4u * index');
  expect(directionalSpread).toContain('windVelocityOffset + 2u * index');
  expect(directionalSpread).toContain('guardedAtan2(combined.y, combined.x)');
  expect(sources.constantsById.get('fire-fuel-fuel-bed')?.['INVOCATION_COUNT']).toBe(4);
  expect(sources.constantsById.get('fire-fuel-approximation')?.['INVOCATION_COUNT']).toBe(1);
});
