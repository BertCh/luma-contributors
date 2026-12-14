// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPURasterBandCalibration,
  type GPURasterBandCalibrationEncoding,
  type GPURasterBandCalibrationProps
} from '../../../src/raster-analysis/band-calibration/index';
import {getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {createRasterContributorFixture} from '../raster-grid/raster-contributor-test-fixture';
import {BAND_CALIBRATION_CASES, computeReflectanceOracle} from './band-calibration-oracle';

function createFixture() {
  const context = createRasterContributorFixture(5, 2);
  const {band, grid, view} = context;
  const input = {...band, scale: undefined, noDataValue: undefined};
  const encoding = {kind: 'sentinel-2-l2a-dn', processingBaseline: '04.00'} as const;
  const output = {
    values: view('float32'),
    validity: view('uint32'),
    status: {invalidCount: view('uint32', 1)}
  };
  const props = {id: 'radgain', grid, input, encoding, output};
  return {...context, props};
}

it.each(BAND_CALIBRATION_CASES)('checks the binary64 oracle for $name', fixture => {
  const actual = computeReflectanceOracle(fixture);
  expect(actual.values).toEqual(
    fixture.expected.map(value => (value === null ? null : Math.fround(value)))
  );
  expect(actual.validity).toEqual(fixture.expected.map(value => (value === null ? 0 : 1)));
});

it('rejects ambiguous or malformed stored encodings before declaring work', () => {
  const {graph, props} = createFixture();
  const calibration = (changes: Partial<GPURasterBandCalibrationProps>) => () =>
    new GPURasterBandCalibration({...props, ...changes});
  const asset = {kind: 'asset-scale-offset'} as const;
  const harmonized = {kind: 'harmonized-reflectance'} as const;
  try {
    expect(
      calibration({encoding: {kind: 'auto'} as unknown as GPURasterBandCalibrationEncoding})
    ).toThrow(
      /^radgain encoding\.kind must be sentinel-2-l2a-dn, asset-scale-offset or harmonized-reflectance/
    );
    expect(calibration({encoding: {...props.encoding, processingBaseline: '4.0'}})).toThrow(
      /^radgain encoding\.processingBaseline must be a two-digit major and minor version/
    );
    expect(calibration({input: {...props.input, scale: 0.0001}})).toThrow(
      /^radgain input\.scale must be absent or 1/
    );
    expect(calibration({input: {...props.input, offset: -0.1}})).toThrow(
      /^radgain input\.offset must be absent or 0/
    );
    expect(calibration({input: {...props.input, noDataValue: 99}})).toThrow(
      /^radgain input\.noDataValue must be absent or 0/
    );
    expect(calibration({encoding: harmonized})).toThrow(/^radgain input\.format must be float32/);
    const reflectance = {
      id: props.input.id,
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: props.output.values}
    };
    expect(calibration({input: reflectance})).toThrow(/^radgain input\.format must be uint32/);
    expect(calibration({encoding: harmonized, input: {...reflectance, offset: -0.1}})).toThrow(
      /^radgain input\.offset must be absent or 0/
    );
    expect(calibration({encoding: asset})).toThrow(
      /^radgain input\.scale must be explicitly supplied/
    );
    expect(calibration({encoding: asset, input: {...props.input, scale: 1}})).toThrow(
      /^radgain input\.offset must be explicitly supplied/
    );
    expect(calibration({encoding: asset, input: {...props.input, scale: 1e50, offset: 0}})).toThrow(
      /^radgain input\.scale must be a finite number/
    );
    expect(calibration({encoding: asset, input: {...props.input, scale: 1, offset: NaN}})).toThrow(
      /^radgain input\.offset must be a finite number/
    );
    expect(
      calibration({encoding: asset, input: {...props.input, scale: 1, offset: 0, noDataValue: -1}})
    ).toThrow(/^radgain input .* nodata must fit in uint32/);
  } finally {
    graph.device.destroy();
  }
});

it('validates the grid, packed views, status destinations and buffer separation', () => {
  const {graph, grid, props, view} = createFixture();
  const calibration = (changes: Partial<GPURasterBandCalibrationProps>) => () =>
    new GPURasterBandCalibration({...props, ...changes});
  const {input, output} = props;
  try {
    expect(calibration({grid: {...grid, width: 0}})).toThrow(
      /^radgain grid dimensions must be positive integers/
    );
    expect(calibration({grid: {...grid, width: 2 ** 32}})).toThrow(
      /^radgain grid cell count .* 4294967295/
    );
    expect(calibration({grid: {...grid, affine: [1, 0, 0, 0, 1, Infinity]}})).toThrow(
      /^radgain grid affine must be six finite values/
    );
    expect(calibration({grid: {...grid, pixelInterpretation: 'edge' as 'area'}})).toThrow(
      /^radgain grid\.pixelInterpretation must be area or point/
    );
    expect(calibration({input: {...input, id: ''}})).toThrow(/^radgain input\.id must be nonempty/);
    expect(
      calibration({input: {...input, storage: {...input.storage, values: view('uint32', 9)}}})
    ).toThrow(/^radgain input\.storage\.values must have 10 rows/);
    expect(calibration({input: {...input, validity: view('uint32', 9)}})).toThrow(
      /^radgain input\.validity must have 10 rows/
    );
    expect(
      calibration({
        output: {...output, values: view('uint32') as unknown as GraphDataView<'float32'>}
      })
    ).toThrow(/^radgain output\.values must be packed, uint32-aligned float32 GPU data/);
    expect(calibration({output: {...output, values: view('float32', 11)}})).toThrow(
      /^radgain output\.values must have 10 rows/
    );
    expect(calibration({output: {...output, validity: view('uint32', 9)}})).toThrow(
      /^radgain output\.validity must have 10 rows/
    );
    expect(calibration({output: {...output, status: {invalidCount: view('uint32', 2)}}})).toThrow(
      /^radgain output\.status\.invalidCount must have 1 rows/
    );
    const unsupportedStatus = {...output.status, complete: view('uint32', 1)};
    expect(calibration({output: {...output, status: unsupportedStatus}})).toThrow(
      /^radgain output\.status\.complete has no writer; supported fields: invalidCount/
    );
    expect(calibration({output: {...output, validity: input.validity}})).toThrow(
      /^radgain outputs must not share buffers with inputs: output\.validity conflicts with input\.validity/
    );
    const alias = graph.createDataView(output.validity.buffer, {format: 'uint32', length: 1});
    expect(calibration({output: {...output, status: {invalidCount: alias}}})).toThrow(
      /^radgain outputs must not share buffers with inputs: output\.status\.invalidCount conflicts with output\.validity/
    );
  } finally {
    graph.device.destroy();
  }
});

it('retains the captured raw comparison and output views through graph declaration', () => {
  const {graph, props, view} = createFixture();
  const encoding = {...props.encoding, processingBaseline: '04.00'};
  const producer = new GPURasterBandCalibration({...props, encoding});
  const originalInput = props.input.storage.values;
  const originalValues = props.output.values;
  const originalValidity = props.output.validity;
  const originalStatus = props.output.status.invalidCount;
  try {
    encoding.processingBaseline = '03.01';
    props.grid.width = 1;
    Object.assign(props.input, {noDataValue: 99});
    props.input.storage.values = view('uint32');
    props.output.values = view('float32');
    props.output.validity = view('uint32');
    props.output.status.invalidCount = view('uint32', 1);
    expect(producer.outputBand).toEqual({
      id: props.input.id,
      format: 'float32',
      storage: {kind: 'buffer', values: originalValues},
      validity: originalValidity
    });
    expect(producer.grid.width).toBe(5);
    const nodes = producer.getCommandNodes(graph);
    expect(nodes).toHaveLength(3);
    expect(
      nodes[0].resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === originalInput &&
          resource.usage === 'storage-read'
      )
    ).toBe(true);
    expect(nodes[2].resources).toContainEqual({
      buffer: originalStatus,
      usage: 'storage-read-write'
    });
    const {configurations} = getParsedKernelSources(nodes);
    const conversion = configurations.find(kernel => kernel.source.includes('let rawSample'));
    expect(conversion?.source).toMatch(/rawSample\s*!=\s*0u/);
    expect(conversion?.source).toMatch(/f32\(rawSample\)\s*\*\s*1\.0\s*\+\s*-1000\.0/);
    expect(conversion?.source).toMatch(/KERNEL: array<f32, 1> = array<f32, 1>\(0\.00009\d+\)/);
  } finally {
    graph.device.destroy();
  }
});

it('declares native-word guards and subtracts the signed integer origin before casting', () => {
  const {graph, props, view} = createFixture();
  const output = {...props.output, status: undefined};
  try {
    const signedValues = graph.createDataView(props.input.storage.values.buffer, {
      format: 'sint32',
      length: 10
    });
    const signed = new GPURasterBandCalibration({
      ...props,
      output,
      encoding: {kind: 'asset-scale-offset'},
      input: {
        id: 'signed-asset',
        format: 'sint32',
        storage: {kind: 'buffer', values: signedValues},
        scale: 1,
        offset: 16777216
      }
    });
    const signedSource = getParsedKernelSources(signed.getCommandNodes(graph)).get(signed.id);
    expect(signedSource).toContain('orderedWord = rawWord ^ 0x80000000u');
    expect(signedSource).toContain('difference = orderedWord - 2130706432u');
    expect(signedSource).toContain('-f32(0u - difference)');

    const harmonized = new GPURasterBandCalibration({
      ...props,
      output,
      encoding: {kind: 'harmonized-reflectance'},
      input: {
        id: 'float-asset',
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32')},
        noDataValue: 0.1
      }
    });
    const floatSource = getParsedKernelSources(harmonized.getCommandNodes(graph)).get(
      harmonized.id
    );
    expect(floatSource).toContain('sourceValues: array<u32>');
    expect(floatSource).toContain('isFiniteValueBits(rawWord) && rawWord != 1036831949u');
  } finally {
    graph.device.destroy();
  }
});

it('applies public raster grid checks to both storage kinds and shifts texture DN before gain', () => {
  const {graph, props} = createFixture();
  const {width, height} = props.grid;
  const texture = graph.createTransientTexture({
    id: 'sentinel-texture',
    format: 'r32uint',
    width,
    height,
    usage: Texture.SAMPLE
  });
  const input: GPURasterBandCalibrationProps['input'] = {
    id: 'band',
    format: 'uint32',
    storage: {kind: 'texture', view: graph.createTextureView(texture)}
  };
  const output = {...props.output, status: undefined};
  try {
    for (const source of [props.input, input]) {
      expect(
        () =>
          new GPURasterBandCalibration({
            ...props,
            input: source,
            grid: {...props.grid, affine: [1, 0, 0, 0, 0, 0]}
          })
      ).toThrow(/^radgain input affine must be invertible/);
      expect(
        () =>
          new GPURasterBandCalibration({
            ...props,
            input: source,
            grid: {...props.grid, level: -1}
          })
      ).toThrow(/^radgain input overview level must be a non-negative integer/);
    }
    expect(
      () =>
        new GPURasterBandCalibration({
          ...props,
          input,
          grid: {...props.grid, width: 4}
        })
    ).toThrow(/^radgain input .* texture extent must match the raster grid/);
    const producer = new GPURasterBandCalibration({...props, input, output});
    const nodes = producer.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual(['radgain', 'radgain-reflectance']);
    const {configurations} = getParsedKernelSources(nodes);
    const gather = configurations.find(kernel => kernel.source.includes('textureLoad'));
    const gain = configurations.find(kernel => kernel.source.includes('reflectanceValues'));
    expect(gather?.source).toMatch(/rawSample\s*!=\s*0u/);
    expect(gather?.source).toMatch(/f32\(rawSample\)\s*\*\s*1\.0\s*\+\s*-1000\.0/);
    expect(gain?.source).toMatch(/if \(validity\[validityOffset \+ index\] != 0u\)/);
  } finally {
    graph.device.destroy();
  }
});

it('emits a float32 asset origin with the binary64-calibrated residual', () => {
  const {graph, props, view} = createFixture();
  try {
    const producer = new GPURasterBandCalibration({
      ...props,
      encoding: {kind: 'asset-scale-offset'},
      input: {
        id: 'float-dn',
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32')},
        scale: 0.0001,
        offset: -0.1
      }
    });
    const source = getParsedKernelSources(producer.getCommandNodes(graph)).get(producer.id);
    expect(source).toContain('if (rawValue == 1000.0) { return 0.0; }');
    expect(source).toMatch(/fma\(rawValue - \(1000\.0\), 0\.00009\d+, 0\.0\)/);
  } finally {
    graph.device.destroy();
  }
});
