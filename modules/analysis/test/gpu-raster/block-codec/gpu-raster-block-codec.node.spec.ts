// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  GPUGraph,
  GPUGraphCompiler,
  GPUUploadOperation,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {getDemoTheme} from '../../../../../website/src/gpu/demos/kit';
import {readParameterValues} from '../../../../../website/src/gpu/demos/parameters';
import type {
  OperationRunSpec,
  RunBuilder,
  RunFormat
} from '../../../../../website/src/gpu/runs/define-run';
import websiteRun from '../../../../../website/src/gpu/runs/entries/raster-bands-indices/raster-block-codec';
import {
  getGPURasterBlockCodecLayout,
  getGPURasterBlockCodecParameterValues,
  GPURasterBlockCodec,
  type GPURasterBlockCodecDecodeProps,
  type GPURasterBlockCodecEncodeProps,
  GPURasterBlockCodecOperation,
  type GPURasterBlockCodecEncodeOperationProps
} from '../../../src/raster-analysis/block-codec';
import {getRasterBlockCodecEncodeWGSL} from '../../../src/raster-analysis/block-codec/block-codec-kernels';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  decodeBlockCodecOracle,
  encodeBlockCodecOracle,
  getBlockCodecOracleDistance,
  makeBlockCodecFixture,
  roundCodecOracle
} from './block-codec-oracle';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: (specification: unknown) => specification
}));

it('swipes between equally styled rasters with the same effective NoData mask', () => {
  const {parameters, build, draw} = websiteRun as unknown as OperationRunSpec<undefined, unknown>;
  if (typeof draw !== 'function') throw new Error('Expected a draw function');

  const device = createNullWebGPUDevice();
  const buffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  try {
    const graph = new GPUCommandGraph<void>(device);
    const dataById = new Map<string, Float32Array | Uint32Array | Int32Array>();
    const allocate = <Format extends RunFormat>(id: string, format: Format, length: number) => ({
      id,
      format,
      length,
      buffer,
      view: createTransientView(graph, id, format, length),
      write: (data: Float32Array | Uint32Array | Int32Array) => {
        dataById.set(id, data.slice());
      }
    });
    const builder: RunBuilder = {
      device,
      graph,
      allocate,
      upload(id, format, data) {
        const uploaded = allocate(id, format, data.length);
        uploaded.write(data);
        return uploaded;
      },
      own: resource => resource
    };
    const settings = readParameterValues(parameters ?? []);
    const {outputs, update} = build(builder, undefined, settings);
    const [referenceLayer, decodedLayer] = draw({
      inputs: undefined,
      outputs,
      values: settings,
      theme: getDemoTheme('light'),
      world: {width: 1, height: 1},
      extra: undefined,
      extraIsCurrent: false,
      interaction: {curtain: 0.25},
      pointer: null
    });
    if (referenceLayer?.layer !== 'raster' || decodedLayer?.layer !== 'raster') {
      throw new Error('Expected two swipe raster layers');
    }
    const {values: referenceBuffer, clip: referenceClip, ...referenceLook} = referenceLayer;
    const {values: decodedBuffer, clip: decodedClip, ...decodedLook} = decodedLayer;
    expect(referenceClip).toEqual({side: 'left', x: 0.25});
    expect(decodedClip).toEqual({side: 'right', x: 0.25});
    expect.soft(referenceLook).toEqual(decodedLook);
    expect(referenceBuffer.format).toBe(decodedBuffer.format);

    const values = dataById.get('source') as Float32Array;
    const validity = dataById.get('source-validity') as Uint32Array;
    const {columns: width, rows: height} = referenceLayer;
    expect(values[0]).toBe(4);
    expect(validity[0]).toBe(1);
    for (const noDataValue of [settings['noDataValue'], 6, 4 + 1e-8]) {
      update?.({...settings, noDataValue});
      const packed = dataById.get('sentinel') as Uint32Array;
      const sentinel = new Float32Array(packed.buffer)[0];
      expect(sentinel).toBe(Math.fround(noDataValue));
      const {words} = encodeBlockCodecOracle({
        width,
        height,
        values,
        validity,
        noDataValue: sentinel
      });
      const decoded = decodeBlockCodecOracle(words, width, height);
      const reference = dataById.get(referenceBuffer.id) as Float32Array;
      expect(reference[0]).toBe(sentinel === 4 ? Number.NaN : 4);
      expect(reference[3]).toBe(sentinel === 6 ? Number.NaN : 6);
      expect(decoded.values[3]).toBe(reference[3]);
      expect(Array.from(reference, value => Number(Number.isFinite(value)))).toEqual(
        decoded.validity
      );
    }
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

function createProps(graph: GPUCommandGraph) {
  const grid = {
    width: 5,
    height: 3,
    affine: [1, 2, 3, 4, -5, 6] as const,
    pixelInterpretation: 'area' as const
  };
  const encode = {
    mode: 'encode',
    grid,
    band: {
      id: 'source',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'source', 'float32', 15)},
      validity: createTransientView(graph, 'source-validity', 'uint32', 15)
    },
    output: {
      compressed: createTransientView(graph, 'blocks', 'uint32', 8),
      maximumError: createTransientView(graph, 'errors', 'float32', 2),
      status: {approximation: createTransientView(graph, 'approximation', 'uint32', 1)}
    }
  } satisfies GPURasterBlockCodecEncodeProps;
  const decode = {
    mode: 'decode',
    grid,
    compressed: encode.output.compressed,
    output: {
      values: createTransientView(graph, 'decoded', 'float32', 15),
      validity: createTransientView(graph, 'decoded-validity', 'uint32', 15)
    }
  } satisfies GPURasterBlockCodecDecodeProps;
  return {encode, decode};
}

it('sizing includes partial blocks and rejects bad grid dimensions and uint32 indexing overflow', () => {
  expect(getGPURasterBlockCodecLayout({width: 5, height: 9})).toEqual({
    cellCount: 45,
    blockColumns: 2,
    blockRows: 3,
    blockCount: 6,
    compressedWordCount: 24
  });
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const {encode} = createProps(graph);
  for (const dimension of ['width', 'height'] as const) {
    expect(
      () => new GPURasterBlockCodec({...encode, grid: {...encode.grid, [dimension]: 0}})
    ).toThrow(`raster-block-codec-encode grid.${dimension} must be an integer in [1, 4294967295]`);
  }
  expect(
    () => new GPURasterBlockCodec({...encode, grid: {...encode.grid, width: 32768, height: 32768}})
  ).toThrow('raster-block-codec-encode grid cell count must be at most 1073741823');
  const dimensionsOnly = {width: 5, height: 3} satisfies GPURasterBlockCodecEncodeProps['grid'];
  const singularRasterMetadata = {
    ...dimensionsOnly,
    affine: [1, 2, 0, 2, 4, 0],
    pixelInterpretation: 'invalid',
    level: -1
  };
  expect(() => new GPURasterBlockCodec({...encode, grid: dimensionsOnly})).not.toThrow();
  expect(() => new GPURasterBlockCodec({...encode, grid: singularRasterMetadata})).not.toThrow();
  expect(() => new GPURasterBlockCodec({...encode, mode: 'other'} as never)).toThrow(
    'raster-block-codec mode must be encode or decode'
  );
});

it('validates source band storage, calibration, sentinel, format and length', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const {encode} = createProps(graph);
  const refuseBand = (
    changes: Partial<Extract<GPURasterBlockCodecEncodeProps['band'], {storage: {kind: 'buffer'}}>>,
    message: string
  ) =>
    expect(() => new GPURasterBlockCodec({...encode, band: {...encode.band, ...changes}})).toThrow(
      `raster-block-codec-encode band.${message}`
    );
  refuseBand({format: 'uint32' as never}, 'format must be float32');
  refuseBand({storage: {kind: 'texture'} as never}, 'storage.kind must be buffer');
  refuseBand({scale: 2}, 'scale must be 1 when supplied');
  refuseBand({offset: -1}, 'offset must be 0 when supplied');
  refuseBand({noDataValue: Infinity}, 'noDataValue must be a finite number');
  refuseBand(
    {validity: createTransientView(graph, 'short-mask', 'uint32', 14)},
    'validity length must be an integer in [15, 4294967295]'
  );
  refuseBand(
    {validity: encode.band.storage.values as unknown as GraphDataView<'uint32'>},
    'validity must be packed, uint32-aligned uint32 GPU data'
  );
  refuseBand(
    {storage: {kind: 'buffer', values: createTransientView(graph, 'short-source', 'float32', 14)}},
    'storage.values length must be an integer in [15, 4294967295]'
  );
  refuseBand(
    {
      storage: {kind: 'buffer', values: encode.band.validity as unknown as GraphDataView<'float32'>}
    },
    'storage.values must be packed, uint32-aligned float32 GPU data'
  );
  expect(
    () => new GPURasterBlockCodec({...encode, band: {...encode.band, noDataValue: NaN}})
  ).not.toThrow();
});

it('validates every written length, supported status and storage alias', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const {encode, decode} = createProps(graph);
  const shortWords = createTransientView(graph, 'short-words', 'uint32', 7);
  const shortValues = createTransientView(graph, 'short-values', 'float32', 1);
  const wideFlag = createTransientView(graph, 'wide-flag', 'uint32', 2);
  const refuseOutput = (changes: Partial<typeof encode.output>, message: string) =>
    expect(
      () => new GPURasterBlockCodec({...encode, output: {...encode.output, ...changes}})
    ).toThrow(`raster-block-codec-encode ${message}`);
  refuseOutput(
    {compressed: shortWords},
    'output.compressed length must be an integer in [8, 4294967295]'
  );
  refuseOutput(
    {maximumError: shortValues},
    'output.maximumError length must be an integer in [2, 4294967295]'
  );
  refuseOutput({status: {approximation: wideFlag}}, 'output.status.approximation must have 1 rows');
  refuseOutput(
    {status: {approximation: shortValues as unknown as GraphDataView<'uint32'>}},
    'output.status.approximation must be packed, uint32-aligned uint32 GPU data'
  );
  refuseOutput(
    {status: {complete: wideFlag} as never},
    'output.status.complete is unsupported; only approximation is writable'
  );
  refuseOutput(
    {compressed: encode.band.validity},
    'outputs must not share buffers with inputs: output.compressed conflicts with band.validity'
  );
  const overlappingScalar = graph.createDataView(encode.output.compressed.buffer, {
    format: 'uint32',
    length: 1
  });
  expect(
    () =>
      new GPURasterBlockCodec({
        ...encode,
        output: {...encode.output, status: {approximation: overlappingScalar}}
      })
  ).toThrow(
    /raster-block-codec-encode .*output\.compressed.*output\.status\.approximation.*aligned binding.*overlap/
  );
  expect(() => new GPURasterBlockCodec({...decode, compressed: shortWords})).toThrow(
    'raster-block-codec-decode compressed length must be an integer in [8, 4294967295]'
  );
  expect(
    () => new GPURasterBlockCodec({...decode, output: {...decode.output, values: shortValues}})
  ).toThrow(
    'raster-block-codec-decode output.values length must be an integer in [15, 4294967295]'
  );
  expect(
    () => new GPURasterBlockCodec({...decode, output: {...decode.output, validity: shortWords}})
  ).toThrow(
    'raster-block-codec-decode output.validity length must be an integer in [15, 4294967295]'
  );
});

it('declares one bounded kernel per mode, snapshots its bindings and checks graph limits', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const {encode, decode} = createProps(graph);
  const encoder = new GPURasterBlockCodec(encode);
  const decoder = new GPURasterBlockCodec(decode);
  const originalOutput = encode.output.compressed;
  const originalStatus = encode.output.status.approximation;
  encode.grid.width = 99;
  encode.output.compressed = encode.band.validity;
  encode.output.status.approximation = createTransientView(graph, 'later-status', 'uint32', 1);
  expect(() => encoder.getCommandNodes(new GPUCommandGraph(device))).toThrow(
    /raster-block-codec-encode views must belong to the target graph/
  );
  const previousLimit = device.limits.maxStorageBufferBindingSize;
  device.limits.maxStorageBufferBindingSize = 16;
  expect(() => encoder.getCommandNodes(graph)).toThrow(
    'raster-block-codec-encode band.storage.values chunk 0 needs 60 bytes in one binding (limit 16)'
  );
  device.limits.maxStorageBufferBindingSize = previousLimit;
  const [encodeNode] = encoder.getCommandNodes(graph);
  expect(encodeNode.resources?.[2]).toMatchObject({buffer: originalOutput});
  expect(encodeNode.resources?.[4]).toMatchObject({buffer: originalStatus});
  const kernels = getGPUCommandNodeKernelSources([encodeNode, ...decoder.getCommandNodes(graph)]);
  expect(kernels.map(kernel => kernel.id)).toEqual([
    'raster-block-codec-encode',
    'raster-block-codec-decode'
  ]);
  expect(kernels[0].constants).toMatchObject({
    RASTER_WIDTH: 5,
    RASTER_HEIGHT: 3,
    INVOCATION_COUNT: 2
  });
  expect(kernels[1].constants).toMatchObject({
    RASTER_WIDTH: 5,
    BLOCK_COLUMNS: 2,
    INVOCATION_COUNT: 15
  });
  expect(kernels[0].source).toContain('refinement <= 2u');
  expect(kernels[1].source).toContain('sampleRasterBlockCodec(blockWords, address.y)');
  expect(kernels.map(kernel => getStorageBindingCount(kernel.source))).toEqual([5, 3]);
  for (const kernel of kernels) {
    expect(new WgslReflect(kernel.source).entry.compute.map(entry => entry.name)).toEqual(['main']);
  }
});

it('matches known binary packing, including valid code seven at the word boundary', () => {
  const values = Float32Array.from([0, 14, 2, 4, 6, 8, 10, 12, 14, 0, 12, 2, 4, 6, 8, 10]);
  const encoded = encodeBlockCodecOracle({width: 4, height: 4, values});
  const codes = '0123456710723456';
  const packed = [...codes].reverse().reduce((bits, code) => 8n * bits + BigInt(code), 0n);
  expect(encoded.words).toEqual([
    0,
    0x41600000,
    Number(packed & 0xffffffffn),
    Number(packed >> 32n)
  ]);
  expect(encoded.maximumErrors).toEqual([0]);
  expect(decodeBlockCodecOracle(encoded.words, 4, 4).values).toEqual(Array.from(values));
});

it('improves both endpoint trims and keeps explicit extrema and nodata in six-level blocks', () => {
  for (const [middle, refinement, decoded] of [
    [16, 1, 7],
    [208, 2, 217]
  ]) {
    const input = {width: 3, height: 1, values: Float32Array.of(0, middle, 224)};
    const trimmed = encodeBlockCodecOracle(input);
    expect(trimmed.words[3] >>> 17).toBe(refinement);
    expect(trimmed.maximumErrors).toEqual([0x41100000]); // 9, versus 16 without refinement
    expect(encodeBlockCodecOracle(input, false).maximumErrors).toEqual([0x41800000]);
    expect(decodeBlockCodecOracle(trimmed.words, 3, 1).values[1]).toBe(decoded);
  }
  for (const {middle, refinement, displacedSlot, reconstructed} of [
    {middle: 16, refinement: 1, displacedSlot: 0, reconstructed: 5},
    {middle: 144, refinement: 2, displacedSlot: 2, reconstructed: 155}
  ]) {
    const encoded = encodeBlockCodecOracle({
      width: 4,
      height: 1,
      values: Float32Array.of(0, middle, 160, NaN)
    });
    expect(encoded.words[3] >>> 16).toBe(1 | (refinement << 1));
    expect((encoded.words[2] >>> (3 * displacedSlot)) & 7).toBe(6);
    expect((encoded.words[2] >>> 9) & 7).toBe(7);
    expect(encoded.maximumErrors).toEqual([0x41300000]); // 11, versus 16 without refinement.
    const decoded = decodeBlockCodecOracle(encoded.words, 4, 1);
    expect(decoded.validity).toEqual([1, 1, 1, 0]);
    expect(decoded.values).toEqual([0, reconstructed, 160, NaN]);
  }
});

it('bounds true error and canonicalizes all-nodata blocks, padding and signed zero', () => {
  const input = makeBlockCodecFixture();
  const encoded = encodeBlockCodecOracle(input);
  const baseline = encodeBlockCodecOracle(input, false);
  const decoded = decodeBlockCodecOracle(encoded.words, input.width, input.height);
  expect(encoded.words.slice(8, 12)).toEqual([0, 0, 0xffffffff, 0x1ffff]);
  expect(encoded.maximumErrors[2]).toBe(0);
  expect(decoded.rasterBits[52]).toBe(0);
  for (let block = 0; block < encoded.maximumErrors.length; block++) {
    expect(encoded.maximumErrors[block]).toBeLessThanOrEqual(baseline.maximumErrors[block]);
  }
  const ceilings = new Float32Array(Uint32Array.from(encoded.maximumErrors).buffer);
  for (const [index, value] of input.values.entries()) {
    const column = index % input.width;
    const row = Math.floor(index / input.width);
    const block = Math.floor(row / 4) * Math.ceil(input.width / 4) + Math.floor(column / 4);
    const valid =
      Number.isFinite(value) && value !== input.noDataValue && input.validity?.[index] !== 0;
    expect(decoded.validity[index]).toBe(Number(valid));
    if (valid) {
      expect(Math.abs(decoded.values[index] - value)).toBeLessThanOrEqual(ceilings[block]);
    }
  }
});

it('pins the oracle to known binary32 results at tie, saturation and subnormal boundaries', () => {
  expect(roundCodecOracle(0x3f800000, 0x3f800001, 1, 1, 2)).toBe(0x3f800000);
  expect(roundCodecOracle(0x3f800001, 0x3f800002, 1, 1, 2)).toBe(0x3f800002);
  expect(roundCodecOracle(0x7f7fffff, 0x7f7fffff, 1, 1, 1, true)).toBe(0x7f7fffff);
  expect(roundCodecOracle(0x00800000, 0x807fffff, 1, 1, 1, true)).toBe(1);
  expect(roundCodecOracle(0x3f800000, 1, 1, 1, 1, true)).toBe(0x3f800001);
  expect(roundCodecOracle(0x3f800000, 0x80000001, 1, 1, 1, true)).toBe(0x3f800000);
});

it('prefers the exact nearer code when two distances share an upward-rounded float32 value', () => {
  const result = encodeBlockCodecOracle({
    width: 3,
    height: 2,
    values: Float32Array.of(-469762048, 469762080, 0, 14680079, -14680045, 0)
  });
  expect(result.words[3] >>> 17).toBe(1);
  expect((result.words[2] >>> 12) & 7).toBe(5);
  expect(decodeBlockCodecOracle(result.words, 3, 2).values[3]).toBe(79691792);
});

it('rejects inherited encode certificates before reading supported views and rejects decode status', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const {encode, decode} = createProps(graph);
  const complete = createTransientView(graph, 'complete', 'uint32', 1);
  const inherited = Object.create({complete}) as typeof encode.output.status;
  Object.defineProperty(inherited, 'approximation', {
    get() {
      throw new Error('status was read before validation');
    }
  });
  expect(
    () => new GPURasterBlockCodec({...encode, output: {...encode.output, status: inherited}})
  ).toThrow('raster-block-codec-encode output.status.complete is unsupported');
  const output = {...decode.output, status: {complete}};
  expect(() => new GPURasterBlockCodec({...decode, output})).toThrow(
    'raster-block-codec-decode output.status is unsupported in decode mode'
  );
});

it('packs and binds an optional per-frame raw sentinel word', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const {encode} = createProps(graph);
  const band = {...encode.band, noDataValue: -9999};
  expect(() => new GPURasterBlockCodec({...encode, band})).toThrow(
    'raster-block-codec-encode parameters must supply one uint32 sentinel word for a finite band.noDataValue'
  );
  const wideParameter = createTransientView(graph, 'wide-parameter', 'uint32', 2);
  expect(() => new GPURasterBlockCodec({...encode, band, parameters: wideParameter})).toThrow(
    'raster-block-codec-encode parameters must have 1 rows'
  );
  const parameters = createTransientView(graph, 'parameters', 'uint32', 1);
  const contributor = new GPURasterBlockCodec({...encode, band, parameters});
  const [kernel] = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
  expect(kernel.source).toContain('let nodataBits = parameters[parametersOffset]');
  expect(getStorageBindingCount(kernel.source)).toBe(6);
  expect(kernel.constants).not.toHaveProperty('NODATA_BITS');
  expect(getGPURasterBlockCodecParameterValues()).toEqual(Uint32Array.of(0x7fc00000));
  expect(getGPURasterBlockCodecParameterValues({noDataValue: -0})).toEqual(Uint32Array.of(0));
  expect(getGPURasterBlockCodecParameterValues({noDataValue: -32768})).toEqual(
    Uint32Array.of(0xc7000000)
  );
  expect(() => getGPURasterBlockCodecParameterValues({noDataValue: Infinity})).toThrow(
    'raster-block-codec noDataValue must be a finite number'
  );
});

function createOperationProps(): GPURasterBlockCodecEncodeOperationProps {
  return {
    mode: 'encode',
    grid: {width: 3, height: 2},
    band: {
      id: 'elevation',
      format: 'float32',
      storage: {kind: 'buffer', values: 'elevation'},
      validity: 'input-validity'
    },
    parameters: 'nodata-parameters',
    output: {compressed: 'blocks', maximumError: 'errors', status: {approximation: 'approximate'}}
  };
}

it('preflights named ports and refuses unsupported operation status maps', () => {
  const props = createOperationProps();
  expect(() => new GPURasterBlockCodecOperation({...props, parameters: ''})).toThrow(
    'raster-block-codec-encode inputs.parameters must be a non-empty graph value name'
  );
  expect(
    () =>
      new GPURasterBlockCodecOperation({
        ...props,
        output: {...props.output, compressed: 'elevation'}
      })
  ).toThrow('raster-block-codec-encode outputs.compressed must name a graph value');
  const status = Object.assign(Object.create({complete: 'certificate'}), {
    approximation: 'approximate'
  });
  expect(
    () => new GPURasterBlockCodecOperation({...props, output: {...props.output, status}})
  ).toThrow('raster-block-codec-encode output.status.complete is unsupported');
  const decodeOutput = {
    values: 'decoded',
    validity: 'decoded-validity',
    status: {complete: 'certificate'}
  };
  expect(
    () =>
      new GPURasterBlockCodecOperation({
        mode: 'decode',
        grid: props.grid,
        compressed: 'blocks',
        output: decodeOutput
      })
  ).toThrow('raster-block-codec-decode output.status is unsupported in decode mode');
  expect(
    () =>
      new GPURasterBlockCodecOperation({
        mode: 'decode',
        grid: props.grid,
        compressed: 'blocks',
        output: {values: 'same', validity: 'same'}
      })
  ).toThrow('raster-block-codec-decode outputs.validity must name a graph value');
});

it('lowers both named codec operations and validates the encode inputs at lowering', () => {
  const device = createNullWebGPUDevice();
  const props = createOperationProps();
  const noDataValue = -9999;
  props.band.noDataValue = noDataValue;
  const encoder = new GPURasterBlockCodecOperation(props);
  const encoderWithoutParameters = new GPURasterBlockCodecOperation({
    ...props,
    parameters: undefined
  });
  const decoder = new GPURasterBlockCodecOperation({
    mode: 'decode',
    grid: props.grid,
    compressed: 'blocks',
    output: {values: 'decoded', validity: 'decoded-validity'}
  });
  expect(encoder.outputs['compressed']).toEqual({value: 'blocks', format: 'uint32', length: 4});
  expect(encoder.outputs['maximumError']).toEqual({value: 'errors', format: 'float32', length: 1});
  expect(decoder.outputs['validity']).toEqual({
    value: 'decoded-validity',
    format: 'uint32',
    length: 6
  });
  props.grid.width = 99;
  props.band.storage.values = 'later-input';
  props.output.compressed = 'later-output';
  const makeProgram = (inputFormat: 'uint32' | 'float32', encodeOperation = encoder) =>
    new GPUGraph()
      .add(
        new GPUUploadOperation({
          output: 'elevation',
          format: inputFormat,
          data: inputFormat === 'uint32' ? new Uint32Array(6) : new Float32Array(6)
        })
      )
      .add(
        new GPUUploadOperation({
          output: 'input-validity',
          format: 'uint32',
          data: new Uint32Array(6)
        })
      )
      .add(
        new GPUUploadOperation({
          output: 'nodata-parameters',
          format: 'uint32',
          data: getGPURasterBlockCodecParameterValues({noDataValue})
        })
      )
      .add(encodeOperation)
      .add(decoder);
  try {
    const compiler = new GPUGraphCompiler(device);
    expect(() => compiler.compile(makeProgram('uint32'))).toThrow(
      'raster-block-codec-encode port "values" (graph value "elevation") must have format float32'
    );
    expect(() => compiler.compile(makeProgram('float32', encoderWithoutParameters))).toThrow(
      'raster-block-codec-encode parameters must supply one uint32 sentinel word for a finite band.noDataValue'
    );
    const {lowering} = compiler.compile(makeProgram('float32'));
    expect(lowering.nodes.filter(node => node.nodeType === 'compute')).toEqual([
      {nodeId: encoder.id, nodeType: 'compute', operationPath: [encoder.id]},
      {nodeId: decoder.id, nodeType: 'compute', operationPath: [decoder.id]}
    ]);
  } finally {
    encoder.destroy();
    encoderWithoutParameters.destroy();
    decoder.destroy();
    device.destroy();
  }
});

it('compares rounded ties exactly in the WGSL, including subnormal contributions and equal distances', () => {
  const bits = (value: number) => new Uint32Array(Float32Array.of(value).buffer)[0];
  const reviewValue = bits(14680079);
  const cases = [
    [bits(-50331636), reviewValue, reviewValue, bits(79691792)],
    [0, 0x7f7fffff, 0xff7fffff, 0x80000001],
    [0x00000001, 0x7f7fffff, 0xff7fffff, 0],
    [0xff7fffff, 0x00000001, 0x80000001, 0x7f7fffff],
    [bits(0.5), bits(1.5), bits(-2), bits(-1)]
  ];
  const argumentsByCase = cases.flatMap(([firstLower, firstUpper, secondLower, secondUpper]) => {
    const firstCeiling = roundCodecOracle(
      firstUpper,
      (firstLower ^ 0x80000000) >>> 0,
      1,
      1,
      1,
      true
    );
    const secondCeiling = roundCodecOracle(
      secondUpper,
      (secondLower ^ 0x80000000) >>> 0,
      1,
      1,
      1,
      true
    );
    expect(firstCeiling).toBe(secondCeiling);
    return [
      firstLower,
      firstUpper,
      firstCeiling,
      secondLower,
      secondUpper,
      secondCeiling,
      secondLower,
      secondUpper,
      secondCeiling,
      firstLower,
      firstUpper,
      firstCeiling
    ];
  });
  const expected = cases.flatMap(([firstLower, firstUpper, secondLower, secondUpper]) => {
    const first = getBlockCodecOracleDistance(firstLower, firstUpper);
    const second = getBlockCodecOracleDistance(secondLower, secondUpper);
    return [Number(first < second), Number(second < first)];
  });
  const shader = /* wgsl */ `
${getRasterBlockCodecEncodeWGSL(false, false, false).declarations}
@group(0) @binding(0) var<storage, read> operands: array<u32>;
@group(0) @binding(1) var<storage, read_write> results: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) processor: vec3<u32>) {
  let start = processor.x * 6u;
  let first = RasterBlockCodecDistance(operands[start], operands[start + 1u], operands[start + 2u]);
  let second = RasterBlockCodecDistance(operands[start + 3u], operands[start + 4u], operands[start + 5u]);
  results[processor.x] = u32(rasterBlockCodecDistanceLess(first, second));
}
`;
  const results = new Uint32Array(expected.length);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups('main', [expected.length, 1, 1], {
    0: {0: Uint32Array.from(argumentsByCase), 1: results}
  });
  expect(Array.from(results)).toEqual(expected);
});
