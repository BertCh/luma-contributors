// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPURasterNeuralTileCodec,
  getGPURasterNeuralTileCodecLayout,
  getGPURasterNeuralTileCodecTimeParameterValues,
  type GPURasterNeuralTileCodecDecodeProps,
  type GPURasterNeuralTileCodecEncodeProps
} from '../../../src/raster-analysis/neural-tile-codec/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  decodeReferenceSlice,
  fitConstantFeatureTiles,
  interpolateReference,
  packReferenceModel,
  packReferenceSlice
} from './neural-tile-codec-reference';

const model = {
  bandCount: 1,
  encoding: {kind: 'fourier' as const, frequencyCount: 1},
  hiddenWidths: []
};
const grid: GPURasterMetadata = {
  width: 3,
  height: 3,
  affine: [3, 0.5, 100, -0.25, -2, 500],
  pixelInterpretation: 'point'
};
const temporalContext = {
  encoding: 'float32-relative' as const,
  epoch: 0n,
  unit: 'second' as const,
  axis: {kind: 'irregular' as const}
};

function createProps() {
  const context = createKernelAuditContext('neural-tile-codec-audit');
  const {view} = context;
  const common = {
    tileSize: 2,
    grid,
    model,
    denseControls: view('float32', 3),
    frequencies: view('float32', 2)
  };
  const raster = () => ({values: view('float32', 9), validity: view('uint32', 9)});
  const encoded = () => ({models: view('uint32', 8), validity: view('uint32', 1)});
  const status = () => ({complete: view('uint32', 1), approximation: view('uint32', 1)});
  const table = (length: number) => ({
    metrics: view('float32x4', length),
    counts: view('uint32x4', length),
    diagnostics: view('uint32x4', length)
  });
  const encode: GPURasterNeuralTileCodecEncodeProps = {
    ...common,
    mode: 'encode',
    band: {id: 'source', format: 'float32', storage: {kind: 'buffer', values: view('float32', 9)}},
    initialWeights: view('float32', 3),
    adamParameters: view('float32', 6),
    minibatchParameters: view('uint32', 3),
    maximumIterations: 1,
    errorParameters: view('float32', 2),
    warmStart: {kind: 'neighbor'},
    output: {
      encoded: encoded(),
      reconstruction: raster(),
      error: {
        tiles: table(4),
        global: table(1),
        status: {
          complete: view('uint32', 1),
          validity: view('uint32', 1),
          invalidCount: view('uint32', 1)
        }
      },
      status: {
        ...status(),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    }
  };
  const decode: GPURasterNeuralTileCodecDecodeProps = {
    ...common,
    mode: 'decode',
    encoded: encoded(),
    output: {...raster(), status: status()},
    temporal: {upper: encoded(), parameters: view('float32', 3), temporalContext}
  };
  return {context, encode, decode};
}

it('refuses malformed topology, storage, status and control ports with named limits', () => {
  const {context, encode, decode} = createProps();
  const {view} = context;
  try {
    const rejectsEncode = (
      overrides: Partial<GPURasterNeuralTileCodecEncodeProps>,
      message: string
    ) => {
      expect(() => new GPURasterNeuralTileCodec({...encode, ...overrides})).toThrow(
        new RegExp(`^raster-neural-tile-codec ${message}`)
      );
    };
    const rejectsDecode = (
      overrides: Partial<GPURasterNeuralTileCodecDecodeProps>,
      message: string
    ) => {
      expect(() => new GPURasterNeuralTileCodec({...decode, ...overrides})).toThrow(
        new RegExp(`^raster-neural-tile-codec ${message}`)
      );
    };
    rejectsEncode({mode: 'other' as 'encode'}, 'mode must be encode or decode');
    rejectsEncode(
      {grid: {...grid, affine: [1, 1, 0, 1, 1, 0]}},
      'grid.affine must have a finite nonzero determinant'
    );
    rejectsEncode(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      '.*longitude-latitude'
    );
    rejectsEncode({tileSize: 65}, 'tileSize.*2.*64');
    rejectsEncode({haloSize: 2}, 'haloSize.*1.*1');
    rejectsEncode({grid: {...grid, width: 17, height: 17}}, 'tileCount.*64');
    rejectsEncode({model: {...model, bandCount: 2}}, 'model.bandCount.*1');
    rejectsEncode({model: {...model, hiddenWidths: [33]}}, 'model.hiddenWidths.*32');
    rejectsEncode({model: {...model, hiddenWidths: [1, 1, 1]}}, 'model.hiddenWidths.length.*2');
    rejectsEncode(
      {model: {...model, encoding: {kind: 'fourier', frequencyCount: 17}}},
      'model.encoding.frequencyCount.*16'
    );
    rejectsEncode({frequencies: undefined}, 'frequencies is required');
    rejectsEncode({denseControls: view('float32', 2)}, 'denseControls must have 3 rows');
    rejectsEncode({batchSize: 0}, 'batchSize.*1.*4096');
    rejectsEncode({maximumIterations: 129}, 'maximumIterations.*1.*128');
    rejectsEncode(
      {tileSize: 2, grid: {...grid, width: 16, height: 16}},
      'band.*values must cover the raster grid'
    );
    rejectsEncode(
      {band: {...encode.band, format: 'uint32' as 'float32'}},
      'band must be a float32 buffer band'
    );
    rejectsEncode({band: {...encode.band, scale: Infinity}}, 'band.*scale.*finite');
    rejectsEncode({band: {...encode.band, noDataValue: Infinity}}, 'band.noDataValue.*finite');
    rejectsEncode(
      {band: {...encode.band, validity: view('uint32', 8)}},
      'band.validity must have 9 rows'
    );
    rejectsEncode({initialWeights: view('float32', 2)}, 'initialWeights must have 3 rows');
    rejectsEncode({adamParameters: view('float32', 5)}, 'adamParameters must have 6 rows');
    rejectsEncode({minibatchParameters: view('uint32', 2)}, 'minibatchParameters must have 3 rows');
    rejectsEncode(
      {warmStart: {kind: 'previous', models: view('uint32', 7)}},
      'warmStart.models must have 8 rows'
    );
    rejectsEncode(
      {warmStart: {kind: 'other' as 'neighbor'}},
      'warmStart.kind must be neighbor or previous'
    );
    rejectsEncode(
      {errorParameters: view('float32', 1)},
      'error report parameters must have 2 rows'
    );
    rejectsDecode(
      {
        encoded: {
          ...decode.encoded,
          models: view('float32', 8) as unknown as typeof decode.encoded.models
        }
      },
      'encoded.models must be packed.*uint32'
    );
    rejectsDecode(
      {encoded: {...decode.encoded, validity: view('uint32', 2)}},
      'encoded.validity must have 1 rows'
    );
    rejectsDecode({resolution: {width: 4097, height: 1}}, 'resolution.width.*4096');
    rejectsDecode({resolution: {width: 2048, height: 1024}}, 'resolution cell count.*1048576');
    rejectsDecode(
      {
        resolution: {width: 1024, height: 1024},
        output: {
          ...decode.output,
          values: view('float32', 1048576),
          validity: view('uint32', 1048576)
        }
      },
      'resolution cells per halo window.*262144'
    );
    rejectsDecode(
      {output: {...decode.output, validity: view('uint32', 8)}},
      'output.validity must have 9 rows'
    );
    const extraStatus = {...decode.output.status, overflow: view('uint32', 1)};
    rejectsDecode(
      {output: {...decode.output, status: extraStatus}},
      'output.status.overflow has no writer'
    );
    rejectsDecode(
      {output: {...decode.output, status: {...decode.output.status, complete: view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    );
    rejectsDecode(
      {temporal: {...decode.temporal!, parameters: view('float32', 2)}},
      'temporal.parameters must have 3 rows'
    );
    rejectsDecode(
      {
        temporal: {
          ...decode.temporal!,
          temporalContext: {...temporalContext, encoding: 'int64-words'}
        }
      },
      'does not support int64-words'
    );
    rejectsEncode(
      {
        model: {...model, hiddenWidths: [4, 4]},
        denseControls: view('float32', 7),
        initialWeights: view('float32', 37),
        maximumIterations: 128,
        output: {...encode.output, encoded: {...encode.output.encoded, models: view('uint32', 44)}}
      },
      'estimated command node count.*32768'
    );
    expect(
      () =>
        new GPURasterNeuralTileCodec({
          ...decode,
          output: {
            ...decode.output,
            status: {...decode.output.status, complete: decode.encoded.validity}
          }
        })
    ).toThrow(/^raster-neural-tile-codec .*encoded.validity/);
    expect(() => getGPURasterNeuralTileCodecTimeParameterValues(-3e38, 3e38, 0)).toThrow(
      /^raster-neural-tile-codec temporal.parameters.*finite/
    );
    expect(() => getGPURasterNeuralTileCodecTimeParameterValues(10, 20, 21)).toThrow(
      /^raster-neural-tile-codec temporal.parameters/
    );
  } finally {
    context.device.destroy();
  }
});

it('rejects a child fit that exceeds its scratch budget during construction', () => {
  const {context, encode} = createProps();
  const {view} = context;
  try {
    const largeGrid = {...grid, width: 64, height: 64};
    const largeModel = {...model, hiddenWidths: [32, 32]};
    const layout = getGPURasterNeuralTileCodecLayout(largeGrid, largeModel, 64);
    const props: GPURasterNeuralTileCodecEncodeProps = {
      ...encode,
      grid: largeGrid,
      model: largeModel,
      tileSize: 64,
      batchSize: 4096,
      maximumIterations: 128,
      band: {...encode.band, storage: {kind: 'buffer', values: view('float32', 4096)}},
      denseControls: view('float32', layout.denseControlCount),
      initialWeights: view('float32', layout.parameterCount),
      output: {
        ...encode.output,
        encoded: {
          models: view('uint32', layout.modelWordCount),
          validity: view('uint32', layout.validityWordCount)
        },
        reconstruction: {values: view('float32', 4096), validity: view('uint32', 4096)},
        error: {
          ...encode.output.error,
          tiles: {
            metrics: view('float32x4', 1),
            counts: view('uint32x4', 1),
            diagnostics: view('uint32x4', 1)
          }
        }
      }
    };
    const before = getAuditResourceCounts(context);
    expect(() => new GPURasterNeuralTileCodec(props)).toThrow(
      /^raster-neural-tile-codec maximumIterations and batchSize logical fit scratch byteLength.*536870912/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    expect(() => new GPURasterNeuralTileCodec({...props, maximumIterations: 1})).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('accepts status metadata and rejects destinations installed by a supported getter', () => {
  const {context, encode, decode} = createProps();
  try {
    const codecStatus = {...decode.output.status, label: 'preview'};
    const reportStatus = {...encode.output.error.status, label: 'preview'};
    expect(
      () =>
        new GPURasterNeuralTileCodec({...decode, output: {...decode.output, status: codecStatus}})
    ).not.toThrow();
    const error = {...encode.output.error, status: reportStatus};
    expect(
      () => new GPURasterNeuralTileCodec({...encode, output: {...encode.output, error}})
    ).not.toThrow();
    const unexpected = context.view('uint32', 1);
    Object.defineProperty(codecStatus, 'complete', {
      get: () => {
        Object.assign(codecStatus, {overflow: unexpected});
        return decode.output.status.complete;
      }
    });
    Object.defineProperty(reportStatus, 'complete', {
      get: () => {
        Object.assign(reportStatus, {overflow: unexpected});
        return encode.output.error.status.complete;
      }
    });
    expect(
      () =>
        new GPURasterNeuralTileCodec({...decode, output: {...decode.output, status: codecStatus}})
    ).toThrow(/^raster-neural-tile-codec output.status.overflow was added or removed/);
    expect(
      () => new GPURasterNeuralTileCodec({...encode, output: {...encode.output, error}})
    ).toThrow(/^raster-neural-tile-codec output.error.status.overflow was added or removed/);
  } finally {
    context.device.destroy();
  }
});

it('uses the same accepted invertible grid in layout and encode, and preserves identity-resolution metadata', () => {
  const {context, encode, decode} = createProps();
  try {
    const delta = 2 ** -27;
    const source: GPURasterMetadata = {
      ...grid,
      affine: [1 + delta, 1, 0, 1, 1 - delta, 0],
      level: 2,
      levelZeroOrigin: [128, 64]
    };
    const layout = getGPURasterNeuralTileCodecLayout(source, model, 2);
    const codec = new GPURasterNeuralTileCodec({...encode, grid: source});
    expect(codec.layout).toEqual(layout);
    const identity = new GPURasterNeuralTileCodec({
      ...decode,
      grid: source,
      resolution: {width: source.width, height: source.height}
    });
    expect(identity.outputGrid).toMatchObject({
      affine: source.affine,
      level: 2,
      levelZeroOrigin: [128, 64]
    });
  } finally {
    context.device.destroy();
  }
});

it('plans compression including padding, validity and shared coefficients, and preserves a sheared point footprint', () => {
  const {context, decode} = createProps();
  try {
    const layout = getGPURasterNeuralTileCodecLayout(grid, model, 2);
    expect(layout).toMatchObject({
      tileColumnCount: 2,
      tileRowCount: 2,
      modelWordsPerTile: 2,
      modelWordCount: 8,
      validityWordCount: 1,
      sourceByteLength: 36,
      encodedByteLength: 56,
      ratio: 36 / 56
    });
    const output = {
      values: context.view('float32', 36),
      validity: context.view('uint32', 36),
      status: decode.output.status
    };
    const resolution = {width: 6, height: 6};
    const codec = new GPURasterNeuralTileCodec({...decode, output, resolution});
    resolution.width = 1;
    expect(codec.outputGrid).toMatchObject({
      width: 6,
      height: 6,
      affine: [1.5, 0.25, 99.125, -0.125, -1, 500.5625]
    });
    expect(getGPURasterNeuralTileCodecTimeParameterValues(2, 6, 3)).toEqual(
      Float32Array.of(2, 6, 3)
    );
  } finally {
    context.device.destroy();
  }
});

it('declares signed packing, a neighbour seed, halo reconstruction and report within the node estimate', () => {
  const {context, encode} = createProps();
  try {
    const codec = new GPURasterNeuralTileCodec(encode);
    encode.maximumIterations = 128;
    encode.warmStart = undefined;
    const nodes = codec.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(codec.estimatedCommandNodeCount);
    expect(new Set(nodes.map(node => node.id)).size).toBe(nodes.length);
    const source = getGPUCommandNodeKernelSources(
      nodes.filter(node => /-(crop|warm-start|pack|classify|blend|encode-status)$/.test(node.id))
    )
      .map(kernel => kernel.source)
      .join('\n');
    expect(source).toContain('bitcast<u32>(signedCode) & 255u');
    expect(source).toContain('magnitudeBits >= 0x00800000u');
    expect(source).toContain('invalidSeed[invalidSeedOffset] == 0u');
    expect(source).toContain('horizontal * vertical');
    expect(source).toContain('reportComplete[reportCompleteOffset] == 1u');
  } finally {
    context.device.destroy();
  }
});

it('gives the analytic Adam update, signed packed bytes, four-way seams and endpoint NoData semantics', () => {
  const valid = Uint32Array.of(1, 1, 1);
  const trained = fitConstantFeatureTiles(
    {width: 3, height: 1},
    2,
    1,
    Float32Array.of(2, 2, 2),
    valid,
    'neighbor'
  );
  expect(trained.models[0]).toEqual([Math.fround(4 / 5), 0, Math.fround(4 / 5)]);
  expect(trained.models[1]?.[0]).toBeCloseTo(0.8 + 0.8 / 1.8, 6);
  expect(packReferenceSlice({models: [[-4, 1, 2]], validity: valid})).toEqual({
    models: Uint32Array.of(0x40800000, 0x00402081),
    validity: Uint32Array.of(7)
  });
  expect(packReferenceModel([2 ** -126, 2 ** -127])).toEqual(Uint32Array.of(0x00800000, 0x7f));
  const corners = decodeReferenceSlice({width: 4, height: 4}, {width: 3, height: 3}, 2, 1, {
    models: [
      [0, 0, 0],
      [0, 0, 4],
      [0, 0, 8],
      [0, 0, 16]
    ],
    validity: new Uint32Array(16).fill(1)
  });
  expect(corners[4]).toBe(7);
  expect([corners[0], corners[2], corners[6], corners[8]]).toEqual([0, 4, 8, 16]);
  expect(interpolateReference([2, NaN], [NaN, 4], 0)).toEqual([2, NaN]);
  expect(interpolateReference([2, NaN], [NaN, 4], 0.5)).toEqual([NaN, NaN]);
});
