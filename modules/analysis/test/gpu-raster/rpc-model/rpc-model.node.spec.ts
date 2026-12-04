// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createRPC00BReference,
  getGPURPC00BParameterValues,
  GPURPC00BForward,
  GPU_RPC00B_MAXIMUM_POSITION_COUNT,
  GPU_RPC00B_PARAMETER_LENGTH,
  normalizeRPC00BGround,
  type GPURPC00BForwardProps,
  type RPC00BForwardOptions,
  type RPC00BModel
} from '../../../src/raster-analysis/rpc-model/index';
import {RPC00BTransform} from '../../../src/raster-analysis/rpc-transform/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  BASIS_POINT,
  BASIS_VALUES,
  DENOMINATOR_MODEL,
  EXACT_POLE_MODEL,
  EXACT_POLE_POINT,
  LINEAR_PRECISION_IMAGE_ORIGIN,
  LINEAR_PRECISION_MODEL,
  LINEAR_PRECISION_POINTS,
  makeRPCCoefficients,
  makeUnitRPCModel,
  NEAR_DENOMINATOR_ROOT,
  PINHOLE_GDAL_POINTS,
  PINHOLE_IMAGE_ORIGIN,
  PINHOLE_MODEL,
  RELATIVE_TOLERANCE_MODEL,
  RELATIVE_TOLERANCE_POINT,
  ROUNDED_POLE_MODEL,
  ROUNDED_POLE_POINT
} from './rpc-model-oracle';

it('evaluates every RPC00B coefficient slot in the numerator and denominator', () => {
  for (const [termIndex, expected] of BASIS_VALUES.entries()) {
    const oneHot = makeRPCCoefficients({[termIndex]: 1});
    const evaluate = createRPC00BReference({
      ...makeUnitRPCModel(),
      lineNumerator: oneHot,
      sampleNumerator: makeRPCCoefficients({0: 1}),
      sampleDenominator: oneHot
    });
    const result = evaluate(BASIS_POINT);
    expect(result.validity, `coefficient ${termIndex}`).toBe(1);
    expect(result.lineSample[0], `numerator coefficient ${termIndex}`).toBe(expected);
    expect(result.lineSample[1], `denominator coefficient ${termIndex}`).toBe(1 / expected);
  }
});

it('matches binary64 forward GDAL corner coordinates and removes half a pixel for center indices', () => {
  const evaluateCorners = createRPC00BReference(PINHOLE_MODEL, {pixelInterpretation: 'area'});
  const evaluateCenters = createRPC00BReference(PINHOLE_MODEL, {imageOrigin: PINHOLE_IMAGE_ORIGIN});
  for (const {ground, normalized, corner} of PINHOLE_GDAL_POINTS) {
    expect(normalizeRPC00BGround(PINHOLE_MODEL, ground)).toEqual(normalized);
    const absolute = evaluateCorners(ground);
    const local = evaluateCenters(ground);
    expect(absolute.validity).toBe(1);
    expect(local.validity).toBe(1);
    for (const axis of [0, 1]) {
      expect(Math.abs(absolute.lineSample[axis] - corner[axis])).toBeLessThan(3e-11);
      expect(
        Math.abs(local.lineSample[axis] - (corner[axis] - PINHOLE_IMAGE_ORIGIN[axis] - 0.5))
      ).toBeLessThan(3e-11);
    }
  }
  expect(
    normalizeRPC00BGround({...PINHOLE_MODEL, groundOffset: [179.75, 35, 512]}, [-179.75, 35, 512])
  ).toEqual([4, 0, 0]);
  expect(
    normalizeRPC00BGround({...PINHOLE_MODEL, groundOffset: [-179.75, 35, 512]}, [179.75, 35, 512])
  ).toEqual([-4, 0, 0]);
});

it('keeps binary64 pixel-center displacements when the image offset equals the tile origin', () => {
  const imageOrigin = [40000, 40000] as const;
  const model = {...makeUnitRPCModel(), imageOffset: imageOrigin};
  const ground = [-(2 ** -39), 2 ** -40, 0] as const;
  const expected = {lineSample: [2 ** -40, -(2 ** -39)], validity: 1};
  const reference = createRPC00BReference(model, {imageOrigin})(ground);
  expect(reference).toEqual(expected);
  expect(reference).toEqual(new RPC00BTransform({model, imageOrigin}).geographicToPixel(ground));
});

it('rejects poles in either denominator, including near-cancellation of either sign', () => {
  const evaluate = createRPC00BReference(DENOMINATOR_MODEL);
  for (const point of [
    [-1, 0, 0],
    [0, 1, 0],
    [NEAR_DENOMINATOR_ROOT, 0, 0],
    [-1 - 2 ** -22, 0, 0],
    [NaN, 0, 0],
    [0, 0, Infinity]
  ] as const) {
    expect(evaluate(point)).toEqual({lineSample: [NaN, NaN], validity: 0});
  }
  expect(evaluate([-2, 2, 0])).toEqual({lineSample: [-2, 3], validity: 1});
  expect(
    createRPC00BReference(DENOMINATOR_MODEL, {denominatorTolerance: 0})([
      NEAR_DENOMINATOR_ROOT,
      0,
      0
    ])
  ).toEqual({lineSample: [2 ** 23, -3], validity: 1});
});

it('packs local numerator coefficients before float32 rounding and handles scaled denominators', () => {
  const pack = getGPURPC00BParameterValues(PINHOLE_MODEL, {imageOrigin: PINHOLE_IMAGE_ORIGIN});
  expect(pack).toHaveLength(121);
  expect(pack[0]).toBe(1 / 2048);
  expect(pack[2]).toBe(625 / 128);
  expect(pack[3]).toBe(-1 / 8192);
  expect(pack[20]).toBe(1);
  expect(pack[23]).toBe(-1 / 4);
  expect(pack[40]).toBe(3 / 4096);
  expect(pack[41]).toBe(-625 / 64);
  expect(pack[60]).toBe(1);
  expect(pack[80]).toBe(Math.fround(1e-6));

  const factor = 2 ** -150;
  const scaledModel: RPC00BModel = {
    ...PINHOLE_MODEL,
    lineNumerator: Array.from(PINHOLE_MODEL.lineNumerator, value => value * factor),
    lineDenominator: Array.from(PINHOLE_MODEL.lineDenominator, value => value * factor)
  };
  expect(getGPURPC00BParameterValues(scaledModel, {imageOrigin: PINHOLE_IMAGE_ORIGIN})).toEqual(
    pack
  );
});

it('packs the linear camera offset in its residual word when different terms cancel', () => {
  const options = {imageOrigin: LINEAR_PRECISION_IMAGE_ORIGIN};
  const packed = getGPURPC00BParameterValues(LINEAR_PRECISION_MODEL, options);
  expect(packed[0]).toBe(-24576);
  expect(packed[2]).toBe(32768);
  expect(packed[81]).toBe(1 / 2048);
  expect(packed[40]).toBe(-16);
  expect(packed[41]).toBe(64);
  expect(packed[101]).toBe(2 ** -21);
  expect(
    createRPC00BReference(LINEAR_PRECISION_MODEL, options)(LINEAR_PRECISION_POINTS[0])
  ).toEqual({lineSample: [1 / 2048, 2 ** -21], validity: 1});
});

it('packs denominators by powers of two and rejects the exact pole with zero tolerance', () => {
  const options = {denominatorTolerance: 0};
  const packed = getGPURPC00BParameterValues(EXACT_POLE_MODEL, options);
  expect(packed.slice(20, 23)).toEqual(Float32Array.of(1 / 4, -7 / 4, 6 / 4));
  // These float32-representable terms sum to zero in the shader's written order.
  expect(packed[20] + packed[21] / 4 + packed[22] / 8).toBe(0);
  expect(createRPC00BReference(EXACT_POLE_MODEL, options)(EXACT_POLE_POINT)).toEqual({
    lineSample: [NaN, NaN],
    validity: 0
  });
});

it('rejects the exact binary64 pole that rounds to an in-bounds GPU candidate', () => {
  expect(
    createRPC00BReference(ROUNDED_POLE_MODEL, {denominatorTolerance: 0})(ROUNDED_POLE_POINT)
  ).toEqual({lineSample: [NaN, NaN], validity: 0});
});

it('rejects cancellation above the absolute tolerance using the relative threshold', () => {
  // The denominator equals 3 * 2^-21, above 1e-6 but below 1e-6 times the sum 1 + L.
  expect(createRPC00BReference(RELATIVE_TOLERANCE_MODEL)(RELATIVE_TOLERANCE_POINT)).toEqual({
    lineSample: [NaN, NaN],
    validity: 0
  });
});

it('reports invalidity when extreme binary64 polynomial sums overflow at a finite ratio', () => {
  const createScaledReference = (scale: number) => {
    const coefficients = makeRPCCoefficients({0: scale, 1: scale});
    return createRPC00BReference({
      ...makeUnitRPCModel(),
      lineNumerator: coefficients,
      lineDenominator: coefficients
    });
  };
  const point = [1, 0, 0] as const;
  const ordinaryResult = {lineSample: [1, 1], validity: 1};
  expect(createScaledReference(1)(point)).toEqual(ordinaryResult);
  expect(createScaledReference(2 ** 1022)(point)).toEqual(ordinaryResult);
  const evaluate = createScaledReference(2 ** 1023);
  expect(evaluate([0, 0, 0])).toEqual({lineSample: [1, 0], validity: 1});
  // The mathematical ratio is still one at L=1, but its two binary64 products sum to infinity.
  expect(evaluate(point)).toEqual({lineSample: [NaN, NaN], validity: 0});
});

it('snapshots the reference camera and options before evaluation', () => {
  const mutableNumerator = makeRPCCoefficients({0: 2});
  const imageOrigin: [number, number] = [1, 2];
  const evaluate = createRPC00BReference(
    {...makeUnitRPCModel(), lineNumerator: mutableNumerator},
    {imageOrigin}
  );
  mutableNumerator[0] = 7;
  imageOrigin[0] = 10;
  expect(evaluate([0, 0, 0])).toEqual({lineSample: [1, -2], validity: 1});
});

it('reports named model, option and packing limits', () => {
  expect(() => getGPURPC00BParameterValues(null as unknown as RPC00BModel)).toThrow(
    'rpc00b-forward model must be an RPC00B model'
  );
  const badModels: [Partial<RPC00BModel>, string][] = [
    [{groundOffset: [0, Infinity, 0]}, 'groundOffset[1] must be finite'],
    [{groundScale: [1, 0, 1]}, 'groundScale[1] must be finite and greater than zero'],
    [{imageOffset: [NaN, 0]}, 'imageOffset[0] must be finite'],
    [{imageScale: [1, -1]}, 'imageScale[1] must be finite and greater than zero'],
    [{lineNumerator: [1]}, 'lineNumerator must contain exactly 20 values'],
    [
      {lineDenominator: makeRPCCoefficients({})},
      'lineDenominator must contain at least one nonzero coefficient'
    ],
    [
      {sampleDenominator: makeRPCCoefficients({})},
      'sampleDenominator must contain at least one nonzero coefficient'
    ],
    [{sampleNumerator: makeRPCCoefficients({12: NaN})}, 'sampleNumerator[12] must be finite']
  ];
  for (const [partial, message] of badModels) {
    const model = {...makeUnitRPCModel(), ...partial};
    expect(() => createRPC00BReference(model)).toThrow(`rpc00b-forward ${message}`);
    expect(() => getGPURPC00BParameterValues(model)).toThrow(`rpc00b-forward ${message}`);
  }
  const badOptions: [RPC00BForwardOptions, string][] = [
    [{imageOrigin: [0.5, 0]}, 'imageOrigin[0] must be a safe integer'],
    [
      {pixelInterpretation: 'corner' as 'area'},
      'pixelInterpretation must be point (pixel centers) or area'
    ],
    [{denominatorTolerance: 1}, 'denominatorTolerance must be finite in [0, 1)'],
    [
      {denominatorTolerance: 1 - Number.EPSILON},
      'denominatorTolerance must round to zero only for zero input'
    ]
  ];
  for (const [options, message] of badOptions) {
    expect(() => getGPURPC00BParameterValues(PINHOLE_MODEL, options)).toThrow(
      `rpc00b-forward ${message}`
    );
  }
  expect(() => getGPURPC00BParameterValues({...makeUnitRPCModel(), imageScale: [1e40, 1]})).toThrow(
    'rpc00b-forward line local numerator coefficient[2] must be a finite number'
  );
});

function makeGraphProps(graph: GPUCommandGraph, rowCount: number): GPURPC00BForwardProps {
  return {
    positions: createTransientView(graph, 'positions', 'float32x3', rowCount),
    parameters: createTransientView(graph, 'parameters', 'float32', GPU_RPC00B_PARAMETER_LENGTH),
    output: {
      lineSample: createTransientView(graph, 'line-sample', 'float32x2', rowCount),
      validity: createTransientView(graph, 'validity', 'uint32', rowCount)
    }
  };
}

it('refuses mismatched layouts, counts, coordinate spaces and buffer aliases at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeGraphProps(graph, 2);
    const stridedPositions = {...props.positions, byteStride: 16};
    // Only the logical bound is under test. The backing fixture remains two rows.
    const oversizedPositions = {...props.positions, length: GPU_RPC00B_MAXIMUM_POSITION_COUNT + 1};
    const validityOnInput = graph.createDataView(props.positions.buffer, {
      format: 'uint32',
      length: 2
    });
    const validityOnOutput = graph.createDataView(props.output.lineSample.buffer, {
      format: 'uint32',
      length: 2
    });
    const badProps: [Partial<GPURPC00BForwardProps>, string][] = [
      [{positions: undefined}, 'positions must be one packed view'],
      [{positions: stridedPositions}, 'positions must be packed, uint32-aligned float32x3'],
      [
        {positions: oversizedPositions},
        `positions.length must be an integer in [0, ${GPU_RPC00B_MAXIMUM_POSITION_COUNT}]`
      ],
      [
        {
          parameters: createTransientView(
            graph,
            'short-parameters',
            'float32',
            GPU_RPC00B_PARAMETER_LENGTH - 1
          )
        },
        'parameters must have 121 rows'
      ],
      [
        {
          output: {
            ...props.output,
            lineSample: createTransientView(graph, 'short-image', 'float32x2', 1)
          }
        },
        'output.lineSample must have 2 rows'
      ],
      [
        {
          output: {
            ...props.output,
            validity: createTransientView(graph, 'short-validity', 'uint32', 1)
          }
        },
        'output.validity must have 2 rows'
      ],
      [
        {output: {...props.output, validity: validityOnInput}},
        'outputs must not share buffers with inputs: output.validity conflicts with positions'
      ],
      [
        {output: {...props.output, validity: validityOnOutput}},
        'output.lineSample chunk 0 and output.validity chunk 0 aligned binding byte ranges must not overlap'
      ],
      [
        {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
        'spatialContext does not support planar coordinates'
      ]
    ];
    for (const [partial, message] of badProps) {
      expect(() => new GPURPC00BForward({...props, ...partial, id: 'test-camera'})).toThrow(
        `test-camera ${message}`
      );
    }
    const otherGraph = new GPUCommandGraph(device);
    expect(() => new GPURPC00BForward(props).getCommandNodes(otherGraph)).toThrow(
      'rpc00b-forward views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('emits one fixed-degree kernel with snapshotted bindings', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = makeGraphProps(graph, 2);
    const originalValidity = props.output.validity;
    const contributor = new GPURPC00BForward(props);
    props.output.validity = createTransientView(graph, 'alternate-validity', 'uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(1);
    const record = getWGSLKernelNodeRecord(graph, nodes[0].id);
    expect(record?.invocationCount).toBe(2);
    expect(record?.bindings[3].view).toBe(originalValidity);
    expect(record?.source).toContain('termIndex < 20u');
    expect(record?.source).toContain('positionsOffset + 3u * index');
    expect(record?.source).toContain('lineSampleOutOffset + 2u * index');
  } finally {
    device.destroy();
  }
});

it('accepts an empty subview at the end of its buffer and still checks graph ownership', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeGraphProps(graph, 0);
    const positions = graph.createDataView(props.positions.buffer, {
      format: 'float32x3',
      length: 0,
      byteOffset: 12
    });
    const contributor = new GPURPC00BForward({...props, positions});
    expect(contributor.getCommandNodes(graph)).toEqual([]);
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'rpc00b-forward views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});
