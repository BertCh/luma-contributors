// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPURasterStructureTensorParameterValues,
  GPURasterStructureTensor,
  GPURasterStructureTensorOperation,
  GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH,
  MAXIMUM_STRUCTURE_TENSOR_CORNER_SUPPRESSION_RADIUS,
  MAXIMUM_STRUCTURE_TENSOR_INTEGRATION_SIGMA,
  type GPURasterStructureTensorProps
} from '../../../src/raster-analysis/structure-tensor/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeStructureTensorReference,
  makeStructureTensorGrid,
  makeStructureTensorValues
} from './structure-tensor-reference';

function makeFixture(width = 21, height = 17) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(
    format: Format,
    length = width * height
  ) => createTransientView(graph, `structure-tensor-${serial++}`, format, length);
  const props = {
    id: 'tensor-test',
    grid: makeStructureTensorGrid(width, height),
    input: {
      id: 'source',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32')},
      validity: view('uint32')
    },
    parameters: view('float32', GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH),
    output: {
      tensor: view('float32x3'),
      eigenvalues: view('float32x2'),
      coherence: view('float32'),
      orientation: view('float32'),
      harrisResponse: view('float32'),
      validity: view('uint32'),
      corners: {
        ids: view('uint32', 4),
        status: {
          count: view('uint32', 1),
          requiredCount: view('uint32', 1),
          overflow: view('uint32', 1)
        }
      }
    }
  } satisfies GPURasterStructureTensorProps;
  return {graph, device, view, props: props as typeof props & GPURasterStructureTensorProps};
}

it('packs the inverse transpose and thresholds, validating their float32 limits', () => {
  const grid = makeStructureTensorGrid(9, 11, [2, 1, 50, 1, -3, 75]);
  const backing = new Float32Array(7).fill(99);
  expect(
    getGPURasterStructureTensorParameterValues({harrisK: 0.25, minimumResponse: -2}, grid, backing)
  ).toBe(backing);
  expect(Array.from(backing)).toEqual([3 / 7, 1 / 7, 1 / 7, -2 / 7, 0.25, -2, 99].map(Math.fround));
  expect(() => getGPURasterStructureTensorParameterValues({harrisK: 1.1}, grid)).toThrow(
    /^GPURasterStructureTensor harrisK.*\[0, 1\]/
  );
  expect(() =>
    getGPURasterStructureTensorParameterValues({minimumResponse: Infinity}, grid)
  ).toThrow(/^GPURasterStructureTensor minimumResponse.*finite/);
  expect(() => getGPURasterStructureTensorParameterValues({}, grid, new Float32Array(5))).toThrow(
    /^GPURasterStructureTensor target must hold 6/
  );
});

it('refuses invalid dimensions, affine, context and named shape options at construction', () => {
  const {device, props} = makeFixture();
  try {
    const cases: [Partial<GPURasterStructureTensorProps>, RegExp][] = [
      [{grid: {...props.grid, width: 0}}, /grid.width.*\[1, 65535\]/],
      [{grid: {...props.grid, height: 65536}}, /grid.height.*\[1, 65535\]/],
      [{grid: {...props.grid, width: 65535, height: 65535}}, /grid cell count.*1073741824/],
      [{grid: {...props.grid, affine: [1, 2, 0, 2, 4, 0]}}, /grid.affine.*nonzero determinant/],
      [
        {grid: {...props.grid, affine: [1, 1, 0, 1, 1 + 2 ** -30, 0]}},
        /grid.affine.*nonsingular in float32/
      ],
      [{cellSizeMode: 'geographic'}, /cellSizeMode must be uniform/],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
        /does not support longitude-latitude coordinates/
      ],
      [
        {gradientOperator: 'scharr' as never},
        /gradientOperator must be sobel or central-difference/
      ],
      [{integrationSigma: -0.5}, /integrationSigma.*\[0, 8\]/],
      [{integrationSigma: 9}, /integrationSigma.*\[0, 8\]/],
      [{boundaryMode: 'wrap' as never}, /boundaryMode must be nearest or reflect/],
      [{cornerSuppressionRadius: 1.5}, /cornerSuppressionRadius.*\[0, 8\]/],
      [{cornerResponse: 'invalid' as never}, /cornerResponse must be harris or shi-tomasi/]
    ];
    for (const [overrides, message] of cases) {
      expect(() => new GPURasterStructureTensor({...props, ...overrides})).toThrow(
        new RegExp(`^tensor-test ${message.source}`)
      );
    }
  } finally {
    device.destroy();
  }
});

it('validates packed values, output rows, corner status and aliasing before graph declaration', () => {
  const {device, graph, view, props} = makeFixture();
  const {input, output} = props;
  const {corners} = output;
  const count = props.grid.width * props.grid.height;
  try {
    const cases: [Partial<GPURasterStructureTensorProps>, RegExp][] = [
      [
        {input: {...input, validity: view('uint32', 1)}},
        /input source validity.*one flag per pixel/
      ],
      [{input: {...input, noDataValue: Infinity}}, /input source nodata.*float32 value or NaN/],
      [{input: {...input, scale: 1e50}}, /input.scale.*finite/],
      [{input: {...input, offset: 1e50}}, /input.offset.*finite/],
      [{parameters: view('float32', 5)}, /parameters must have 6 rows/],
      [{parameters: view('uint32', 6) as never}, /parameters.*packed.*float32/],
      [{output: {...output, tensor: view('float32x3', count - 1)}}, /output.tensor.*357 rows/],
      [
        {output: {...output, eigenvalues: view('float32x3') as never}},
        /output.eigenvalues.*packed.*float32x2/
      ],
      [
        {output: {...output, corners: {...corners, ids: view('uint32', count + 1)}}},
        /output.corners.ids.length.*\[0, 357\]/
      ],
      [
        {
          output: {
            ...output,
            corners: {...corners, status: {...corners.status, count: view('uint32', 2)}}
          }
        },
        /output.corners.status.count.*one uint32 row/
      ],
      [
        {
          output: {
            ...output,
            corners: {...corners, status: {...corners.status, requiredCount: undefined as never}}
          }
        },
        /output.corners.status.requiredCount.*view/
      ],
      [
        {output: {...output, corners: {ids: corners.ids} as never}},
        /output.corners.status must contain count, requiredCount and overflow uint32 views/
      ],
      [
        {
          output: {
            ...output,
            corners: {
              ...corners,
              status: {...corners.status, overflow: view('float32', 1) as never}
            }
          }
        },
        /output.corners.status.overflow.*uint32/
      ],
      [
        {
          output: {
            ...output,
            corners: {...corners, status: {...corners.status, complete: view('uint32', 1)} as never}
          }
        },
        /output.corners.status.complete/
      ],
      [
        {output: {...output, coherence: output.orientation}},
        /outputs must not share buffers.*output.coherence conflicts with output.orientation/
      ],
      [
        {output: {...output, harrisResponse: input.storage.values}},
        /outputs must not share buffers.*output.harrisResponse conflicts with input.storage.values/
      ]
    ];
    for (const [overrides, message] of cases) {
      expect(() => new GPURasterStructureTensor({...props, ...overrides})).toThrow(
        new RegExp(`^tensor-test ${message.source}`)
      );
    }
    const producer = new GPURasterStructureTensor(props);
    expect(() => producer.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      /^tensor-test views must belong to the target graph/
    );
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 4096}
    });
    expect(() => producer.getCommandNodes(graph)).toThrow(
      /^tensor-test grid tensor scratch needs 5712 bytes in one binding \(limit 4096\)/
    );
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 16384, maxBufferSize: 4096}
    });
    expect(() => producer.getCommandNodes(graph)).toThrow(
      /^tensor-test grid tensor scratch byteLength.*4096/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots shape and output maps and audits the maximum neighborhood shaders', () => {
  const {device, graph, props, view} = makeFixture();
  try {
    props.integrationSigma = MAXIMUM_STRUCTURE_TENSOR_INTEGRATION_SIGMA;
    props.cornerSuppressionRadius = MAXIMUM_STRUCTURE_TENSOR_CORNER_SUPPRESSION_RADIUS;
    props.cornerResponse = 'shi-tomasi';
    const producer = new GPURasterStructureTensor(props);
    props.integrationSigma = 0;
    props.cornerSuppressionRadius = 0;
    props.cornerResponse = 'harris';
    props.grid.width = 1;
    props.output.corners.status.count = view('uint32', 2);
    const nodes = producer.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get('tensor-test-integrate-horizontal')).toContain('const RADIUS: i32 = 32i;');
    expect(sources.get('tensor-test-mark-corners')).toContain(
      'const SUPPRESSION_RADIUS: i32 = 8i;'
    );
    expect(sources.get('tensor-test-mark-corners')).toContain('2u * cell + 1u');
    expect(sources.get('tensor-test-integrate-vertical')).toContain(
      'finishTensorIntegration(weightedTerms.x, weight)'
    );
    expect(sources.get('tensor-test-metrics')).toContain('guardedAtan2(twiceCross, difference)');
    expect(sources.get('tensor-test-metrics')).toContain('tensorFitsFloat32(response)');
    expect(sources.get('tensor-test-validate-basis')).toContain(
      'multiplyUint32Wide(first.x, fourth.x)'
    );
    expect(sources.get('tensor-test-products')).toContain('const SOBEL: bool = true;');
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('validates sampled texture usage and omits smoothing and scatter when their work is empty', () => {
  const {device, graph, props, view} = makeFixture();
  try {
    const makeBand = (usage: number) => ({
      id: 'texture-band',
      format: 'uint32' as const,
      noDataValue: 1073741825,
      storage: {
        kind: 'texture' as const,
        view: graph.createTextureView(
          graph.createTransientTexture({
            id: `input-texture-${usage}`,
            format: 'r32uint',
            width: props.grid.width,
            height: props.grid.height,
            usage
          }),
          {mipLevelCount: 1, arrayLayerCount: 1}
        )
      }
    });
    expect(
      () => new GPURasterStructureTensor({...props, input: makeBand(Texture.COPY_DST)})
    ).toThrow(/^tensor-test input.storage.view.texture.usage must include Texture.SAMPLE/);
    const producer = new GPURasterStructureTensor({
      ...props,
      input: makeBand(Texture.SAMPLE),
      integrationSigma: 0,
      gradientOperator: 'central-difference',
      output: {...props.output, corners: {...props.output.corners, ids: view('uint32', 0)}}
    });
    const nodes = producer.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
    expect(sources.has('tensor-test-integrate-horizontal')).toBe(false);
    expect(sources.has('tensor-test-integrate-vertical')).toBe(false);
    expect(sources.has('tensor-test-scatter-corners')).toBe(false);
    expect(sources.has('tensor-test-publish-corners')).toBe(true);
    expect(sources.get('tensor-test-gather-native')).toContain('texture_2d<u32>');
    expect(sources.get('tensor-test-products')).toContain('value != 1073741825u');
    expect(sources.get('tensor-test-products')).toContain(
      'f32(max(forwardKey, backwardKey) - min(forwardKey, backwardKey))'
    );
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('declares packed mixed-graph ports including a zero-capacity corner list', () => {
  const props = {
    grid: makeStructureTensorGrid(5, 4),
    input: {id: 'band', values: 'pixels', validity: 'mask', format: 'sint32' as const},
    parameters: 'frame',
    output: {
      tensor: 'tensor',
      eigenvalues: 'eigenvalues',
      coherence: 'coherence',
      orientation: 'orientation',
      harrisResponse: 'harris',
      validity: 'valid',
      corners: {
        ids: 'ids',
        capacity: 0,
        status: {count: 'packedCount', requiredCount: 'required', overflow: 'overflow'}
      }
    }
  };
  const operation = new GPURasterStructureTensorOperation(props);
  expect(operation.inputs).toEqual({values: 'pixels', inputValidity: 'mask', parameters: 'frame'});
  expect(operation.outputs['tensor']).toEqual({value: 'tensor', format: 'float32x3', length: 20});
  expect(operation.outputs['cornerIds']).toEqual({value: 'ids', format: 'uint32', length: 0});
  expect(
    () =>
      new GPURasterStructureTensorOperation({
        ...props,
        output: {...props.output, validity: 'pixels'}
      })
  ).toThrow(/^GPURasterStructureTensor outputs.validity.*no other port uses/);
  expect(
    () =>
      new GPURasterStructureTensorOperation({
        ...props,
        output: {...props.output, corners: {ids: 'ids', capacity: 0} as never}
      })
  ).toThrow(
    /^GPURasterStructureTensor output.corners.status must contain count, requiredCount and overflow graph value names/
  );
  operation.destroy();
});

it('matches the documented scikit-image raw-Sobel impulse tensor in row/column order', () => {
  const grid = makeStructureTensorGrid(5, 5);
  const values = makeStructureTensorValues(5, 5, (column, row) =>
    Number(column === 2 && row === 2)
  );
  const result = computeStructureTensorReference({grid, values, integrationSigma: 0.1});
  const expectedColumnSquares = [
    0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 4, 0, 4, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0
  ];
  for (let cell = 0; cell < 25; cell++) {
    const transposed = (cell % 5) * 5 + Math.floor(cell / 5);
    expect(result.tensor[cell * 3]).toBe(expectedColumnSquares[cell]);
    expect(result.tensor[cell * 3 + 2]).toBe(expectedColumnSquares[transposed]);
  }
  expect(result.tensor[3 * 6 + 1]).toBe(1);
  expect(result.tensor[3 * 8 + 1]).toBe(-1);
  expect(Array.from(result.eigenvalues.slice(12, 14))).toEqual([2, 0]);
  expect(result.harrisResponse[6]).toBeCloseTo(-0.2);
});

it('uses calibrated intensity units for a native uint32 Sobel ramp', () => {
  const grid = makeStructureTensorGrid(3, 3);
  const values = Uint32Array.of(0, 1, 2, 0, 1, 2, 0, 1, 2);
  const scene = {grid, integrationSigma: 0, harrisK: 0};
  const raw = computeStructureTensorReference({...scene, values});
  expect(raw.tensor[12]).toBe(64);
  const calibrated = computeStructureTensorReference({...scene, values, scale: 2, offset: 10});
  const physicalValues = Float32Array.from(values, value => 2 * value + 10);
  const floating = computeStructureTensorReference({...scene, values: physicalValues});
  expect(calibrated.tensor[12]).toBe(256);
  expect(calibrated.tensor).toEqual(floating.tensor);
});

it('recovers the known world gradient of a ramp through a nonsymmetric affine', () => {
  const grid = makeStructureTensorGrid(13, 13, [2, 1, 100, 0, 1, 200]);
  const values = makeStructureTensorValues(13, 13, (column, row) => 2 * column + 3 * row);
  const result = computeStructureTensorReference({
    grid,
    values,
    gradientOperator: 'central-difference'
  });
  const center = 6 * 13 + 6;
  const expected = [1, 2, 4];
  expected.forEach((value, index) =>
    expect(result.tensor[3 * center + index]).toBeCloseTo(value, 12)
  );
  expect(result.eigenvalues[2 * center]).toBeCloseTo(5, 12);
  expect(result.eigenvalues[2 * center + 1]).toBeCloseTo(0, 12);
  expect(result.coherence[center]).toBeCloseTo(1, 12);
  expect(result.orientation[center]).toBeCloseTo(Math.atan(2), 12);
  expect(result.harrisResponse[center]).toBeCloseTo(-1.25, 7);
});

it('distinguishes half-sample reflection from nearest and renormalizes around a missing stencil', () => {
  const grid = makeStructureTensorGrid(4, 1);
  const values = [0, 1, 4, 9];
  const options = {
    grid,
    values,
    gradientOperator: 'central-difference' as const,
    integrationSigma: 0.5
  };
  const firstWeight = Math.exp(-2);
  const secondWeight = Math.exp(-8);
  const normalizer = 1 + 2 * (firstWeight + secondWeight);
  const result = computeStructureTensorReference(options);
  const nearest = computeStructureTensorReference({...options, boundaryMode: 'nearest'});
  expect(result.tensor[0]).toBeCloseTo(
    (0.25 * (1 + firstWeight) + 4 * (firstWeight + secondWeight) + 16 * secondWeight) / normalizer,
    12
  );
  expect(result.tensor[0] - nearest.tensor[0]).toBeCloseTo(
    ((4 - 0.25) * secondWeight) / normalizer,
    12
  );
  const missing = computeStructureTensorReference({...options, validity: [1, 1, 0, 1]});
  expect(Array.from(missing.validity)).toEqual([1, 0, 0, 0]);
  expect(missing.tensor[0]).toBeCloseTo(0.25, 12);
  expect(missing.harrisResponse[1]).toBeNaN();
});

it('keeps a symmetric blob isotropic and gives a constant field finite zeros', () => {
  const grid = makeStructureTensorGrid(15, 15);
  const center = 7 * 15 + 7;
  const blob = makeStructureTensorValues(15, 15, (column, row) =>
    Math.max(0, 25 - (column - 7) ** 2 - (row - 7) ** 2)
  );
  const blobResult = computeStructureTensorReference({grid, values: blob});
  expect(blobResult.eigenvalues[2 * center]).toBeGreaterThan(100);
  expect(blobResult.eigenvalues[2 * center]).toBeCloseTo(
    blobResult.eigenvalues[2 * center + 1],
    10
  );
  expect(blobResult.coherence[center]).toBeCloseTo(0, 14);
  expect(blobResult.harrisResponse[center]).toBeGreaterThan(0);

  const constant = new Float32Array(225).fill(0.1);
  const result = computeStructureTensorReference({grid, values: constant, cornerCapacity: 2});
  for (const column of [
    result.tensor,
    result.eigenvalues,
    result.coherence,
    result.orientation,
    result.harrisResponse
  ]) {
    expect(column.every(value => value === 0)).toBe(true);
  }
  expect(result.validity.every(value => value === 1)).toBe(true);
  expect(result.corners).toEqual({ids: [], count: 0, requiredCount: 0, overflow: 0});
  expect(
    computeStructureTensorReference({
      grid,
      values: constant,
      minimumResponse: -1,
      cornerCapacity: 2
    }).corners
  ).toEqual({ids: [0], count: 1, requiredCount: 1, overflow: 0});
  expect(
    computeStructureTensorReference({
      grid,
      values: constant,
      minimumResponse: -1,
      cornerCapacity: 2,
      cornerSuppressionRadius: 0
    }).corners
  ).toEqual({ids: [0, 1], count: 2, requiredCount: 225, overflow: 1});
});

it('distinguishes a checkerboard junction from a straight edge or a flat cell', () => {
  const grid = makeStructureTensorGrid(17, 17);
  const values = makeStructureTensorValues(
    17,
    17,
    (column, row) => Math.sign(column - 8) * Math.sign(row - 8)
  );
  const result = computeStructureTensorReference({grid, values, cornerCapacity: 4});
  const center = 8 * 17 + 8;
  const edge = 8 * 17 + 2;
  expect(result.eigenvalues[2 * center + 1]).toBeGreaterThan(5);
  expect(result.eigenvalues[2 * edge + 1]).toBe(0);
  expect(result.harrisResponse[center]).toBeGreaterThan(0);
  expect(result.harrisResponse[edge]).toBeLessThan(0);
  expect(result.harrisResponse[0]).toBe(0);
  expect(result.corners.ids).toContain(center);
  for (const [cornerResponse, ids] of [
    ['harris', []],
    ['shi-tomasi', [center]]
  ] as const) {
    expect(
      computeStructureTensorReference({
        grid,
        values,
        cornerCapacity: 3,
        minimumResponse: 1,
        harrisK: 0.5,
        boundaryMode: 'reflect',
        cornerResponse
      }).corners.ids
    ).toEqual(ids);
  }
});

it('uses packed sample and setting precision at the Float64 oracle boundary', () => {
  const grid = makeStructureTensorGrid(3, 1);
  const values = Float32Array.of(0.1, 0.1, 0.1);
  const scene = {grid, values, cornerCapacity: 1};
  const noPeaks = {ids: [], count: 0, requiredCount: 0, overflow: 0};
  const roundedThreshold = computeStructureTensorReference({...scene, minimumResponse: -1e-50});
  expect(roundedThreshold.corners).toEqual(noPeaks);
  expect(Array.from(roundedThreshold.validity)).toEqual([1, 1, 1]);
  const packedNodata = computeStructureTensorReference({
    ...scene,
    noDataValue: 0.1,
    minimumResponse: -1
  });
  expect(packedNodata.corners).toEqual(noPeaks);
  expect(Array.from(packedNodata.validity)).toEqual([0, 0, 0]);
});

it('preserves a rank-one outer product, checks overflow and retains a very small second eigenvalue', () => {
  const grid = makeStructureTensorGrid(3, 3);
  const values = makeStructureTensorValues(3, 3, (column, row) => 7 * column + 10 * row);
  const pointwise = {
    grid,
    values,
    integrationSigma: 0,
    gradientOperator: 'central-difference' as const,
    cornerCapacity: 1,
    harrisK: 0
  };
  const rankOne = computeStructureTensorReference(pointwise);
  expect(Array.from(rankOne.tensor.slice(12, 15))).toEqual([49, 70, 100]);
  expect(Array.from(rankOne.eigenvalues.slice(8, 10))).toEqual([149, 0]);
  expect(rankOne.harrisResponse[4]).toBe(0);
  expect(rankOne.corners.requiredCount).toBe(0);

  const overflow = computeStructureTensorReference({
    ...pointwise,
    values: makeStructureTensorValues(3, 3, column => column * 2 ** 34),
    harrisK: 0.05
  });
  expect(Array.from(overflow.validity.slice(3, 6))).toEqual([1, 0, 1]);
  expect(overflow.tensor[12]).toBeNaN();
  expect(overflow.harrisResponse[4]).toBeNaN();

  const anisotropic = computeStructureTensorReference({
    ...pointwise,
    integrationSigma: 1,
    grid: makeStructureTensorGrid(11, 11, [2 ** -50, 0, 0, 0, 2 ** 30, 0]),
    values: makeStructureTensorValues(11, 11, (column, row) => Number(column === 5 && row === 5))
  });
  const [tensorXX, tensorXY, tensorYY] = anisotropic.tensor.slice(180, 183);
  expect(tensorXY).toBe(0);
  expect(tensorYY / tensorXX).toBe(2 ** -160);
  expect(anisotropic.eigenvalues[121]).toBe(tensorYY);
  expect(anisotropic.harrisResponse[60]).toBe(tensorXX * tensorYY);
  expect(anisotropic.harrisResponse[60]).toBeGreaterThan(0);
});

it('reports outer-product overflow across the Gaussian window', () => {
  const result = computeStructureTensorReference({
    grid: makeStructureTensorGrid(13, 1),
    values: makeStructureTensorValues(13, 1, column => (column === 6 ? 2 ** 65 : 0)),
    gradientOperator: 'central-difference',
    harrisK: 0
  });
  expect(Array.from(result.validity)).toEqual([1, ...Array(11).fill(0), 1]);
  expect(result.tensor[18]).toBeNaN();
  expect(result.tensor[0]).toBe(0);
});

it('shows why an ordered float32 Sobel sum and sample-first calibration can lose precision', () => {
  const constant = Math.fround(0.1);
  const orderedVerticalSum = [-1, -2, -1, 1, 2, 1].reduce(
    (sum, coefficient) => Math.fround(sum + Math.fround(coefficient * constant)),
    0
  );
  expect(orderedVerticalSum).toBe(-(2 ** -27));
  expect(Math.fround(2 ** 26 + 2)).toBe(2 ** 26);
  expect(Math.fround(2 ** 30 + 2)).toBe(2 ** 30);
  const grid = makeStructureTensorGrid(3, 1);
  for (const source of [
    {values: Float32Array.of(0, 1, 2), offset: 2 ** 26},
    {values: Uint32Array.of(2 ** 30, 2 ** 30 + 1, 2 ** 30 + 2)}
  ]) {
    const result = computeStructureTensorReference({
      ...source,
      grid,
      gradientOperator: 'central-difference',
      integrationSigma: 0
    });
    expect(Array.from(result.tensor.slice(3, 6))).toEqual([1, 0, 0]);
  }
});
