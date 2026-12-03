// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPURasterSobel,
  type GPURasterBand,
  type GPURasterBufferBand
} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterStructureTensorParameterValues,
  GPURasterStructureTensor,
  GPURasterStructureTensorOperation,
  GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH,
  type GPURasterStructureTensorProps,
  type GPURasterStructureTensorSettings
} from '../../../src/raster-analysis/structure-tensor/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeStructureTensorReference,
  makeStructureTensorGrid,
  makeStructureTensorValues
} from './structure-tensor-reference';

type Scene = Pick<
  GPURasterStructureTensorProps,
  | 'grid'
  | 'boundaryMode'
  | 'gradientOperator'
  | 'integrationSigma'
  | 'cornerSuppressionRadius'
  | 'cornerResponse'
> & {
  values: Float32Array | Int32Array | Uint32Array;
  validity?: Uint32Array;
  noDataValue?: number;
  scale?: number;
  offset?: number;
  cornerCapacity?: number;
  textureInput?: boolean;
};

function makeFixture(device: Device, scene: Scene, probeSobel?: 'x' | 'y') {
  const {grid, values, validity, noDataValue, scale, offset} = scene;
  const cellCount = grid.width * grid.height;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const inputs = {
    id: 'raster',
    validity:
      validity &&
      importGraphBuffer(
        graph,
        'mask',
        track(createInputBuffer(device, validity)),
        'uint32',
        cellCount
      ),
    noDataValue,
    scale,
    offset
  };
  let texture: Texture | undefined;
  let input: GPURasterBand;
  if (scene.textureInput) {
    const makeTextureView = <Format extends 'r32float' | 'r32uint' | 'r32sint'>(format: Format) => {
      texture = device.createTexture({
        format,
        width: grid.width,
        height: grid.height,
        usage: Texture.SAMPLE | Texture.COPY_DST
      });
      texture.writeData(values);
      return graph.createTextureView(
        graph.importTexture(
          {
            id: 'tensor-input-texture',
            format,
            width: grid.width,
            height: grid.height,
            usage: texture.props.usage
          },
          texture
        ),
        {mipLevelCount: 1, arrayLayerCount: 1}
      );
    };
    input =
      values instanceof Uint32Array
        ? {
            ...inputs,
            format: 'uint32',
            storage: {kind: 'texture', view: makeTextureView('r32uint')}
          }
        : values instanceof Int32Array
          ? {
              ...inputs,
              format: 'sint32',
              storage: {kind: 'texture', view: makeTextureView('r32sint')}
            }
          : {
              ...inputs,
              format: 'float32',
              storage: {kind: 'texture', view: makeTextureView('r32float')}
            };
  } else {
    const buffer = track(createInputBuffer(device, values));
    const makeBand = <Format extends 'float32' | 'sint32' | 'uint32'>(format: Format) => ({
      ...inputs,
      format,
      storage: {
        kind: 'buffer' as const,
        values: importGraphBuffer(graph, 'raster-input', buffer, format, cellCount)
      }
    });
    input =
      values instanceof Uint32Array
        ? makeBand('uint32')
        : values instanceof Int32Array
          ? makeBand('sint32')
          : makeBand('float32');
  }
  const parameters = new GPUParameterBuffer(device, {
    id: 'tensor-parameters',
    format: 'float32',
    length: GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH
  });

  const makeOutput = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(
    id: string,
    format: Format,
    length: number,
    componentCount = 1
  ) => {
    const buffer = track(createOutputBuffer(device, length * componentCount));
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
  };
  const tensor = makeOutput('tensor', 'float32x3', cellCount, 3);
  const eigenvalues = makeOutput('eigenvalues', 'float32x2', cellCount, 2);
  const coherence = makeOutput('coherence', 'float32', cellCount);
  const orientation = makeOutput('orientation', 'float32', cellCount);
  const harrisResponse = makeOutput('harris', 'float32', cellCount);
  const outputValidity = makeOutput('validity', 'uint32', cellCount);
  const corners =
    scene.cornerCapacity === undefined
      ? undefined
      : {
          ids: makeOutput('ids', 'uint32', scene.cornerCapacity),
          count: makeOutput('count', 'uint32', 1),
          requiredCount: makeOutput('required-count', 'uint32', 1),
          overflow: makeOutput('overflow', 'uint32', 1)
        };

  graph.add(
    new GPURasterStructureTensor({
      ...scene,
      input,
      parameters: parameters.importToGraph(graph),
      output: {
        tensor: tensor.view,
        eigenvalues: eigenvalues.view,
        coherence: coherence.view,
        orientation: orientation.view,
        harrisResponse: harrisResponse.view,
        validity: outputValidity.view,
        corners: corners && {
          ids: corners.ids.view,
          status: {
            count: corners.count.view,
            requiredCount: corners.requiredCount.view,
            overflow: corners.overflow.view
          }
        }
      }
    })
  );
  const upstreamDerivative =
    probeSobel && makeOutput('upstream-sobel-values', 'float32', cellCount);
  if (probeSobel && upstreamDerivative && input.storage.kind === 'buffer') {
    new GPURasterSobel({
      width: grid.width,
      height: grid.height,
      input: input as GPURasterBufferBand,
      direction: probeSobel,
      output: upstreamDerivative.view,
      outputValidity: makeOutput('upstream-sobel-validity', 'uint32', cellCount).view
    }).addToGraph(graph);
  }
  const compiled = graph.compile();
  return {
    async run(settings: GPURasterStructureTensorSettings | Float32Array = {}) {
      parameters.write(
        settings instanceof Float32Array
          ? settings
          : getGPURasterStructureTensorParameterValues(settings, grid)
      );
      submitGraph(device, compiled);
      const count = corners ? (await readUint32(corners.count.buffer, 1))[0] : 0;
      return {
        upstreamDerivative: upstreamDerivative
          ? await readFloat32(upstreamDerivative.buffer)
          : undefined,
        tensor: await readFloat32(tensor.buffer),
        eigenvalues: await readFloat32(eigenvalues.buffer),
        coherence: await readFloat32(coherence.buffer),
        orientation: await readFloat32(orientation.buffer),
        harrisResponse: await readFloat32(harrisResponse.buffer),
        validity: await readUint32(outputValidity.buffer),
        corners: corners && {
          ids: count ? await readUint32(corners.ids.buffer, count) : [],
          count,
          requiredCount: (await readUint32(corners.requiredCount.buffer, 1))[0],
          overflow: (await readUint32(corners.overflow.buffer, 1))[0]
        }
      };
    },
    destroy() {
      compiled.destroy();
      parameters.destroy();
      texture?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

type DenseResult = {
  tensor: ArrayLike<number>;
  eigenvalues: ArrayLike<number>;
  coherence: ArrayLike<number>;
  orientation: ArrayLike<number>;
  harrisResponse: ArrayLike<number>;
  validity: ArrayLike<number>;
};

function expectDenseResult(actual: DenseResult, expected: DenseResult) {
  expect(Array.from(actual.validity)).toEqual(Array.from(expected.validity));
  for (const name of ['tensor', 'eigenvalues', 'coherence', 'harrisResponse'] as const) {
    const result = actual[name];
    const reference = expected[name];
    expect(result.length).toBe(reference.length);
    for (let index = 0; index < reference.length; index++) {
      const value = reference[index];
      if (Number.isNaN(value)) {
        expect(result[index], `${name}[${index}]`).toBeNaN();
      } else {
        // Tolerate float32 rounding, including cancellation in a small Harris response.
        const tolerance = name === 'harrisResponse' ? 0.025 : 0.0002;
        expect(Math.abs(result[index] - value), `${name}[${index}]`).toBeLessThanOrEqual(
          tolerance + 0.00004 * Math.abs(value)
        );
      }
    }
  }
  for (let cell = 0; cell < expected.orientation.length; cell++) {
    if (!expected.validity[cell]) {
      expect(actual.orientation[cell]).toBeNaN();
    } else if (expected.coherence[cell] > 1e-4) {
      // Compare the axial angle modulo pi; an isotropic tensor has no identifiable axis.
      expect(
        Math.abs(Math.sin(actual.orientation[cell] - expected.orientation[cell]))
      ).toBeLessThan(0.002);
    } else {
      expect(Number.isFinite(actual.orientation[cell])).toBe(true);
    }
  }
}

async function compareScene(
  device: Device,
  scene: Scene,
  settings: GPURasterStructureTensorSettings = {}
) {
  const fixture = makeFixture(device, scene);
  try {
    const actual = await fixture.run(settings);
    const expected = computeStructureTensorReference({...scene, ...settings});
    expectDenseResult(actual, expected);
    if (scene.cornerCapacity !== undefined) expect(actual.corners).toEqual(expected.corners);
    return actual;
  } finally {
    fixture.destroy();
  }
}

it('maps a central-difference ramp through a nonsymmetric affine', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(13, 13, [2, 1, 100, 0, 1, 200]);
  const values = makeStructureTensorValues(13, 13, (column, row) => 2 * column + 3 * row);
  const scene = {grid, values, gradientOperator: 'central-difference' as const};
  const fixture = makeFixture(device, scene);
  try {
    for (const harrisK of [0.05, 0]) {
      const actual = await fixture.run({harrisK});
      expectDenseResult(actual, computeStructureTensorReference({...scene, harrisK}));
      const center = 6 * 13 + 6;
      expect(actual.coherence[center]).toBeCloseTo(1, 5);
      for (const [component, value] of [1, 2, 4].entries()) {
        expect(actual.tensor[3 * center + component]).toBeCloseTo(value, 5);
      }
      expect(actual.orientation[center]).toBeCloseTo(Math.atan(2), 5);
      expect(actual.harrisResponse[center]).toBeCloseTo(-25 * harrisK, 4);
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps the Sobel residual when opposing outer rows cancel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const amplitude = 2 ** 27;
  const actual = await compareScene(
    device,
    {
      grid: makeStructureTensorGrid(3, 3),
      values: Float32Array.of(-amplitude, 0, amplitude, -0.5, 0, 0.5, amplitude, 0, -amplitude),
      integrationSigma: 0
    },
    {harrisK: 0}
  );
  expect(actual.tensor.slice(12, 15)).toEqual([4, 0, 0]);
  expect(actual.coherence[4]).toBe(1);
  expect(actual.orientation[4]).toBe(0);
});

it('retains a world-gradient component after nearly cancelling affine products', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(3, 3, [1 / 4097, 0, 0, 4096 ** 2 / 4097, 4096, 0]);
  const actual = await compareScene(
    device,
    {
      grid,
      values: makeStructureTensorValues(3, 3, (column, row) => 4097 * column + 4098 * row),
      gradientOperator: 'central-difference',
      integrationSigma: 0
    },
    {harrisK: 0}
  );
  expect(actual.tensor[12]).toBe(1);
  expect(actual.orientation[4]).toBeCloseTo(Math.atan2(4098 / 4096, 1), 5);
});

it('matches the Float64 Sobel reference for a texture-backed isotropic blob', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(15, 15);
  const values = makeStructureTensorValues(15, 15, (column, row) =>
    Math.max(0, 25 - (column - 7) ** 2 - (row - 7) ** 2)
  );
  const actual = await compareScene(device, {grid, values, textureInput: true});
  const center = 7 * 15 + 7;
  expect(actual.coherence[center]).toBeCloseTo(0, 5);
  expect(actual.eigenvalues[2 * center + 1]).toBeGreaterThan(100);
});

it('selects the Shi–Tomasi junction while Harris suppresses it at the same threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(17, 17);
  const values = makeStructureTensorValues(
    17,
    17,
    (column, row) => Math.sign(column - 8) * Math.sign(row - 8)
  );
  for (const [cornerResponse, ids] of [
    ['harris', []],
    ['shi-tomasi', [8 * 17 + 8]]
  ] as const) {
    const actual = await compareScene(
      device,
      {grid, values, boundaryMode: 'reflect', cornerResponse, cornerCapacity: 3},
      {minimumResponse: 1, harrisK: 0.5}
    );
    expect(actual.corners).toEqual({
      ids,
      count: ids.length,
      requiredCount: ids.length,
      overflow: 0
    });
  }
});

it('replays constant tensors and publishes deterministic bounded counts, including zero capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(21, 17);
  const values = new Float32Array(21 * 17).fill(0.1);
  const scene = {grid, values, cornerCapacity: 3, cornerSuppressionRadius: 0};
  const fixture = makeFixture(device, scene);
  try {
    // More than 256 cells forces a hierarchical prefix scan. A zero threshold excludes ties at zero.
    for (const minimumResponse of [-1, 0, -1e-50]) {
      const actual = await fixture.run({minimumResponse});
      const expected = computeStructureTensorReference({...scene, minimumResponse});
      expectDenseResult(actual, expected);
      const allDenseValues = [
        actual.tensor,
        actual.eigenvalues,
        actual.coherence,
        actual.orientation,
        actual.harrisResponse
      ];
      expect(allDenseValues.every(column => column.every(value => value === 0))).toBe(true);
      expect(actual.corners).toEqual(expected.corners);
      if (minimumResponse === -1e-50) {
        expect(actual.corners).toEqual({ids: [], count: 0, requiredCount: 0, overflow: 0});
      }
    }
  } finally {
    fixture.destroy();
  }
  const statusOnly = await compareScene(
    device,
    {...scene, cornerCapacity: 0, cornerSuppressionRadius: 1},
    {minimumResponse: -1}
  );
  expect(statusOnly.corners).toEqual({ids: [], count: 0, requiredCount: 1, overflow: 1});
});

it('renormalizes tensor products near missing data and respects native signed nodata and calibration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(9, 7);
  const values = Int32Array.from(
    makeStructureTensorValues(9, 7, (column, row) => column ** 2 - 2 * row)
  );
  const validity = new Uint32Array(values.length).fill(7);
  validity[3 * 9 + 3] = 0;
  values[9 + 7] = -999;
  for (const boundaryMode of ['nearest', 'reflect'] as const) {
    const actual = await compareScene(device, {
      grid,
      values,
      validity,
      noDataValue: -999,
      scale: 0.25,
      offset: -2,
      boundaryMode,
      gradientOperator: 'central-difference',
      integrationSigma: 0.75
    });
    expect(actual.validity[3 * 9 + 4]).toBe(0);
    expect(actual.validity[3 * 9 + 5]).toBe(1);
  }
});

it('lowers the mixed graph operation and preserves packed world-space results', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(7, 5, [1, 0, 0, 0, -2, 0]);
  const values = makeStructureTensorValues(7, 5, (column, row) => column ** 2 + row);
  const outputs = [
    'tensor',
    'eigenvalues',
    'coherence',
    'orientation',
    'harrisResponse',
    'validity'
  ] as const;
  const operation = new GPURasterStructureTensorOperation({
    grid,
    input: {id: 'source', format: 'float32', values: 'values'},
    parameters: 'frame',
    output: {
      tensor: 'tensor',
      eigenvalues: 'eigenvalues',
      coherence: 'coherence',
      orientation: 'orientation',
      harrisResponse: 'harrisResponse',
      validity: 'validity'
    }
  });
  const actual = await runOperationGraph(device, {
    inputs: {
      values: {format: 'float32', values},
      frame: {format: 'float32', values: getGPURasterStructureTensorParameterValues({}, grid)}
    },
    operations: [operation],
    outputs
  });
  expectDenseResult(
    {
      tensor: actual['tensor'],
      eigenvalues: actual['eigenvalues'],
      coherence: actual['coherence'],
      orientation: actual['orientation'],
      harrisResponse: actual['harrisResponse'],
      validity: actual['validity']
    },
    computeStructureTensorReference({grid, values})
  );
});

it('differentiates before large additive calibration and native uint32 conversion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(3, 1);
  for (const scene of [
    {grid, values: Float32Array.of(0, 1, 2), offset: 2 ** 26},
    {grid, values: Int32Array.of(-2147483648, 0, 2147483647), scale: 2 ** -31},
    {grid, values: Uint32Array.of(2 ** 30, 2 ** 30 + 1, 2 ** 30 + 2)},
    {grid, values: Uint32Array.of(2 ** 30, 2 ** 30 + 1, 2 ** 30 + 2), textureInput: true}
  ]) {
    const actual = await compareScene(device, {
      ...scene,
      integrationSigma: 0,
      gradientOperator: 'central-difference'
    });
    expect(actual.validity[1]).toBe(1);
    expect(actual.tensor.slice(3, 6)).toEqual([1, 0, 0]);
    expect(actual.coherence[1]).toBe(1);
  }
  const actual = await compareScene(device, {
    grid,
    values: Uint32Array.of(2 ** 30, 2 ** 30 + 1, 2 ** 30 + 2),
    noDataValue: 2 ** 30 + 2,
    integrationSigma: 0,
    gradientOperator: 'central-difference'
  });
  expect(actual.validity).toEqual([1, 0, 0]);
});

it('exercises published Sobel on a constant and both precision ramps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(3, 3);
  for (const [values, offset, direction, squaredDerivative] of [
    [new Float32Array(9).fill(0.1), undefined, 'y', 0],
    [makeStructureTensorValues(3, 3, column => column), 2 ** 26, 'x', 64],
    [Uint32Array.from({length: 9}, (_, cell) => 2 ** 30 + (cell % 3)), undefined, 'x', 64]
  ] as const) {
    const scene = {grid, values, offset, integrationSigma: 0};
    const fixture = makeFixture(device, scene, direction);
    try {
      const result = await fixture.run();
      expectDenseResult(result, computeStructureTensorReference(scene));
      expect(result.tensor.slice(12, 15)).toEqual([squaredDerivative, 0, 0]);
      // The native-to-f32 conversion and calibration erase both ramps in the public primitive.
      // A constant's residual can depend on the backend's sum order.
      if (squaredDerivative !== 0) expect(Math.abs(result.upstreamDerivative![4])).toBe(0);
      else expect(Math.abs(result.upstreamDerivative![4])).toBeLessThan(1e-7);
    } finally {
      fixture.destroy();
    }
  }
});

it('publishes exact zero pointwise Harris and Shi–Tomasi for a two-axis ramp', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(5, 5);
  const values = makeStructureTensorValues(5, 5, (column, row) => 7 * column + 10 * row);
  for (const cornerResponse of ['harris', 'shi-tomasi'] as const) {
    const actual = await compareScene(
      device,
      {
        grid,
        values,
        integrationSigma: 0,
        gradientOperator: 'central-difference',
        cornerResponse,
        cornerCapacity: 4
      },
      {harrisK: 0, minimumResponse: 0}
    );
    expect(actual.tensor.slice(36, 39)).toEqual([49, 70, 100]);
    expect(actual.harrisResponse.every(value => value === 0)).toBe(true);
    expect(
      actual.eigenvalues.filter((_, index) => index % 2 === 1).every(value => value === 0)
    ).toBe(true);
    expect(actual.corners).toEqual({ids: [], count: 0, requiredCount: 0, overflow: 0});
  }
});

it('does not promote determinant roundoff into Harris corners on an integrated ramp', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const actual = await compareScene(
    device,
    {
      grid: makeStructureTensorGrid(7, 7),
      values: makeStructureTensorValues(7, 7, (column, row) => 3 * column + 11603 * row),
      integrationSigma: 0.125,
      gradientOperator: 'central-difference',
      cornerCapacity: 49,
      cornerSuppressionRadius: 0
    },
    {harrisK: 0, minimumResponse: 1}
  );
  expect(actual.validity[24]).toBe(1);
  expect(actual.harrisResponse[24]).toBe(0);
  expect(actual.corners).toEqual({ids: [], count: 0, requiredCount: 0, overflow: 0});
});

it('retains the small eigenvalue and representable determinant of an anisotropic impulse', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(11, 11, [2 ** -50, 0, 0, 0, 2 ** 30, 0]);
  const values = makeStructureTensorValues(11, 11, (column, row) =>
    Number(column === 5 && row === 5)
  );
  const actual = await compareScene(
    device,
    {grid, values, gradientOperator: 'central-difference'},
    {harrisK: 0}
  );
  const center = 60;
  const [tensorXX, tensorXY, tensorYY] = actual.tensor.slice(3 * center, 3 * center + 3);
  expect(tensorXY === 0).toBe(true);
  expect(actual.validity[center]).toBe(1);
  expect(actual.harrisResponse[center]).toBeGreaterThan(0);
  expect(actual.harrisResponse[center] / (tensorXX * tensorYY)).toBeCloseTo(1, 5);
  expect(actual.eigenvalues[2 * center + 1]).toBe(tensorYY);
  expect(tensorYY).toBeGreaterThan(0);
});

it('reports outer-product overflow instead of publishing a valid zero in its Gaussian window', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    values: Float32Array.from({length: 13}, (_, cell) => (cell === 6 ? 2 ** 65 : 0)),
    gradientOperator: 'central-difference' as const
  };
  for (const grid of [makeStructureTensorGrid(13, 1), makeStructureTensorGrid(1, 13)]) {
    const smoothed = await compareScene(device, {...scene, grid}, {harrisK: 0});
    expect(smoothed.validity).toEqual([1, ...Array(11).fill(0), 1]);
    expect(smoothed.tensor[18]).toBeNaN();
    expect(smoothed.tensor[0]).toBe(0);
  }
  const pointwise = await compareScene(
    device,
    {...scene, grid: makeStructureTensorGrid(13, 1), integrationSigma: 0},
    {harrisK: 0}
  );
  expect(pointwise.validity.slice(5, 8)).toEqual([0, 1, 0]);
  expect(pointwise.tensor[18]).toBe(0);
});

it('invalidates an overflowing Harris response and clears prior corner status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(3, 1);
  const values = makeStructureTensorValues(3, 1, column => column * 2 ** 34);
  const scene = {
    grid,
    values,
    integrationSigma: 0,
    gradientOperator: 'central-difference' as const,
    cornerCapacity: 1,
    cornerSuppressionRadius: 0
  };
  const fixture = makeFixture(device, scene);
  try {
    const valid = await fixture.run({harrisK: 0, minimumResponse: -1});
    expect(valid.corners).toEqual({ids: [0], count: 1, requiredCount: 3, overflow: 1});
    expect(valid.tensor[3]).toBe(2 ** 68);
    const settings = {harrisK: 0.05, minimumResponse: -1};
    const invalid = await fixture.run(settings);
    expectDenseResult(invalid, computeStructureTensorReference({...scene, ...settings}));
    expect(invalid.validity).toEqual([1, 0, 1]);
    expect(invalid.corners).toEqual({ids: [], count: 0, requiredCount: 0, overflow: 0});
  } finally {
    fixture.destroy();
  }
});

it('rejects singular encoded bases on replay, including equal products beyond float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(3, 1);
  const values = Float32Array.of(0, 1, 2);
  const scene = {
    grid,
    values,
    integrationSigma: 0,
    gradientOperator: 'central-difference' as const,
    cornerCapacity: 1,
    cornerSuppressionRadius: 0
  };
  const fixture = makeFixture(device, scene);
  try {
    const valid = await fixture.run({harrisK: 0, minimumResponse: -1});
    expect(valid.corners).toEqual({ids: [0], count: 1, requiredCount: 3, overflow: 1});
    for (const frameParameters of [
      Float32Array.of(0, 0, 0, 0, 0.05, -1),
      Float32Array.of(2 ** 70, 2 ** 80, 2 ** 60, 2 ** 70, 0, -1),
      Float32Array.of(1, NaN, 0, 1, 0, -1)
    ]) {
      const invalid = await fixture.run(frameParameters);
      expectDenseResult(invalid, computeStructureTensorReference({...scene, frameParameters}));
      expect(invalid.validity).toEqual([0, 0, 0]);
      expect(invalid.corners).toEqual({ids: [], count: 0, requiredCount: 0, overflow: 0});
    }
    // These products round to the same float32, but the exact determinant is -2^-46.
    const frameParameters = Float32Array.of(1 + 2 ** -23, 1, 1, 1 - 2 ** -23, 0, -1);
    const recovered = await fixture.run(frameParameters);
    expectDenseResult(recovered, computeStructureTensorReference({...scene, frameParameters}));
    expect(recovered.validity).toEqual([1, 1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('compares a float32 nodata sentinel at the encoded sample precision', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeStructureTensorGrid(3, 1);
  const values = Float32Array.of(0.1, 0.1, 0.1);
  const actual = await compareScene(
    device,
    {
      grid,
      values,
      noDataValue: 0.1,
      cornerCapacity: 1
    },
    {minimumResponse: -1}
  );
  expect(actual.validity).toEqual([0, 0, 0]);
  expect(actual.corners).toEqual({ids: [], count: 0, requiredCount: 0, overflow: 0});
});
