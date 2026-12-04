// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterSampling,
  GPU_RASTER_SAMPLING_PARAMETER_LENGTH,
  getGPURasterSamplingParameterValues
} from '../../../src/raster-analysis/raster-sampling/index';
import {GPURasterToPoints} from '../../../src/raster-analysis/raster-to-points/gpu-raster-to-points';
import {
  GPU_RASTER_TO_POINTS_PARAMETER_LENGTH,
  getGPURasterToPointsParameterValues
} from '../../../src/raster-analysis/raster-to-points/raster-to-points-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  enumerateRasterPoints,
  GDAL_XYZ,
  ROTATED_GRID,
  ROTATED_VALUES
} from './raster-to-points-oracle';

const UNWRITTEN_ID = 0xffffffff;
const UNWRITTEN_FLOAT = -12345;

function createDestination(graph: GPUCommandGraph, capacity: number) {
  const {device} = graph;
  // A one-word prefix picks up offset errors even in XY (an array of scalar f32 words).
  // The empty views begin at the end of a one-word buffer. No scatter binding is legal or needed.
  const scalarWords = capacity === 0 ? 1 : capacity + 2;
  const positionWords = capacity === 0 ? 1 : 2 * capacity + 3;
  const buffers = {
    ids: createOutputBuffer(device, scalarWords),
    positions: createOutputBuffer(device, positionWords),
    values: createOutputBuffer(device, scalarWords),
    count: createOutputBuffer(device, 1),
    requiredCount: createOutputBuffer(device, 1),
    overflow: createOutputBuffer(device, 1)
  };
  buffers.ids.write(new Uint32Array(scalarWords).fill(UNWRITTEN_ID));
  buffers.positions.write(new Float32Array(positionWords).fill(UNWRITTEN_FLOAT));
  buffers.values.write(new Float32Array(scalarWords).fill(UNWRITTEN_FLOAT));
  buffers.count.write(Uint32Array.of(77));
  buffers.requiredCount.write(Uint32Array.of(88));
  buffers.overflow.write(Uint32Array.of(99));
  const idsStorage = importGraphBuffer(graph, 'ids-storage', buffers.ids, 'uint32');
  const positionsStorage = importGraphBuffer(
    graph,
    'positions-storage',
    buffers.positions,
    'float32'
  );
  const valuesStorage = importGraphBuffer(graph, 'values-storage', buffers.values, 'float32');
  const output = {
    ids: graph.createDataView(idsStorage.buffer, {
      format: 'uint32',
      length: capacity,
      byteOffset: 4
    }),
    positions: graph.createDataView(positionsStorage.buffer, {
      format: 'float32x2',
      length: capacity,
      byteOffset: 4
    }),
    values: graph.createDataView(valuesStorage.buffer, {
      format: 'float32',
      length: capacity,
      byteOffset: 4
    }),
    status: {
      count: importGraphBuffer(graph, 'count', buffers.count, 'uint32', 1),
      requiredCount: importGraphBuffer(graph, 'required-count', buffers.requiredCount, 'uint32', 1),
      overflow: importGraphBuffer(graph, 'overflow', buffers.overflow, 'uint32', 1)
    }
  };
  return {
    output,
    async read() {
      const [count] = await readUint32(buffers.count);
      const [requiredCount] = await readUint32(buffers.requiredCount);
      const [overflow] = await readUint32(buffers.overflow);
      const ids = await readUint32(buffers.ids);
      const positions = await readFloat32(buffers.positions);
      const values = await readFloat32(buffers.values);
      return {
        capacity,
        ids: ids.slice(1, 1 + count),
        positions: positions.slice(1, 1 + 2 * count),
        values: values.slice(1, 1 + count),
        status: {count, requiredCount, overflow},
        padding: {
          ids: [ids[0], ...ids.slice(1 + capacity)],
          positions: [positions[0], ...positions.slice(1 + 2 * capacity)],
          values: [values[0], ...values.slice(1 + capacity)]
        },
        tail: {
          ids: ids.slice(1 + count, 1 + capacity),
          positions: positions.slice(1 + 2 * count, 1 + 2 * capacity),
          values: values.slice(1 + count, 1 + capacity)
        }
      };
    },
    destroy() {
      for (const buffer of Object.values(buffers)) buffer.destroy();
    }
  };
}

function expectExactResult(
  readback: Awaited<ReturnType<ReturnType<typeof createDestination>['read']>>,
  oracle: ReturnType<typeof enumerateRasterPoints>
) {
  // Grid axes, centers and retained calibrated values in these fixtures are exact float32.
  expect(readback.status).toEqual(oracle.status);
  expect(readback.ids).toEqual(oracle.ids);
  expect(readback.positions).toEqual(oracle.positions);
  expect(readback.values).toEqual(oracle.values);
  expect(readback.padding).toEqual(
    readback.capacity === 0
      ? {
          ids: [UNWRITTEN_ID],
          positions: [UNWRITTEN_FLOAT],
          values: [UNWRITTEN_FLOAT]
        }
      : {
          ids: [UNWRITTEN_ID, UNWRITTEN_ID],
          positions: [UNWRITTEN_FLOAT, UNWRITTEN_FLOAT, UNWRITTEN_FLOAT],
          values: [UNWRITTEN_FLOAT, UNWRITTEN_FLOAT]
        }
  );
}

it.each([
  {pixelInterpretation: 'area', capacity: 3, sparse: false},
  {pixelInterpretation: 'point', capacity: 5, sparse: false},
  {pixelInterpretation: 'area', capacity: 0, sparse: false},
  {pixelInterpretation: 'area', capacity: 1, sparse: true},
  {pixelInterpretation: 'area', capacity: 0, sparse: true}
] as const)('compacts rotated $pixelInterpretation pixels with capacity $capacity and sparse=$sparse', async ({
  pixelInterpretation,
  capacity,
  sparse
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  // An overview tile keeps its local IDs and already georeferenced affine.
  const grid = {
    ...ROTATED_GRID,
    height: sparse ? 1 : 2,
    pixelInterpretation,
    level: 2,
    levelZeroOrigin: [24, 32] as const
  };
  // A valid first cell and an invalid last cell distinguish rank[last] from rank[last] + 1.
  const raw = Float32Array.from(sparse ? [11, -9999, -9999] : ROTATED_VALUES);
  const rawBuffer = createInputBuffer(device, raw);
  const destination = createDestination(graph, capacity);
  const parameters = new GPUParameterBuffer(device, {
    id: 'placement',
    format: 'float32',
    length: GPU_RASTER_TO_POINTS_PARAMETER_LENGTH,
    values: getGPURasterToPointsParameterValues(grid)
  });
  try {
    const noDataValue = -9999;
    graph.add(
      new GPURasterToPoints({
        grid,
        values: {
          id: 'raster',
          format: 'float32',
          noDataValue,
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'raster', rawBuffer, 'float32')
          }
        },
        parameters: parameters.importToGraph(graph),
        output: destination.output
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const result = await destination.read();
      expectExactResult(
        result,
        enumerateRasterPoints(grid, {format: 'float32', values: raw, noDataValue}, capacity)
      );
      if (sparse) {
        expect(result.status).toEqual(
          capacity === 1
            ? {count: 1, requiredCount: 1, overflow: 0}
            : {count: 0, requiredCount: 1, overflow: 1}
        );
      }
      expect(
        result.values.map((value, row) => [...result.positions.slice(2 * row, 2 * row + 2), value])
      ).toEqual(GDAL_XYZ[pixelInterpretation].slice(0, capacity));
      expect(result.tail.ids).toEqual(new Array(capacity - result.status.count).fill(UNWRITTEN_ID));
      expect(result.tail.positions).toEqual(
        new Array(2 * (capacity - result.status.count)).fill(UNWRITTEN_FLOAT)
      );
      expect(result.tail.values).toEqual(
        new Array(capacity - result.status.count).fill(UNWRITTEN_FLOAT)
      );
      if (capacity === 3) {
        const missing = new Float32Array(raw.length).fill(noDataValue);
        rawBuffer.write(missing);
        submitGraph(device, compiled);
        const replay = await destination.read();
        expectExactResult(
          replay,
          enumerateRasterPoints(
            grid,
            {
              format: 'float32',
              values: missing,
              noDataValue
            },
            capacity
          )
        );
        expect(replay.tail).toEqual({
          ids: result.ids,
          positions: result.positions,
          values: result.values
        });
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    rawBuffer.destroy();
    parameters.destroy();
    destination.destroy();
  }
});

it('round-trips origin-relative centers through GPURasterSampling and refreshes after replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const origin: [number, number] = [6_200_000, 4_540_000];
  const grid: GPURasterMetadata = {
    width: 4,
    height: 2,
    pixelInterpretation: 'area',
    affine: [0.125, 0, origin[0], 0, -0.25, origin[1]],
    coordinateReferenceSystem: {authority: 'EPSG:32632'}
  };
  const spatialContext: GPUSpatialContext = {
    coordinateSpace: 'planar',
    metric: 'native',
    units: 'meters',
    frame: {id: 'projected-tile', kind: 'crs', crs: 'EPSG:32632', anchor: 'relative-origin', origin}
  };
  const raw = Float32Array.of(0, 3, -1, NaN, Infinity, -Infinity, -2, 5);
  const validity = Uint32Array.of(2, 0, 1, 1, 1, 1, 7, 1);
  const rawBuffer = createInputBuffer(device, raw);
  const validityBuffer = createInputBuffer(device, validity);
  const band: GPURasterBand<'float32'> = {
    id: 'raster',
    format: 'float32',
    noDataValue: -1,
    scale: 2,
    offset: -1,
    storage: {kind: 'buffer', values: importGraphBuffer(graph, 'raster', rawBuffer, 'float32')},
    validity: importGraphBuffer(graph, 'band-validity', validityBuffer, 'uint32')
  };
  const capacity = 4;
  const destination = createDestination(graph, capacity);
  const sampledValues = createOutputBuffer(device, capacity);
  const sampledValidity = createOutputBuffer(device, capacity);
  const parameters = new GPUParameterBuffer(device, {
    id: 'placement',
    format: 'float32',
    length: GPU_RASTER_TO_POINTS_PARAMETER_LENGTH
  });
  const samplingParameters = new GPUParameterBuffer(device, {
    id: 'sampling-parameters',
    format: 'float32',
    length: GPU_RASTER_SAMPLING_PARAMETER_LENGTH
  });
  try {
    const producer = new GPURasterToPoints({
      grid,
      values: band,
      spatialContext,
      parameters: parameters.importToGraph(graph),
      output: destination.output
    });
    expect(producer.localOrigin).toEqual(origin);
    graph.add(producer);
    graph.add(
      new GPURasterSampling({
        grid,
        values: band,
        positions: destination.output.positions,
        pointCount: destination.output.status.count,
        parameters: samplingParameters.importToGraph(graph),
        output: {
          values: importGraphBuffer(graph, 'sampled-values', sampledValues, 'float32'),
          validity: importGraphBuffer(graph, 'sampled-validity', sampledValidity, 'uint32')
        }
      })
    );
    const compiled = graph.compile();
    try {
      async function runFrame(frameGrid: GPURasterMetadata, frameValidity: Uint32Array) {
        validityBuffer.write(frameValidity);
        parameters.write(getGPURasterToPointsParameterValues(frameGrid, producer.spatialContext));
        samplingParameters.write(
          getGPURasterSamplingParameterValues(
            {
              method: 'nearest',
              localOrigin: producer.localOrigin
            },
            frameGrid
          )
        );
        submitGraph(graph.device, compiled);
        const expected = enumerateRasterPoints(
          frameGrid,
          {
            format: 'float32',
            values: raw,
            validity: frameValidity,
            noDataValue: -1,
            scale: 2,
            offset: -1
          },
          capacity,
          origin
        );
        expectExactResult(await destination.read(), expected);
        expect(await readFloat32(sampledValues)).toEqual([
          ...expected.values,
          ...new Array(capacity - expected.status.count).fill(NaN)
        ]);
        expect(await readUint32(sampledValidity)).toEqual([
          ...new Array(expected.status.count).fill(1),
          ...new Array(capacity - expected.status.count).fill(0)
        ]);
      }

      await runFrame(grid, validity);
      await runFrame(grid, new Uint32Array(raw.length));
      await runFrame(
        {
          ...grid,
          pixelInterpretation: 'point',
          affine: [0.125, 0, origin[0] + 1, 0, -0.25, origin[1] - 2]
        },
        new Uint32Array(raw.length).fill(1)
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    rawBuffer.destroy();
    validityBuffer.destroy();
    sampledValues.destroy();
    sampledValidity.destroy();
    parameters.destroy();
    samplingParameters.destroy();
    destination.destroy();
  }
});

it.each([
  'buffer',
  'texture'
] as const)('keeps native integer nodata distinct across scan blocks (%s)', async storageKind => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const grid: GPURasterMetadata = {
    width: 19,
    height: 17,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const cellCount = grid.width * grid.height;
  const sentinel = 16777217;
  const raw = new Uint32Array(cellCount).fill(sentinel);
  raw[0] = 16777216; // Same float32 encoding as the sentinel, but valid in the raw domain.
  raw[254] = 8;
  raw[255] = 7;
  raw[256] = 9;
  raw[322] = 11;
  const validity = new Uint32Array(cellCount).fill(7);
  validity[254] = 0;
  const validityBuffer = createInputBuffer(device, validity);
  const padded = new Uint32Array(cellCount + 3).fill(555);
  padded.set(raw, 1);
  const rawBuffer = storageKind === 'buffer' ? createInputBuffer(device, padded) : undefined;
  const texture =
    storageKind === 'texture'
      ? device.createTexture({
          format: 'r32uint',
          width: grid.width,
          height: grid.height,
          usage: Texture.SAMPLE | Texture.COPY_DST
        })
      : undefined;
  const parameters = new GPUParameterBuffer(device, {
    id: 'placement',
    format: 'float32',
    length: GPU_RASTER_TO_POINTS_PARAMETER_LENGTH,
    values: getGPURasterToPointsParameterValues(grid)
  });
  const capacity = 4;
  const destination = createDestination(graph, capacity);
  try {
    const metadata = {
      id: 'integer-band',
      format: 'uint32' as const,
      noDataValue: sentinel,
      scale: 0.5,
      offset: -1
    };
    let band: GPURasterBand<'uint32'>;
    if (texture) {
      texture.writeData(raw);
      band = {
        ...metadata,
        storage: {
          kind: 'texture',
          view: graph.createTextureView(
            graph.importTexture(
              {
                id: 'raster-texture',
                format: 'r32uint',
                width: grid.width,
                height: grid.height,
                usage: texture.props.usage
              },
              texture
            )
          )
        }
      };
    } else {
      const paddedView = importGraphBuffer(graph, 'padded-raster', rawBuffer!, 'uint32');
      band = {
        ...metadata,
        storage: {
          kind: 'buffer',
          values: graph.createDataView(paddedView.buffer, {
            format: 'uint32',
            length: cellCount + 2,
            byteOffset: 4
          })
        }
      };
    }
    band.validity = importGraphBuffer(graph, 'band-validity', validityBuffer, 'uint32');
    graph.add(
      new GPURasterToPoints({
        grid,
        values: band,
        parameters: parameters.importToGraph(graph),
        output: destination.output
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const result = await destination.read();
      expectExactResult(
        result,
        enumerateRasterPoints(
          grid,
          {
            format: 'uint32',
            values: raw,
            validity,
            noDataValue: sentinel,
            scale: 0.5,
            offset: -1
          },
          capacity
        )
      );
      expect(result.ids).toEqual([0, 255, 256, 322]);
      expect(result.values).toEqual([8388607, 2.5, 3.5, 4.5]);
    } finally {
      compiled.destroy();
    }
  } finally {
    rawBuffer?.destroy();
    texture?.destroy();
    validityBuffer.destroy();
    parameters.destroy();
    destination.destroy();
  }
});

it.each([
  {storageKind: 'buffer', first: NaN, second: 6, scale: 1},
  {storageKind: 'texture', first: NaN, second: 6, scale: 1},
  {storageKind: 'buffer', first: 3.4e38, second: 3, scale: 2},
  {storageKind: 'texture', first: 3.4e38, second: 3, scale: 2}
] as const)('excludes raw or calibrated nonfinite cells before scan ($storageKind, scale $scale)', async ({
  storageKind,
  first,
  second,
  scale
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const grid = {...ROTATED_GRID, width: 2, height: 1};
  const raw = Float32Array.of(first, second);
  const rawBuffer = storageKind === 'buffer' ? createInputBuffer(device, raw) : undefined;
  const texture =
    storageKind === 'texture'
      ? device.createTexture({
          format: 'r32float',
          width: grid.width,
          height: grid.height,
          usage: Texture.SAMPLE | Texture.COPY_DST
        })
      : undefined;
  const parameters = new GPUParameterBuffer(device, {
    id: 'placement',
    format: 'float32',
    length: GPU_RASTER_TO_POINTS_PARAMETER_LENGTH,
    values: getGPURasterToPointsParameterValues(grid)
  });
  const destination = createDestination(graph, 1);
  try {
    const metadata = {id: 'float-band', format: 'float32' as const, scale};
    let band: GPURasterBand<'float32'>;
    if (texture) {
      texture.writeData(raw);
      band = {
        ...metadata,
        storage: {
          kind: 'texture',
          view: graph.createTextureView(
            graph.importTexture(
              {
                id: 'raw-texture',
                format: 'r32float',
                width: grid.width,
                height: grid.height,
                usage: texture.props.usage
              },
              texture
            )
          )
        }
      };
    } else {
      band = {
        ...metadata,
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'raw-values', rawBuffer!, 'float32')
        }
      };
    }
    graph.add(
      new GPURasterToPoints({
        grid,
        values: band,
        parameters: parameters.importToGraph(graph),
        output: destination.output
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expectExactResult(await destination.read(), {
        ids: [1],
        positions: [103.5, 199.25],
        values: [6],
        status: {count: 1, requiredCount: 1, overflow: 0}
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    rawBuffer?.destroy();
    texture?.destroy();
    parameters.destroy();
    destination.destroy();
  }
});
