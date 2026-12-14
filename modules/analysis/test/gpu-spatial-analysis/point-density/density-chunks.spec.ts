// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUGridAggregation} from '@luma.gl/graph/gpu-primitives';
import {GPUGridBinning} from '@luma.gl/graph/gpu-geospatial';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUKernelDensityParameterValues,
  GPUKernelDensity
} from '../../../src/gpu-spatial-analysis/point-density/gpu-kernel-density';
import {GPUPointDensity} from '../../../src/gpu-spatial-analysis/point-density/gpu-point-density';
import {createPointDensityGridKeysNode} from '../../../src/gpu-spatial-analysis/point-density/point-density-kernels';
import {createPointDensityWideResultNode} from '../../../src/gpu-spatial-analysis/point-density/point-density-rectangular-route';
import {
  createInputBuffer,
  createOutputBuffer,
  createVectorView,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeExtentGrid} from '../spatial-interpolation/extent-grid';
import {
  computeExactDensityReference,
  computeRectangularDensityReference,
  EXACT_DENSITY_BOUNDS,
  EXACT_DENSITY_CHUNK_LENGTHS,
  EXACT_DENSITY_MASK,
  EXACT_DENSITY_POSITIONS,
  EXACT_DENSITY_WEIGHTS,
  RECTANGULAR_ORDINARY_BOUNDS,
  RECTANGULAR_WIDE_BOUNDS,
  RECTANGULAR_WIDE_GRID_SIZE,
  RECTANGULAR_WIDE_POSITIONS,
  RECTANGULAR_WIDE_WEIGHTS
} from './density-chunks-reference';

function makeDensitySession(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  return {
    graph,
    input<Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
      id: string,
      format: Format,
      values: Float32Array | Uint32Array,
      length?: number
    ) {
      const buffer = createInputBuffer(device, values);
      buffers.push(buffer);
      return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
    },
    output<Format extends 'float32' | 'uint32'>(id: string, format: Format, length: number) {
      const buffer = createOutputBuffer(device, length);
      buffers.push(buffer);
      return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
    },
    destroy() {
      compiled?.destroy();
      buffers.forEach(buffer => buffer.destroy());
    }
  };
}

type CellBounds = readonly [number, number, number, number];
const CENTERED_CELL_BOUNDS = [-0.5, -0.5, 0.5, 0.5] as const;

function addSingleCellDensity(
  session: ReturnType<typeof makeDensitySession>,
  props: {
    id: string;
    positions: readonly Float32Array[];
    weights: readonly Float32Array[];
    chunked?: boolean;
    gridBounds?: CellBounds;
    indexBounds?: CellBounds;
    indexGridSize?: readonly [number, number];
    bandwidth: number;
    bandwidthRule?: 'scott';
  }
) {
  const {id} = props;
  const grid = makeExtentGrid(1, 1, props.gridBounds ?? CENTERED_CELL_BOUNDS);
  const parameters = session.input(
    `${id}-params`,
    'float32',
    getGPUKernelDensityParameterValues({bandwidth: props.bandwidth}, grid)
  );
  const positions = props.positions.map(
    (chunk, index) => session.input(`${id}-positions-${index}`, 'float32x2', chunk).view
  );
  const weights = props.weights.map((chunk, index) =>
    session.input(`${id}-weights-${index}`, 'float32', chunk)
  );
  const weightViews = weights.map(chunk => chunk.view);
  const values = session.output(`${id}-values`, 'float32', 1);
  const bandwidth = props.bandwidthRule
    ? session.output(`${id}-bandwidth`, 'float32', 1)
    : undefined;
  session.graph.add(
    new GPUKernelDensity({
      id,
      grid,
      parameters: parameters.view,
      positions: props.chunked
        ? createVectorView(`${id}-positions`, 'float32x2', positions)
        : positions[0],
      weights: props.chunked
        ? createVectorView(`${id}-weights`, 'float32', weightViews)
        : weightViews[0],
      kernel: props.bandwidthRule ? 'gaussian' : 'epanechnikov',
      edgeCorrection: 'none',
      bandwidthRule: props.bandwidthRule,
      indexGridSize: props.indexGridSize ?? [1, 1],
      indexBounds: props.indexBounds ?? CENTERED_CELL_BOUNDS,
      output: {values: values.view, bandwidth: bandwidth?.view}
    })
  );
  return {values, weights, bandwidth, parameters};
}

it('exact KDE adds the subtotal of a large coincident chunk once', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = makeDensitySession(device);
  try {
    const rowCount = 65536;
    const positions = new Float32Array(rowCount * 2);
    for (let row = 0; row < rowCount; row++) positions[row * 2] = -0.25;
    const {values} = addSingleCellDensity(session, {
      id: 'coincident-subtotal',
      positions: [Float32Array.of(0.25, 0), positions],
      weights: [Float32Array.of(1), new Float32Array(rowCount).fill(2 ** -26)],
      chunked: true,
      bandwidth: 1,
      indexGridSize: [2, 1],
      indexBounds: [-1, -0.5, 1, 0.5]
    });
    session.submit();
    const [actual] = await readFloat32(values.buffer);
    const kernelValue = (2 / Math.PI) * (1 - 0.25 ** 2);
    const expected = kernelValue * (1 + 2 ** -10);
    expect(Math.abs(actual - expected)).toBeLessThan(2e-6);
    expect(actual).toBeGreaterThan(kernelValue + 0.0005);
  } finally {
    session.destroy();
  }
});

it('packed and chunked exact halos include an in-support point below a rounded projected endpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = makeDensitySession(device);
  try {
    const origin = 2 ** 20;
    const bandwidth = 33 / 128;
    const outputs = [false, true].map(
      chunked =>
        addSingleCellDensity(session, {
          id: chunked ? 'projected-chunked' : 'projected-packed',
          positions: [Float32Array.of(origin - 0.0625, 0)],
          weights: [Float32Array.of(1)],
          chunked,
          bandwidth,
          gridBounds: [origin + 0.125, -0.5, origin + 0.25, 0.5],
          indexBounds: [origin - 0.125, -0.5, origin + 0.25, 0.5],
          indexGridSize: [48, 1]
        }).values
    );
    session.submit();
    const expected = ((2 / Math.PI) * (1 - (32 / 33) ** 2)) / bandwidth ** 2;
    for (const values of outputs) {
      const [actual] = await readFloat32(values.buffer);
      expect(Math.abs(actual - expected)).toBeLessThan(2e-5);
    }
  } finally {
    session.destroy();
  }
});

it('chunked Scott bandwidth retains cross weight when one event dominates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = makeDensitySession(device);
  try {
    const smallWeight = 2 ** -28;
    const density = addSingleCellDensity(session, {
      id: 'dominant-weight-scott',
      positions: [Float32Array.of(0, 0), Float32Array.of(1, 0, 0, 1)],
      weights: [Float32Array.of(1), Float32Array.of(smallWeight, smallWeight)],
      chunked: true,
      bandwidth: 1,
      bandwidthRule: 'scott',
      indexBounds: [-0.5, -0.5, 1.5, 1.5],
      indexGridSize: [2, 2]
    });
    const total = 1 + 2 * smallWeight;
    const squareTotal = 1 + 2 * smallWeight ** 2;
    const crossWeight = 4 * smallWeight + 2 * smallWeight ** 2;
    const spread = 2 * smallWeight - (2 * smallWeight ** 2) / total;
    const deviation = Math.sqrt((0.5 * spread * total) / crossWeight);
    const expectedBandwidth = deviation * (1 + crossWeight / squareTotal) ** (-1 / 6);
    const expectedDensity =
      (1 + 2 * smallWeight * Math.exp(-0.5 / expectedBandwidth ** 2)) /
      (2 * Math.PI * expectedBandwidth ** 2);
    for (const tailWeight of [smallWeight, 0, smallWeight]) {
      density.weights[1].buffer.write(Float32Array.of(tailWeight, tailWeight));
      session.submit();
      const [actualBandwidth] = await readFloat32(density.bandwidth!.buffer);
      const [actualDensity] = await readFloat32(density.values.buffer);
      if (tailWeight === 0) {
        expect(actualBandwidth).toBeNaN();
        expect(actualDensity).toBeNaN();
      } else {
        expect(Math.abs(actualBandwidth - expectedBandwidth)).toBeLessThan(2e-6);
        expect(Math.abs(actualDensity - expectedDensity)).toBeLessThan(2e-5);
      }
    }
  } finally {
    session.destroy();
  }
});

it('packed and chunked exact publish NaN when the squared support exceeds float32 range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = makeDensitySession(device);
  try {
    const weight = 2 ** 100;
    const bandwidth = 2 ** 65;
    // The mathematical density 2^-29/pi rounds to a positive float32. The current GPU
    // route explicitly declines this radius instead of silently returning zero.
    expect(Math.fround(((2 / Math.PI) * weight) / bandwidth ** 2)).toBeGreaterThan(0);
    const outputs = [false, true].map(chunked =>
      addSingleCellDensity(session, {
        id: chunked ? 'limited-chunked' : 'limited-packed',
        positions: [Float32Array.of(0, 0)],
        weights: [Float32Array.of(weight)],
        chunked,
        bandwidth
      })
    );
    session.submit();
    for (const {values} of outputs) expect((await readFloat32(values.buffer))[0]).toBeNaN();
    const supportedBandwidth = 2 ** 62;
    for (const {parameters} of outputs)
      parameters.buffer.write(
        Float32Array.of(supportedBandwidth),
        4 * Float32Array.BYTES_PER_ELEMENT
      );
    session.submit();
    for (const {values} of outputs) {
      const [density] = await readFloat32(values.buffer);
      const expected = ((2 / Math.PI) * weight) / supportedBandwidth ** 2;
      expect(Math.abs(density / expected - 1)).toBeLessThan(2e-6);
    }
  } finally {
    session.destroy();
  }
});

it('uneven exact chunks match packed and CPU density across mask and empty-population replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = makeDensitySession(device);
  const {graph} = session;
  try {
    const grid = makeExtentGrid(4, 2, EXACT_DENSITY_BOUNDS, 'south');
    const parameters = session.input(
      'parameters',
      'float32',
      getGPUKernelDensityParameterValues({bandwidth: 1}, grid)
    ).view;
    const packedPositions = session.input('packed-positions', 'float32x2', EXACT_DENSITY_POSITIONS);
    const packedWeights = session.input('packed-weights', 'float32', EXACT_DENSITY_WEIGHTS);
    const packedMask = session.input('packed-mask', 'uint32', EXACT_DENSITY_MASK);
    const baseProps = {
      grid,
      parameters,
      indexBounds: EXACT_DENSITY_BOUNDS,
      indexGridSize: [4, 2],
      kernel: 'epanechnikov',
      edgeCorrection: 'none',
      normalization: 'probability'
    } as const;
    const makeOutputs = (prefix: string) => ({
      values: session.output(`${prefix}-values`, 'float32', 8),
      weightSum: session.output(`${prefix}-weight`, 'float32', 1),
      invalidCount: session.output(`${prefix}-invalid`, 'uint32', 1)
    });
    const packed = makeOutputs('packed');
    const chunked = makeOutputs('chunked');
    const getOutput = (ports: typeof packed) => ({
      values: ports.values.view,
      weightSum: ports.weightSum.view,
      status: {invalidCount: ports.invalidCount.view}
    });
    graph.add(
      new GPUKernelDensity({
        ...baseProps,
        id: 'packed',
        positions: packedPositions.view,
        weights: packedWeights.view,
        mask: packedMask.view,
        output: getOutput(packed)
      })
    );
    let rowStart = 0;
    const chunks = EXACT_DENSITY_CHUNK_LENGTHS.map((length, index) => {
      const start = rowStart;
      rowStart += length;
      const upload = <Format extends 'float32x2' | 'float32' | 'uint32'>(
        name: string,
        format: Format,
        contents: Float32Array | Uint32Array
      ) => {
        const words =
          format === 'uint32'
            ? new Uint32Array(contents.length + 2)
            : new Float32Array(contents.length + 2);
        words[0] = 12345;
        words.set(contents, 1);
        const {buffer, view} = session.input(`${name}-${index}`, format, words);
        return {buffer, view: graph.createDataView(view.buffer, {format, length, byteOffset: 4})};
      };
      return {
        start,
        length,
        positions: upload(
          'positions',
          'float32x2',
          EXACT_DENSITY_POSITIONS.subarray(2 * start, 2 * rowStart)
        ).view,
        weights: upload('weights', 'float32', EXACT_DENSITY_WEIGHTS.subarray(start, rowStart)).view,
        mask: upload('mask', 'uint32', EXACT_DENSITY_MASK.subarray(start, rowStart))
      };
    });
    graph.add(
      new GPUKernelDensity({
        ...baseProps,
        id: 'chunked',
        positions: createVectorView(
          'positions',
          'float32x2',
          chunks.map(chunk => chunk.positions)
        ),
        weights: createVectorView(
          'weights',
          'float32',
          chunks.map(chunk => chunk.weights)
        ),
        mask: createVectorView(
          'mask',
          'uint32',
          chunks.map(chunk => chunk.mask.view)
        ),
        output: getOutput(chunked)
      })
    );
    const previouslyMaskedOnly = Uint32Array.of(0, 0, 0, 0, 1, 0, 0, 0, 0);
    for (const mask of [
      EXACT_DENSITY_MASK,
      previouslyMaskedOnly,
      new Uint32Array(rowStart),
      EXACT_DENSITY_MASK
    ]) {
      packedMask.buffer.write(mask);
      for (const chunk of chunks) {
        if (chunk.length > 0)
          chunk.mask.buffer.write(mask.subarray(chunk.start, chunk.start + chunk.length), 4);
      }
      session.submit();
      const reference = computeExactDensityReference(mask);
      const [packedValues, chunkedValues] = await Promise.all([
        readFloat32(packed.values.buffer),
        readFloat32(chunked.values.buffer)
      ]);
      for (const [ports, values] of [
        [packed, packedValues],
        [chunked, chunkedValues]
      ] as const) {
        expect(await readUint32(ports.invalidCount.buffer)).toEqual([reference.invalidCount]);
        expect(await readFloat32(ports.weightSum.buffer)).toEqual([reference.weightSum]);
        for (const [cell, expected] of reference.values.entries()) {
          if (Number.isNaN(expected)) {
            expect(values[cell]).toBeNaN();
          } else {
            expect(Number.isFinite(values[cell])).toBe(true);
            // The CPU uses float64 and the GPU rounds the kernel and accumulation to float32.
            expect(Math.abs(values[cell] - expected)).toBeLessThanOrEqual(2e-7);
          }
        }
      }
      for (const [cell, value] of packedValues.entries()) {
        if (Number.isNaN(value)) expect(chunkedValues[cell]).toBeNaN();
        else expect(Math.abs(chunkedValues[cell] - value)).toBeLessThanOrEqual(2e-7);
      }
    }
  } finally {
    session.destroy();
  }
});

it('the rectangular selector copies wide words and leaves different ordinary words intact', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = makeDensitySession(device);
  try {
    const bounds = session.input('bounds', 'float32x4', Float32Array.from(RECTANGULAR_WIDE_BOUNDS));
    const keyedWords = Uint32Array.of(0x7fc01234, 0x80000000, 0xbf000000);
    const ordinaryWords = Uint32Array.of(0x3f800001, 0, 0x3e800000);
    const keyed = session.input('keyed-words', 'uint32', keyedWords);
    const output = session.output('output-words', 'uint32', ordinaryWords.length);
    session.graph.add(
      createPointDensityWideResultNode(session.graph, {
        id: 'select-wide-result',
        bounds: bounds.view,
        keyed: keyed.view,
        output: output.view
      })
    );
    for (const frame of [
      RECTANGULAR_WIDE_BOUNDS,
      RECTANGULAR_ORDINARY_BOUNDS,
      RECTANGULAR_WIDE_BOUNDS
    ]) {
      bounds.buffer.write(Float32Array.from(frame));
      output.buffer.write(ordinaryWords);
      session.submit();
      expect(await readUint32(output.buffer)).toEqual(
        Array.from(frame === RECTANGULAR_WIDE_BOUNDS ? keyedWords : ordinaryWords)
      );
    }
  } finally {
    session.destroy();
  }
});

it('ordinary rectangular workgroup sums match a word-level oracle for colliding fractional weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = makeDensitySession(device);
  try {
    const bounds = [0, 0, 2, 1] as const;
    const residentBounds = session.input('bounds', 'float32x4', Float32Array.from(bounds)).view;
    const positions = session.input(
      'positions',
      'float32x2',
      Float32Array.of(0.25, 0.5, 0.25, 0.5, 0.75, 0.5, 1.25, 0.5, 1.75, 0.5)
    ).view;
    const sourceWeights = Float32Array.of(0.1, 0.2, -0.125, 0.375, 0.0625);
    const weights = session.input('weights', 'float32', sourceWeights).view;
    const runs = [bounds, residentBounds].map((gridBounds, index) => {
      const counts = session.output(`counts-${index}`, 'uint32', 2);
      const values = session.output(`values-${index}`, 'float32', 2);
      session.graph.add(
        new GPUPointDensity({
          id: `ordinary-fractions-${index}`,
          positions,
          weights,
          bounds: gridBounds,
          gridSize: [2, 1],
          statistic: 'sum',
          sumAccumulation: 'workgroup',
          output: {values: values.view, counts: counts.view}
        })
      );
      return {counts, values};
    });
    // The two groups are explicit. Each uploaded fraction and the exact sums of the
    // short groups fit binary64. Round once to binary32 and compare the resulting words.
    const expected = new Uint32Array(
      Float32Array.of(
        sourceWeights[0] + sourceWeights[1] + sourceWeights[2],
        sourceWeights[3] + sourceWeights[4]
      ).buffer
    );
    session.submit();
    for (const {counts, values} of runs) {
      expect(await readUint32(counts.buffer)).toEqual([3, 2]);
      expect(await readUint32(values.buffer)).toEqual(Array.from(expected));
    }
  } finally {
    session.destroy();
  }
});

it.each([
  'atomic',
  'workgroup'
] as const)('wide rectangular %s counts and sums follow the exact keys, with ordinary words preserved on replay', async sumAccumulation => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = makeDensitySession(device);
  const {graph} = session;
  const gridSize = RECTANGULAR_WIDE_GRID_SIZE;
  try {
    const positions = session.input('positions', 'float32x2', RECTANGULAR_WIDE_POSITIONS).view;
    const weights = session.input('weights', 'float32', RECTANGULAR_WIDE_WEIGHTS).view;
    const bounds = session.input('bounds', 'float32x4', Float32Array.from(RECTANGULAR_WIDE_BOUNDS));
    const keys = session.output('row-keys', 'uint32', positions.length);
    graph.add(
      createPointDensityGridKeysNode(graph, {
        id: 'readable-grid-keys',
        positions,
        keys: keys.view,
        keyStart: 0,
        gridSize,
        bounds: bounds.view
      })
    );
    const addDensity = (
      id: string,
      limits:
        | typeof bounds.view
        | typeof RECTANGULAR_WIDE_BOUNDS
        | typeof RECTANGULAR_ORDINARY_BOUNDS
    ) => {
      const values = session.output(`${id}-values`, 'float32', 8);
      const counts = session.output(`${id}-counts`, 'uint32', 8);
      const sums = session.output(`${id}-sums`, 'float32', 8);
      graph.add(
        new GPUPointDensity({
          id,
          positions,
          weights,
          bounds: limits,
          gridSize,
          sumAccumulation,
          statistic: 'sum',
          output: {values: values.view, counts: counts.view, sums: sums.view}
        })
      );
      return {counts, sums, values};
    };
    const dynamic = addDensity('resident-bounds', bounds.view);
    const wide = addDensity('literal-wide', RECTANGULAR_WIDE_BOUNDS);
    const ordinary = addDensity('literal-ordinary', RECTANGULAR_ORDINARY_BOUNDS);
    const countOnly = session.output('count-only', 'float32', 8);
    graph.add(
      new GPUPointDensity({
        id: 'count-only-density',
        positions,
        bounds: RECTANGULAR_WIDE_BOUNDS,
        gridSize,
        output: {values: countOnly.view}
      })
    );
    const upstreamCounts = session.output('published-counts', 'uint32', 8);
    graph.add(
      new GPUGridBinning({
        positions,
        bounds: RECTANGULAR_ORDINARY_BOUNDS,
        gridSize,
        output: upstreamCounts.view
      })
    );
    const upstreamSums = session.output('published-sums', 'float32', 8);
    if (sumAccumulation === 'atomic') {
      graph.add(
        new GPUGridAggregation({
          positions,
          weights,
          bounds: RECTANGULAR_ORDINARY_BOUNDS,
          gridSize,
          output: upstreamSums.view
        })
      );
    }
    const wideOracle = computeRectangularDensityReference(RECTANGULAR_WIDE_BOUNDS);
    for (const frame of [
      RECTANGULAR_WIDE_BOUNDS,
      RECTANGULAR_ORDINARY_BOUNDS,
      RECTANGULAR_WIDE_BOUNDS
    ]) {
      bounds.buffer.write(Float32Array.from(frame));
      session.submit();
      const oracle = computeRectangularDensityReference(frame);
      expect(await readUint32(keys.buffer)).toEqual(oracle.keys);
      expect(await readUint32(dynamic.counts.buffer)).toEqual(oracle.counts);
      expect(await readFloat32(dynamic.sums.buffer)).toEqual(oracle.sums);
      expect(await readFloat32(dynamic.values.buffer)).toEqual(oracle.sums);
      expect(await readUint32(wide.counts.buffer)).toEqual(wideOracle.counts);
      expect(await readFloat32(wide.sums.buffer)).toEqual(wideOracle.sums);
      expect(await readFloat32(countOnly.buffer)).toEqual(wideOracle.counts);
      if (frame === RECTANGULAR_ORDINARY_BOUNDS) {
        expect(await readUint32(dynamic.counts.buffer)).toEqual(
          await readUint32(upstreamCounts.buffer)
        );
        const ordinarySumBits = await readUint32(ordinary.sums.buffer);
        expect(await readUint32(dynamic.sums.buffer)).toEqual(ordinarySumBits);
        if (sumAccumulation === 'atomic')
          expect(ordinarySumBits).toEqual(await readUint32(upstreamSums.buffer));
      }
    }
  } finally {
    session.destroy();
  }
});
