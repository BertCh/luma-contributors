// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUCellCover,
  type GPUCellCoverContainment
} from '../../../src/gpu-spatial-analysis/cell-cover/index';
import {joinCellKey} from '../cell-aggregation/cell-aggregation-oracle';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {flattenCoverFeatures, roundFeatures, type CoverFeature} from './cell-cover-oracle';

type RunOptions = {
  family: 'quadbin' | 'h3';
  resolution: number;
  containment?: GPUCellCoverContainment;
  candidateCapacity: number;
  outputCapacity: number;
  candidateEnumeration: 'bounds' | 'scanline' | 'auto';
  scanlineSlotCapacity?: number;
  edgeSlabs?: boolean;
};

export type Run = {
  cells: bigint[];
  featureRows: number[];
  core: number[];
  count: number;
  total: number;
  overflow: number;
  candidateOverflow: number;
  candidateCount: number;
  /** Wall-clock milliseconds from graph submission to the first readback. */
  milliseconds: number;
};

export async function runCover(
  device: Device,
  features: CoverFeature[],
  options: RunOptions
): Promise<Run> {
  const arrays = flattenCoverFeatures(features);
  const buffers: Buffer[] = [];
  const input = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values.length ? values : new Uint32Array(2));
    buffers.push(buffer);
    return buffer;
  };
  const output = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return buffer;
  };
  const {outputCapacity} = options;
  const outputs = {
    featureIds: output(outputCapacity),
    cells: output(2 * outputCapacity),
    core: output(outputCapacity),
    count: output(1),
    overflow: output(1),
    candidateOverflow: output(1),
    candidateCount: output(1),
    total: output(1)
  };
  const graph = new GPUCommandGraph(device, {id: 'cell-cover-scanline-graph'});
  graph.add(
    new GPUCellCover({
      family: options.family,
      resolution: options.resolution,
      containment: options.containment,
      positions: importGraphBuffer(
        graph,
        'positions',
        input(arrays.positions),
        'float32x2',
        arrays.positions.length / 2
      ),
      featureOffsets: importGraphBuffer(
        graph,
        'feature-offsets',
        input(arrays.featureOffsets),
        'uint32',
        arrays.featureOffsets.length
      ),
      polygonOffsets: importGraphBuffer(
        graph,
        'polygon-offsets',
        input(arrays.polygonOffsets),
        'uint32',
        arrays.polygonOffsets.length
      ),
      ringOffsets: importGraphBuffer(
        graph,
        'ring-offsets',
        input(arrays.ringOffsets),
        'uint32',
        arrays.ringOffsets.length
      ),
      candidateCapacity: options.candidateCapacity,
      candidateEnumeration: options.candidateEnumeration,
      scanlineSlotCapacity: options.scanlineSlotCapacity,
      edgeSlabs: options.edgeSlabs,
      output: {
        featureIds: importGraphBuffer(
          graph,
          'out-ids',
          outputs.featureIds,
          'uint32',
          outputCapacity
        ),
        cells: importGraphBuffer(graph, 'out-cells', outputs.cells, 'uint32x2', outputCapacity),
        core: importGraphBuffer(graph, 'out-core', outputs.core, 'uint32', outputCapacity),
        status: {
          count: importGraphBuffer(graph, 'out-count', outputs.count, 'uint32', 1),
          requiredCount: importGraphBuffer(graph, 'out-total', outputs.total, 'uint32', 1),
          overflow: importGraphBuffer(graph, 'out-overflow', outputs.overflow, 'uint32', 1),
          candidateOverflow: importGraphBuffer(
            graph,
            'out-candidate-overflow',
            outputs.candidateOverflow,
            'uint32',
            1
          ),
          candidateCount: importGraphBuffer(
            graph,
            'out-candidate-count',
            outputs.candidateCount,
            'uint32',
            1
          )
        }
      }
    })
  );
  const compiled = graph.compile();
  const start = performance.now();
  submitGraph(device, compiled, undefined);
  const [count] = await readUint32(outputs.count, 1);
  const milliseconds = performance.now() - start;
  const [overflow] = await readUint32(outputs.overflow, 1);
  const [candidateOverflow] = await readUint32(outputs.candidateOverflow, 1);
  const [candidateCount] = await readUint32(outputs.candidateCount, 1);
  const [total] = await readUint32(outputs.total, 1);
  const featureRows = await readUint32(outputs.featureIds, outputCapacity);
  const words = await readUint32(outputs.cells, 2 * outputCapacity);
  const core = await readUint32(outputs.core, outputCapacity);
  const run: Run = {
    cells: [],
    featureRows: featureRows.slice(0, count),
    core: core.slice(0, count),
    count,
    total,
    overflow,
    candidateOverflow,
    candidateCount,
    milliseconds
  };
  for (let row = 0; row < count; row++) {
    run.cells.push(joinCellKey(words[2 * row], words[2 * row + 1]));
  }
  compiled.destroy?.();
  for (const buffer of buffers) {
    buffer.destroy();
  }
  return run;
}

export function expectSameRun(actual: Run, expected: Run, label: string) {
  expect(actual.overflow, `${label} overflow`).toBe(expected.overflow);
  expect(actual.total, `${label} total`).toBe(expected.total);
  expect(actual.count, `${label} count`).toBe(expected.count);
  expect(actual.featureRows, `${label} feature rows`).toEqual(expected.featureRows);
  expect(
    actual.cells.map(cell => cell.toString(16)),
    `${label} cells`
  ).toEqual(expected.cells.map(cell => cell.toString(16)));
  expect(actual.core, `${label} core`).toEqual(expected.core);
}

export type Vertex = [number, number];

export function createStrip(from: Vertex, to: Vertex, width: number): number[][] {
  const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
  const normalX = (-(to[1] - from[1]) / length) * (width / 2);
  const normalY = ((to[0] - from[0]) / length) * (width / 2);
  return [
    [from[0] + normalX, from[1] + normalY],
    [to[0] + normalX, to[1] + normalY],
    [to[0] - normalX, to[1] - normalY],
    [from[0] - normalX, from[1] - normalY]
  ];
}

export function createBox([west, south, east, north]: number[]): number[][] {
  return [
    [west, south],
    [east, south],
    [east, north],
    [west, north]
  ];
}

function createScatteredMultiPolygon(
  seed: number,
  origin: Vertex,
  extent: number,
  partCount: number,
  partSize: number
): CoverFeature {
  let state = seed >>> 0;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  return Array.from({length: partCount}, () => {
    const west = origin[0] + random() * extent;
    const south = origin[1] + random() * extent;
    return [createBox([west, south, west + partSize, south + partSize * (0.5 + random())])];
  });
}

export function createScanlineComparisonScenes(): {
  label: string;
  features: CoverFeature[];
  expectedBoundsCandidateOverflow: 0 | 1;
  options: Omit<RunOptions, 'candidateEnumeration'>;
}[] {
  // Strip 0.01 degrees wide. At Quadbin z14 the 20 degree diagonal fits the bounding box (about 0.4M
  // tiles); at H3 res 9 only a 1.5 degree strip does (about 5M points), so the full 20 degree strip
  // runs scanline only (the bounds run reports its candidate overflow).
  const strip20 = roundFeatures([[[createStrip([0.1, 0.1], [14.2, 14.2], 0.01)]]]);
  const strip15 = roundFeatures([[[createStrip([0.1, 0.1], [1.2, 1.2], 0.01)]]]);
  // 1000 small parts scattered over a few degrees.
  const scatteredQuadbin = roundFeatures([createScatteredMultiPolygon(11, [2, 2], 5, 1000, 0.02)]);
  const scatteredH3 = roundFeatures([createScatteredMultiPolygon(11, [2, 2], 1.4, 1000, 0.004)]);
  return [
    {
      label: 'quadbin z14 strip 0.01 x 20',
      features: strip20,
      expectedBoundsCandidateOverflow: 0,
      options: {
        family: 'quadbin',
        resolution: 14,
        candidateCapacity: 2_000_000,
        outputCapacity: 200_000,
        scanlineSlotCapacity: 1 << 16
      }
    },
    {
      label: 'h3 res 9 strip 0.01 x 1.5',
      features: strip15,
      expectedBoundsCandidateOverflow: 0,
      options: {
        family: 'h3',
        resolution: 9,
        candidateCapacity: 12_000_000,
        outputCapacity: 200_000,
        scanlineSlotCapacity: 1 << 14
      }
    },
    {
      label: 'h3 res 9 strip 0.01 x 20',
      features: strip20,
      expectedBoundsCandidateOverflow: 1,
      options: {
        family: 'h3',
        resolution: 9,
        candidateCapacity: 12_000_000,
        outputCapacity: 400_000,
        scanlineSlotCapacity: 1 << 17
      }
    },
    {
      label: 'quadbin z14 1000 parts in 5 x 5',
      features: scatteredQuadbin,
      expectedBoundsCandidateOverflow: 0,
      options: {
        family: 'quadbin',
        resolution: 14,
        candidateCapacity: 2_000_000,
        outputCapacity: 400_000,
        scanlineSlotCapacity: 1 << 16
      }
    },
    {
      label: 'h3 res 9 1000 parts in 1.4 x 1.4',
      features: scatteredH3,
      expectedBoundsCandidateOverflow: 0,
      options: {
        family: 'h3',
        resolution: 9,
        candidateCapacity: 12_000_000,
        outputCapacity: 400_000,
        scanlineSlotCapacity: 1 << 16
      }
    }
  ];
}
