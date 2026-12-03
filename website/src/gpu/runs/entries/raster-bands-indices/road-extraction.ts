// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addRoadExtractionRecipe,
  getGPURasterSkeletonNetworkParameterValues,
  getGPURoadExtractionThresholdValues
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes, formatNumber} from '../../interaction';
import {addPackedSegments} from '../geometry-construction-overlay/shared/lines';
import {parameters} from './road-extraction.parameters';
import {drawRaster} from './support/bands';
import {getCellAt, getCellBox} from './support/gestures';

type RoadInputs = {
  columns: number;
  rows: number;
  values: Float32Array;
  world: {width: number; height: number};
};
type RoadOutputs = {
  probability: RunBuffer<'float32'>;
  segments: RunBuffer<'float32x4'>;
  arcCount: RunBuffer<'uint32'>;
  complete: RunBuffer<'uint32'>;
};

export default defineOperationRun<RoadInputs, RoadOutputs>({
  parameters,
  caption: 'Synthetic road probabilities behind the extracted, connected centerlines.',
  createInputs: ({random, world}) => {
    const columns = 24;
    const rows = 16;
    const values = Float32Array.from({length: columns * rows}, () => 0.08 + 0.19 * random());
    const setCell = (column: number, row: number, value: number) => {
      values[row * columns + column] = value;
    };
    // Like the GPU gap fixture, both halves of the street are seeded on either side of a gap.
    for (let column = 2; column <= 21; column++) setCell(column, 7, 0.69);
    setCell(9, 7, 0.18);
    setCell(2, 7, 1);
    setCell(21, 7, 1);
    for (let row = 8; row <= 13; row++) setCell(15, row, 0.64 - 0.033 * (row - 8));
    for (let column = 15; column <= 20; column++) setCell(column, 13, 0.47);
    // Separate weak streets each have a seed at a different confidence.
    for (let column = 3; column <= 11; column++) setCell(column, 3, 0.57);
    setCell(3, 3, 0.83);
    for (let column = 3; column <= 9; column++) setCell(column, 12, 0.61);
    setCell(3, 12, 0.92);
    return {columns, rows, values, world};
  },
  build(builder, {columns, rows, values, world}) {
    const nodeCapacity = 96;
    const edgeCapacity = 128;
    const vertexCapacity = 512;
    const {allocate, graph} = builder;
    const word = (name: string) => allocate(name, 'uint32', 1);
    const status = (name: string, count = word(`${name}-count`)) => ({
      count: count.view,
      requiredCount: word(`${name}-required`).view,
      overflow: word(`${name}-overflow`).view
    });
    const grid = {
      width: columns,
      height: rows,
      affine: [world.width / columns, 0, 0, 0, -world.height / rows, world.height] as const,
      pixelInterpretation: 'area' as const
    };
    const probability = builder.upload('probability', 'float32', values);
    const thresholds = allocate('thresholds', 'float32', 2);
    const affine = builder.upload(
      'skeleton-parameters',
      'float32',
      getGPURasterSkeletonNetworkParameterValues({grid, minimumSpurLength: 0.13})
    );
    const edgeCount = word('edge-count');
    const arcCount = word('arc-count');
    const complete = word('complete');
    const positions = allocate('noding-positions', 'float32x2', vertexCapacity + 2 * edgeCapacity);
    const lineOffsets = allocate('noding-offsets', 'uint32', edgeCapacity + 1);
    addRoadExtractionRecipe(graph, {
      grid,
      input: {
        id: 'road-probability',
        format: 'float32',
        storage: {kind: 'buffer', values: probability.view}
      },
      thresholds: thresholds.view,
      parameters: affine.view,
      closingRadius: 1,
      maximumHysteresisIterations: 24,
      maximumThinningIterations: 8,
      maximumIterations: 4,
      output: {
        skeleton: {
          nodes: {
            positions: allocate('nodes', 'float32x2', nodeCapacity).view,
            status: status('nodes')
          },
          edges: {
            endpoints: allocate('endpoints', 'uint32x2', edgeCapacity).view,
            lengths: allocate('lengths', 'float32', edgeCapacity).view,
            polylineOffsets: allocate('polyline-offsets', 'uint32', edgeCapacity + 1).view,
            vertices: allocate('vertices', 'float32x2', vertexCapacity).view,
            sourceFeatureRows: allocate('sources', 'uint32', edgeCapacity).view,
            endAttachmentCells: allocate('attachments', 'uint32', edgeCapacity).view,
            status: {
              ...status('edges', edgeCount),
              vertexCount: word('vertex-count').view,
              requiredVertexCount: word('vertices-required').view
            }
          },
          status: {
            complete: word('skeleton-complete').view,
            approximation: word('approximation').view,
            converged: word('converged').view,
            iterationCount: word('iteration-count').view,
            iterationLimitReached: word('iteration-limit-reached').view
          }
        },
        csrStorage: {
          offsets: allocate('csr-offsets', 'uint32', nodeCapacity + 1).view,
          neighbors: allocate('csr-neighbors', 'uint32', 2 * edgeCapacity).view,
          weights: allocate('csr-weights', 'float32', 2 * edgeCapacity).view
        },
        noding: {positions: positions.view, lineOffsets: lineOffsets.view},
        status: {count: arcCount.view, complete: complete.view, overflow: word('overflow').view}
      }
    });
    const {segments} = addPackedSegments(builder, 'roads', positions, lineOffsets, {
      lineCount: edgeCount
    });
    return {
      outputs: {probability, segments, arcCount, complete},
      update: ({lowThreshold, highThreshold}) =>
        thresholds.write(getGPURoadExtractionThresholdValues({lowThreshold, highThreshold}))
    };
  },
  interaction: bindAxes<RoadInputs, RoadOutputs>(parameters, {
    kind: 'pad',
    hint: 'set hysteresis thresholds',
    x: 'lowThreshold',
    y: 'highThreshold',
    decorate: ({lowThreshold, highThreshold}, pointer, {inputs, outputs, world, peek}) => {
      const {column, row} = getCellAt(inputs, world, pointer);
      const arcCount = peek(outputs.arcCount)?.[0];
      const complete = peek(outputs.complete)?.[0];
      const thresholds = `low ${formatNumber(lowThreshold, 2)} · high ${formatNumber(highThreshold, 2)}`;
      return {
        glyphs: [getCellBox(inputs, world, column, row)],
        readout:
          arcCount === undefined
            ? thresholds
            : `${thresholds} · ${arcCount} routing arcs${complete === 0 ? ' · partial' : ''}`
      };
    }
  }),
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.probability, {context: true, range: [0, 1]}),
    {layer: 'lines', segments: outputs.segments, radius: 2.5}
  ]
});
