// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  addPhysarumTrailNetworkRecipe,
  getGPURasterSkeletonNetworkParameterValues,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes, formatNumber} from '../../interaction';
import {addPackedSegments} from '../geometry-construction-overlay/shared/lines';
import {parameters} from './physarum-trail-network.parameters';
import {drawRaster} from './support/bands';

const COLUMNS = 24;
const ROWS = 18;
const NODE_CAPACITY = 32;
const EDGE_CAPACITY = 32;
const VERTEX_CAPACITY = 128;

type TrailInputs = {
  columns: number;
  rows: number;
  concentrations: Float32Array;
  validity: Uint32Array;
  world: {width: number; height: number};
};

type TrailOutputs = {
  source: RunBuffer<'float32'>;
  segments: RunBuffer<'float32x4'>;
  edgeCount: RunBuffer<'uint32'>;
  complete: RunBuffer<'uint32'>;
};

export default defineOperationRun<TrailInputs, TrailOutputs>({
  parameters,
  caption: 'A synthetic trail snapshot with a branching path and a closed loop.',
  createInputs({world}) {
    const concentrations = new Float32Array(COLUMNS * ROWS).fill(0.08);
    const validity = new Uint32Array(concentrations.length).fill(1);
    const setCell = (column: number, row: number, value: number) => {
      concentrations[row * COLUMNS + column] = value;
    };
    // Adapt the independent branch and diamond loop from the headless fixture.
    for (let row = 5; row <= 13; row++) {
      const halfWidth = 4 - Math.abs(9 - row);
      setCell(6 - halfWidth, row, 0.94);
      setCell(6 + halfWidth, row, 0.94);
    }
    for (let column = 12; column <= 21; column++) {
      setCell(column, 9, column < 17 ? 0.64 : 0.96);
    }
    for (let row = 3; row < 9; row++) setCell(17, row, 0.82);
    for (let row = 10; row <= 14; row++) setCell(17, row, 0.48);
    setCell(17, 15, 0.96);
    validity[15 * COLUMNS + 17] = 0;
    return {columns: COLUMNS, rows: ROWS, concentrations, validity, world};
  },
  build(builder, {columns, rows, concentrations, validity, world}) {
    const {allocate, graph, upload} = builder;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      origin: [0, rows],
      cellSize: 1
    });
    const source = upload('trail', 'float32', concentrations);
    const threshold = allocate('threshold', 'float32', 1);
    const affine = builder.own(
      new GPUParameterBuffer(builder.device, {
        id: 'trail-affine',
        format: 'float32',
        length: getGPURasterSkeletonNetworkParameterValues({grid}).length
      })
    );
    const word = (name: string) => allocate(name, 'uint32', 1);
    const compactStatus = (name: string, count: RunBuffer<'uint32'>) => ({
      count: count.view,
      requiredCount: word(`${name}-required`).view,
      overflow: word(`${name}-overflow`).view
    });
    const snapshotWord = (name: string, value: number) =>
      upload(name, 'uint32', Uint32Array.of(value)).view;
    const edgeCount = word('edge-count');
    const complete = word('complete');
    const vertices = allocate('vertices', 'float32x2', VERTEX_CAPACITY);
    const offsets = allocate('polyline-offsets', 'uint32', EDGE_CAPACITY + 1);
    addPhysarumTrailNetworkRecipe(graph, {
      grid,
      input: {
        id: 'trail',
        format: 'float32',
        storage: {kind: 'buffer', values: source.view},
        validity: upload('validity', 'uint32', validity).view
      },
      inputStatus: {
        iterationCount: snapshotWord('source-steps', 0),
        iterationLimitReached: snapshotWord('source-step-limit', 0),
        invalidCount: snapshotWord('source-invalid-count', 0),
        complete: snapshotWord('snapshot-complete', 1)
      },
      threshold: threshold.view,
      parameters: affine,
      maximumThinningIterations: 3,
      maximumIterations: 4,
      output: {
        nodes: {
          positions: allocate('node-positions', 'float32x2', NODE_CAPACITY).view,
          status: compactStatus('nodes', word('node-count'))
        },
        edges: {
          endpoints: allocate('endpoints', 'uint32x2', EDGE_CAPACITY).view,
          polylineOffsets: offsets.view,
          vertices: vertices.view,
          lengths: allocate('lengths', 'float32', EDGE_CAPACITY).view,
          sourceFeatureRows: allocate('source-cells', 'uint32', EDGE_CAPACITY).view,
          endAttachmentCells: allocate('end-cells', 'uint32', EDGE_CAPACITY).view,
          status: {
            ...compactStatus('edges', edgeCount),
            vertexCount: word('vertex-count').view,
            requiredVertexCount: word('required-vertex-count').view
          }
        },
        status: {
          complete: complete.view,
          approximation: word('approximation').view,
          converged: word('converged').view,
          iterationCount: word('iteration-count').view,
          iterationLimitReached: word('iteration-limit').view
        }
      }
    });
    const {segments} = addPackedSegments(builder, 'trail', vertices, offsets, {
      lineCount: edgeCount,
      transform: {scale: [world.width / columns, world.height / rows], offset: [0, 0]}
    });
    return {
      outputs: {source, segments, edgeCount, complete},
      update(current) {
        threshold.write(Float32Array.of(current.threshold));
        affine.write(
          getGPURasterSkeletonNetworkParameterValues({
            grid,
            minimumSpurLength: current.minimumSpurLength
          })
        );
      }
    };
  },
  interaction: bindAxes<TrailInputs, TrailOutputs>(parameters, {
    kind: 'pad',
    hint: 'filter and prune',
    x: 'threshold',
    y: 'minimumSpurLength',
    decorate(values, pointer, {outputs, peek}) {
      const edgeCount = peek(outputs.edgeCount)?.[0];
      const complete = peek(outputs.complete)?.[0];
      const threshold = formatNumber(values.threshold);
      const spurLength = formatNumber(values.minimumSpurLength, 1);
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `threshold ${threshold} · spur ${spurLength}${
          edgeCount === undefined ? '' : ` · ${edgeCount} edges`
        }${complete === 0 ? ' · partial' : ''}`
      };
    }
  }),
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.source, {context: true, range: [0, 1], fade: true}),
    {layer: 'lines', segments: outputs.segments, radius: 2}
  ]
});
