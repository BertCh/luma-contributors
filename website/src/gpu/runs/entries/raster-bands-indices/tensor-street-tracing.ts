// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUTensorFieldStreetTracing,
  getGPUTensorFieldStreetTracingParameterValues,
  getGPUTensorStreetBasisValues,
  GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-network';
import {makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {readFloat32, readUint32} from './support/labels';
import {parameters} from './tensor-street-tracing.parameters';

const COLUMNS = 24;
const ROWS = 18;
const SEED_COLUMNS = 8;
const SEED_ROWS = 6;
const STEPS_PER_DIRECTION = 30;
const LINE_CAPACITY = 2 * SEED_COLUMNS * SEED_ROWS;
const POSITION_CAPACITY = LINE_CAPACITY * (2 * STEPS_PER_DIRECTION + 1);
const NODE_CAPACITY = 512;
const PIECE_CAPACITY = 768;

export default defineOperationRun({
  parameters,
  caption: 'Major and minor streets follow a synthetic grid and radial field around a water mask.',
  createInputs({world}) {
    const grid = makeGPURasterMetadata({
      width: COLUMNS,
      height: ROWS,
      cellSize: 1,
      origin: [0, ROWS]
    });
    // Adapt the headless grid/radial blend and blocked-cell fixtures to a larger seed lattice.
    const basis = getGPUTensorStreetBasisValues([
      {kind: 'grid', center: [12, 9], angle: 0.32, weight: 0.65},
      {kind: 'radial', center: [7, 10], weight: 0.25, decay: 0.045}
    ]);
    const water = Uint32Array.from({length: COLUMNS * ROWS}, (_, index) => {
      const row = Math.floor(index / COLUMNS);
      const column = index % COLUMNS;
      return Number(Math.abs(column - (17 + 1.6 * Math.sin(row * 0.32))) < 1);
    });
    return {grid, basis, water, scaleX: world.width / COLUMNS, scaleY: world.height / ROWS};
  },
  build(builder, {grid, basis, water}) {
    const source = builder.upload('water', 'uint32', water);
    const packed = builder.allocate(
      'parameters',
      'float32',
      GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH
    );
    const lineIds = builder.allocate('line-ids', 'uint32', LINE_CAPACITY);
    const lineOffsets = builder.allocate('line-offsets', 'uint32', LINE_CAPACITY + 1);
    const lineCount = builder.allocate('line-count', 'uint32', 1);
    const positions = builder.allocate('positions', 'float32x2', POSITION_CAPACITY);
    const word = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUTensorFieldStreetTracing({
        grid,
        basis: builder.upload('basis', 'float32', basis).view,
        waterMask: {id: 'water', format: 'uint32', storage: {kind: 'buffer', values: source.view}},
        parameters: packed.view,
        seed: builder.upload('seed', 'uint32', Uint32Array.of(5)).view,
        snapTolerance: builder.upload('snap-tolerance', 'float32', Float32Array.of(0)).view,
        seedColumns: SEED_COLUMNS,
        seedRows: SEED_ROWS,
        stepsPerDirection: STEPS_PER_DIRECTION,
        intersectionCapacity: 4096,
        output: {
          lines: {
            ids: lineIds.view,
            status: {
              count: lineCount.view,
              requiredCount: word('line-required-count'),
              overflow: word('line-overflow'),
              candidateOverflow: word('line-candidate-overflow')
            }
          },
          lineOffsets: lineOffsets.view,
          positions: positions.view,
          positionCount: word('position-count'),
          status: {
            validity: word('validity'),
            iterationCount: word('iteration-count'),
            converged: word('converged'),
            iterationLimitReached: word('iteration-limit-reached'),
            approximation: word('approximation'),
            complete: word('complete')
          },
          network: {
            nodes: {
              positions: builder.allocate('node-positions', 'float32x2', NODE_CAPACITY).view,
              status: {count: word('node-count')}
            },
            edges: {
              fromNodes: builder.allocate('edge-from', 'uint32', PIECE_CAPACITY).view,
              toNodes: builder.allocate('edge-to', 'uint32', PIECE_CAPACITY).view,
              lengths: builder.allocate('edge-lengths', 'float32', PIECE_CAPACITY).view
            },
            topology: {
              offsets: builder.allocate('csr-offsets', 'uint32', NODE_CAPACITY + 1).view,
              neighbors: builder.allocate('csr-neighbors', 'uint32', 2 * PIECE_CAPACITY).view,
              weights: builder.allocate('csr-weights', 'float32', 2 * PIECE_CAPACITY).view
            },
            pieces: {
              geometry: {
                kind: 'lines',
                positions: builder.allocate('piece-positions', 'float32x2', POSITION_CAPACITY).view,
                lineOffsets: builder.allocate('piece-offsets', 'uint32', PIECE_CAPACITY + 1).view
              },
              sourceFeatureRows: builder.allocate('piece-source-rows', 'uint32', PIECE_CAPACITY)
                .view,
              sourceFeatureIds: builder.allocate('piece-source-ids', 'uint32', PIECE_CAPACITY).view,
              status: {
                count: word('piece-count'),
                overflow: word('piece-overflow'),
                candidateOverflow: word('piece-candidate-overflow')
              }
            },
            status: {overflow: word('network-overflow'), uncertainCount: word('uncertain-count')}
          }
        }
      })
    );
    return {
      outputs: {source, lineIds, lineOffsets, lineCount, positions},
      update: ({separationDistance, stepLength}) =>
        packed.write(
          getGPUTensorFieldStreetTracingParameterValues(
            {separationDistance, stepLength, seedJitter: 0.25},
            grid
          )
        )
    };
  },
  async afterRun({inputs: {scaleX, scaleY}, outputs, upload}) {
    const [[lineCount], ids, offsets, positions] = await Promise.all([
      readUint32(outputs.lineCount),
      readUint32(outputs.lineIds),
      readUint32(outputs.lineOffsets),
      readFloat32(outputs.positions)
    ]);
    const families: [number[], number[]] = [[], []];
    for (let line = 0; line < lineCount; line++) {
      const segments = families[ids[line] % 2];
      for (let vertex = offsets[line]; vertex + 1 < offsets[line + 1]; vertex++) {
        segments.push(
          positions[2 * vertex] * scaleX,
          positions[2 * vertex + 1] * scaleY,
          positions[2 * vertex + 2] * scaleX,
          positions[2 * vertex + 3] * scaleY
        );
      }
    }
    return families.map((segments, family) => ({
      segments: upload(
        `streets-${family}`,
        'float32x4',
        segments.length ? Float32Array.from(segments) : new Float32Array(4)
      ),
      count: segments.length / 4
    }));
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust street spacing',
    x: 'separationDistance',
    y: 'stepLength',
    decorate(_values, pointer) {
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]
      };
    }
  }),
  draw: ({outputs, extra, theme}) => [
    {
      layer: 'raster',
      values: outputs.source,
      columns: COLUMNS,
      rows: ROWS,
      context: true,
      ramp: 'sequential',
      range: [0, 1],
      fade: true,
      alpha: 0.34
    },
    ...(extra ?? []).map(({segments, count}, family) => ({
      layer: 'lines' as const,
      segments,
      count,
      color: [...theme.categories[family], 1] as const,
      radius: family === 0 ? 1.5 : 1
    }))
  ]
});
