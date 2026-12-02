// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUFlowCartogramParameterValues,
  GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH,
  GPUFlowCartogram
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './flow-cartogram.parameters';
import {addKernelPass} from './shared/kernel';

const COLUMNS = 16;
const ROWS = 8;
const REGION_SIDE = 6;
const RING_LENGTH = 4 * REGION_SIDE;
const EDGE_SUBDIVISION_COUNT = 4;

export default defineOperationRun({
  parameters,
  caption: 'Two regions deform toward a 3:1 area ratio. Faint outlines show the input.',
  createInputs({world}) {
    // The padded two-region GPU fixture, scaled to the canvas with matching seam samples.
    const cellSize = Math.min(world.width / COLUMNS, world.height / ROWS) * 0.92;
    const originX = (world.width - COLUMNS * cellSize) / 2;
    const originY = (world.height - ROWS * cellSize) / 2;
    const grid: GPURasterMetadata = {
      width: COLUMNS,
      height: ROWS,
      affine: [cellSize, 0, originX, 0, cellSize, originY],
      pixelInterpretation: 'area'
    };
    const positions: number[] = [];
    const edges: number[] = [];
    const movedEdges: number[] = [];
    const movedRegions: number[] = [];
    for (const [region, left] of [2, 8].entries()) {
      const first = positions.length / 2;
      const right = left + REGION_SIDE;
      const bottom = 1;
      const top = bottom + REGION_SIDE;
      const addVertex = (column: number, row: number) => {
        const vertex = positions.length / 2;
        positions.push(originX + column * cellSize, originY + row * cellSize);
        const next = first + ((vertex - first + 1) % RING_LENGTH);
        edges.push(vertex, next);
        for (let step = 0; step < EDGE_SUBDIVISION_COUNT; step++) {
          const sample = vertex * EDGE_SUBDIVISION_COUNT + step;
          movedEdges.push(
            sample,
            step + 1 < EDGE_SUBDIVISION_COUNT ? sample + 1 : next * EDGE_SUBDIVISION_COUNT
          );
          movedRegions.push(region);
        }
      };
      for (let step = 0; step < REGION_SIDE; step++) addVertex(left + step, bottom);
      for (let step = 0; step < REGION_SIDE; step++) addVertex(right, bottom + step);
      for (let step = 0; step < REGION_SIDE; step++) addVertex(right - step, top);
      for (let step = 0; step < REGION_SIDE; step++) addVertex(left, top - step);
    }
    const centers: number[] = [];
    for (let row = 0; row < ROWS; row += 2) {
      for (let column = 0; column < COLUMNS; column += 2) {
        centers.push(originX + (column + 0.5) * cellSize, originY + (row + 0.5) * cellSize);
      }
    }
    return {
      grid,
      positions: Float32Array.from(positions),
      edges: Uint32Array.from(edges),
      movedEdges: Uint32Array.from(movedEdges),
      movedRegions: Uint32Array.from(movedRegions),
      centers: Float32Array.from(centers)
    };
  },
  build(builder, inputs) {
    const positions = builder.upload('source-positions', 'float32x2', inputs.positions);
    const edges = builder.upload('edges', 'uint32x2', inputs.edges);
    const movedEdges = builder.upload('moved-edges', 'uint32x2', inputs.movedEdges);
    const movedRegions = builder.upload('moved-regions', 'uint32', inputs.movedRegions);
    const weights = builder.upload('target-weights', 'float32', Float32Array.of(3, 1));
    const featureOffsets = builder.upload('feature-offsets', 'uint32', Uint32Array.of(0, 1, 2));
    const polygonOffsets = builder.upload('polygon-offsets', 'uint32', Uint32Array.of(0, 1, 2));
    const ringOffsets = builder.upload(
      'ring-offsets',
      'uint32',
      Uint32Array.of(0, RING_LENGTH, positions.length)
    );
    const controls = builder.allocate(
      'flow-controls',
      'float32',
      GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH
    );
    const moved = builder.allocate(
      'moved-positions',
      'float32x2',
      positions.length * EDGE_SUBDIVISION_COUNT
    );
    const movedRingOffsets = builder.allocate('moved-ring-offsets', 'uint32', ringOffsets.length);
    const displacement = builder.allocate('displacement', 'float32x2', COLUMNS * ROWS);
    const sourceRows = builder.allocate('source-rows', 'uint32', weights.length);
    const maxAreaError = builder.allocate('max-area-error', 'float32', 1);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUFlowCartogram({
        grid: inputs.grid,
        parameters: controls.view,
        positions: positions.view,
        featureOffsets: featureOffsets.view,
        polygonOffsets: polygonOffsets.view,
        ringOffsets: ringOffsets.view,
        values: weights.view,
        maximumIterations: 24,
        maximumCorrections: 1,
        edgeSubdivisionCount: EDGE_SUBDIVISION_COUNT,
        output: {
          positions: moved.view,
          ringOffsets: movedRingOffsets.view,
          displacement: displacement.view,
          sourceFeatureRows: sourceRows.view,
          maxAreaError: maxAreaError.view,
          status: {
            validity: status('validity'),
            iterationCount: status('iteration-count'),
            converged: status('converged'),
            iterationLimitReached: status('iteration-limit-reached'),
            candidateOverflow: status('candidate-overflow'),
            approximation: status('approximation'),
            unresolvedCount: status('unresolved-count'),
            crossingDetected: status('crossing-detected')
          }
        }
      })
    );
    const centers = builder.upload('centers', 'float32x2', inputs.centers);
    const vectors = builder.allocate('flow-vectors', 'float32x4', centers.length);
    addKernelPass(builder, {
      id: 'draw-cartogram-displacement',
      invocationCount: centers.length,
      bindings: [
        {name: 'centers', buffer: centers, access: 'read'},
        {name: 'displacement', buffer: displacement, access: 'read'},
        {name: 'vectors', buffer: vectors, access: 'read_write'}
      ],
      body: /* wgsl */ `
  let column = 2u * (index % ${COLUMNS / 2}u);
  let row = 2u * (index / ${COLUMNS / 2}u);
  let center = centers[centersOffset + index];
  let motion = displacement[displacementOffset + row * ${COLUMNS}u + column];
  vectors[vectorsOffset + index] = vec4f(center, center + motion);`
    });
    return {
      outputs: {positions, edges, movedEdges, movedRegions, moved, vectors},
      update: ({smoothing, minimumDensity}) =>
        controls.write(getGPUFlowCartogramParameterValues(inputs.grid, {smoothing, minimumDensity}))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'tune the flow',
    x: 'smoothing',
    y: 'minimumDensity',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {layer: 'segments', nodes: outputs.positions, edges: outputs.edges, context: true, radius: 1.5},
    {layer: 'lines', segments: outputs.vectors, alpha: 0.55, radius: 1},
    {
      layer: 'segments',
      nodes: outputs.moved,
      edges: outputs.movedEdges,
      values: outputs.movedRegions,
      ramp: 'categorical',
      radius: 2.5
    }
  ]
});
