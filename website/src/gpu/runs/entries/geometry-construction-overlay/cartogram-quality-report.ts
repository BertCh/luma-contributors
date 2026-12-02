// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCartogramQualityReportParameterValues,
  GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH,
  GPUCartogramQualityReport
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './cartogram-quality-report.parameters';
import {addKernelPass} from './shared/kernel';

const REGION_COUNT = 2;
const VERTICES_PER_RING = 4;
const CROSSING_CAPACITY = 8;
const REST: [number, number] = [0.72, 0.48];
const CAPTION = 'Drag to move. Fill shows area error, dots show shift, red marks crossings.';
const MOVED_HALF_WIDTH = 0.105;
const MOVED_HALF_HEIGHT = 0.13;

function rectangle(centerX: number, centerY: number, halfWidth: number, halfHeight: number) {
  return [
    centerX - halfWidth,
    centerY - halfHeight,
    centerX + halfWidth,
    centerY - halfHeight,
    centerX + halfWidth,
    centerY + halfHeight,
    centerX - halfWidth,
    centerY + halfHeight
  ];
}

export default defineOperationRun({
  parameters,
  caption: CAPTION,
  createInputs({world}) {
    // Adapt the two-ring identity and boundary-crossing fixtures to a shared planar view.
    const {width} = world;
    const centers = Float32Array.of(0.3 * width, 0.56, REST[0] * width, 1 - REST[1]);
    return {
      before: Float32Array.of(
        ...rectangle(0.27 * width, 0.53, 0.13 * width, 0.15),
        ...rectangle(0.73 * width, 0.45, 0.13 * width, 0.15)
      ),
      after: Float32Array.of(
        ...rectangle(centers[0], centers[1], 0.15 * width, 0.18),
        ...rectangle(centers[2], centers[3], MOVED_HALF_WIDTH * width, MOVED_HALF_HEIGHT)
      ),
      centers,
      width
    };
  },
  build(builder, inputs) {
    const before = builder.upload('original-positions', 'float32x2', inputs.before);
    const after = builder.upload('moved-positions', 'float32x2', inputs.after);
    const centers = builder.upload('moved-centers', 'float32x2', inputs.centers);
    const owners = builder.upload('triangle-owners', 'uint32', Uint32Array.of(0, 0, 1, 1));
    const triangles = builder.upload(
      'triangles',
      'uint32x3',
      Uint32Array.of(0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7)
    );
    const outlines = builder.upload(
      'outlines',
      'uint32x2',
      Uint32Array.of(0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4)
    );
    const geometry = (positions: typeof before, label: string) => ({
      positions: positions.view,
      featureOffsets: builder.upload(`${label}-features`, 'uint32', Uint32Array.of(0, 1, 2)).view,
      polygonOffsets: builder.upload(`${label}-polygons`, 'uint32', Uint32Array.of(0, 1, 2)).view,
      ringOffsets: builder.upload(`${label}-rings`, 'uint32', Uint32Array.of(0, 4, 8)).view
    });
    const weights = builder.allocate('target-weights', 'float32', REGION_COUNT);
    const controls = builder.allocate(
      'quality-controls',
      'float32',
      GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH
    );
    const area = builder.allocate('area-error', 'float32', REGION_COUNT);
    const position = builder.allocate('position-error', 'float32', REGION_COUNT);
    const shape = builder.allocate('shape-error', 'float32', REGION_COUNT);
    const leftRows = builder.allocate('left-crossing-rows', 'uint32', CROSSING_CAPACITY);
    const rightRows = builder.allocate('right-crossing-rows', 'uint32', CROSSING_CAPACITY);
    const count = builder.allocate('crossing-count', 'uint32', 1);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUCartogramQualityReport({
        before: geometry(before, 'original'),
        after: geometry(after, 'moved'),
        values: weights.view,
        parameters: controls.view,
        shapeGridSize: 16,
        topologyGridSize: 8,
        maximumCrossingPairs: CROSSING_CAPACITY,
        output: {
          relativeAreaError: area.view,
          positionError: position.view,
          shapeError: shape.view,
          validity: builder.allocate('validity', 'uint32', REGION_COUNT).view,
          meanAreaError: builder.allocate('mean-area-error', 'float32', 1).view,
          maximumAreaError: builder.allocate('maximum-area-error', 'float32', 1).view,
          status: {invalidCount: status('invalid-count'), approximation: status('approximation')},
          crossings: {
            leftRows: leftRows.view,
            rightRows: rightRows.view,
            status: {
              count: count.view,
              requiredCount: status('required-crossing-count'),
              overflow: status('crossing-overflow'),
              complete: status('crossing-complete'),
              unresolvedCount: status('unresolved-crossing-count')
            }
          }
        }
      })
    );

    const leftEdges = builder.allocate('left-crossing-edges', 'float32x4', CROSSING_CAPACITY);
    const rightEdges = builder.allocate('right-crossing-edges', 'float32x4', CROSSING_CAPACITY);
    addKernelPass(builder, {
      id: 'draw-cartogram-crossing-edges',
      invocationCount: CROSSING_CAPACITY,
      bindings: [
        {name: 'positions', buffer: after, access: 'read'},
        {name: 'count', buffer: count, access: 'read'},
        {name: 'leftRows', buffer: leftRows, access: 'read'},
        {name: 'rightRows', buffer: rightRows, access: 'read'},
        {name: 'leftEdges', buffer: leftEdges, access: 'read_write'},
        {name: 'rightEdges', buffer: rightEdges, access: 'read_write'}
      ],
      declarations: /* wgsl */ `
fn edgeAt(row: u32) -> vec4f {
  let ringSize = ${VERTICES_PER_RING}u;
  let ringStart = (row / ringSize) * ringSize;
  let next = ringStart + (row + 1u) % ringSize;
  return vec4f(positions[positionsOffset + row], positions[positionsOffset + next]);
}`,
      body: /* wgsl */ `
  if (index < count[countOffset]) {
    leftEdges[leftEdgesOffset + index] = edgeAt(leftRows[leftRowsOffset + index]);
    rightEdges[rightEdgesOffset + index] = edgeAt(rightRows[rightRowsOffset + index]);
  }`
    });

    return {
      outputs: {
        before,
        after,
        owners,
        triangles,
        outlines,
        area,
        position,
        centers,
        shape,
        count,
        leftEdges,
        rightEdges
      },
      update: ({values, positionScale}) => {
        weights.write(Float32Array.of(values, 1));
        controls.write(getGPUCartogramQualityReportParameterValues(positionScale));
        after.write(inputs.after);
        centers.write(inputs.centers);
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move right region',
    rest: REST,
    resolve(pointer, {inputs, outputs, peek}) {
      const centerX = Math.fround(Math.min(0.89, Math.max(0.11, pointer.unitX)) * inputs.width);
      const centerY = Math.fround(Math.min(0.86, Math.max(0.14, 1 - pointer.unitY)));
      const changed = centerX !== inputs.centers[2] || centerY !== inputs.centers[3];
      if (changed) {
        inputs.after.set(
          rectangle(centerX, centerY, MOVED_HALF_WIDTH * inputs.width, MOVED_HALF_HEIGHT),
          2 * VERTICES_PER_RING
        );
        inputs.centers.set([centerX, centerY], 2);
      }
      const count = peek(outputs.count)?.[0];
      const shape = peek(outputs.shape)?.[1];
      return {
        rerun: changed,
        glyphs: [{shape: 'ring', at: [centerX, centerY], radius: 0.026}],
        readout:
          count === undefined
            ? 'Measuring regions'
            : `Crossings ${count}${Number.isFinite(shape) ? ` · shape ${shape?.toFixed(2)}` : ''}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'segments', context: true, nodes: outputs.before, edges: outputs.outlines, radius: 2},
    {
      layer: 'polygons',
      positions: outputs.after,
      indices: outputs.triangles,
      owners: outputs.owners,
      values: outputs.area,
      triangleCount: 4,
      range: [0, 0.85],
      alpha: 0.72
    },
    {layer: 'segments', nodes: outputs.after, edges: outputs.outlines, radius: 1.2},
    {
      layer: 'dots',
      positions: outputs.centers,
      values: outputs.position,
      count: REGION_COUNT,
      range: [0, 1.5],
      radius: 7
    },
    {
      layer: 'lines',
      segments: outputs.leftEdges,
      count: outputs.count,
      color: [0.96, 0.22, 0.14, 1],
      radius: 3
    },
    {
      layer: 'lines',
      segments: outputs.rightEdges,
      count: outputs.count,
      color: [0.96, 0.22, 0.14, 1],
      radius: 3
    }
  ]
});
