// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPULabelConflictGraphParameterValues,
  GPULabelConflictGraph
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {addBoxSegments, addKernel} from './shared/shape-segments';
import {parameters} from './label-conflict-graph.parameters';

const REST = [0.5, 0.5] as const;
const SCENE_UNITS = 32;
// Adapt the boundary fixture's overlaps, shared owners and touching edges around
// a movable candidate from the replay fixture.
const FIXED_CANDIDATES = [
  [3, 17, 10, 21, 1],
  [6, 19, 13, 23, 2],
  [5, 16, 8, 20, 1],
  [10, 14, 15, 17, 3],
  [12, 15, 18, 19, 4],
  [16, 12, 22, 16, 5],
  [18, 16, 25, 20, 6],
  [21, 18, 29, 22, 7],
  [24, 20, 29, 24, 7],
  [22, 10, 27, 14, 8],
  [6, 9, 12, 13, 9]
];

type SceneCenter = readonly [number, number];
type SceneSize = {width: number; height: number};

function getMovingBox(center: SceneCenter, world: SceneSize, width: number) {
  const [x, y] = center;
  const halfWidth = width / (2 * SCENE_UNITS);
  const halfHeight = 2 / SCENE_UNITS;
  return [
    Math.fround((x - halfWidth) * world.width),
    Math.fround((y - halfHeight) * world.height),
    Math.fround((x + halfWidth) * world.width),
    Math.fround((y + halfHeight) * world.height)
  ] as const;
}

function snapUnit(value: number): number {
  return Math.max(6, Math.min(26, Math.round(value * SCENE_UNITS))) / SCENE_UNITS;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumPairs'],
  caption: 'Lines connect conflicting boxes. Drag the dashed box to change the overlaps.',
  createInputs({world}) {
    const rowCount = FIXED_CANDIDATES.length + 1;
    const boxes = new Float32Array(rowCount * 4);
    const featureIds = new Uint32Array(rowCount);
    for (const [
      index,
      [minimumX, minimumY, maximumX, maximumY, owner]
    ] of FIXED_CANDIDATES.entries()) {
      const row = index + 1;
      boxes.set(
        [
          (minimumX / SCENE_UNITS) * world.width,
          (minimumY / SCENE_UNITS) * world.height,
          (maximumX / SCENE_UNITS) * world.width,
          (maximumY / SCENE_UNITS) * world.height
        ],
        row * 4
      );
      featureIds[row] = owner;
    }
    return {boxes, featureIds, world, center: [REST[0], 1 - REST[1]] as SceneCenter};
  },
  build(builder, inputs, {maximumPairs}) {
    const rowCount = inputs.featureIds.length;
    const boxes = builder.upload('boxes', 'float32x4', inputs.boxes);
    const featureIds = builder.upload('feature-ids', 'uint32', inputs.featureIds);
    const grid = builder.upload(
      'grid',
      'float32',
      getGPULabelConflictGraphParameterValues({cellSize: inputs.world.height / 4})
    );
    const leftRows = builder.allocate('left-rows', 'uint32', maximumPairs);
    const rightRows = builder.allocate('right-rows', 'uint32', maximumPairs);
    const count = builder.allocate('count', 'uint32', 1);
    const requiredCount = builder.allocate('required-count', 'uint32', 1);
    builder.graph.add(
      new GPULabelConflictGraph({
        boxes: boxes.view,
        featureIds: featureIds.view,
        parameters: grid.view,
        maximumPairs,
        output: {
          leftRows: leftRows.view,
          rightRows: rightRows.view,
          degrees: builder.allocate('degrees', 'uint32', rowCount).view,
          offsets: builder.allocate('offsets', 'uint32', rowCount + 1).view,
          neighbors: builder.allocate('neighbors', 'uint32', 2 * maximumPairs).view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: builder.allocate('overflow', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view
          }
        }
      })
    );
    const links = builder.allocate('conflict-links', 'float32x4', maximumPairs);
    addKernel(builder, {
      id: 'draw-conflict-links',
      invocationCount: maximumPairs,
      bindings: [
        {name: 'boxes', buffer: boxes, access: 'read'},
        {name: 'leftRows', buffer: leftRows, access: 'read'},
        {name: 'rightRows', buffer: rightRows, access: 'read'},
        {name: 'pairCount', buffer: count, access: 'read'},
        {name: 'links', buffer: links, access: 'read_write'}
      ],
      body: `if (index >= pairCount[pairCountOffset]) { return; }
  let left = boxesOffset + 4u * leftRows[leftRowsOffset + index];
  let right = boxesOffset + 4u * rightRows[rightRowsOffset + index];
  let link = linksOffset + 4u * index;
  links[link] = (boxes[left] + boxes[left + 2u]) * 0.5;
  links[link + 1u] = (boxes[left + 1u] + boxes[left + 3u]) * 0.5;
  links[link + 2u] = (boxes[right] + boxes[right + 2u]) * 0.5;
  links[link + 3u] = (boxes[right + 1u] + boxes[right + 3u]) * 0.5;`
    });
    return {
      outputs: {
        outlines: addBoxSegments(builder, 'candidates', boxes),
        links,
        count,
        requiredCount
      },
      update(values) {
        inputs.boxes.set(getMovingBox(inputs.center, inputs.world, values.boxWidth));
        boxes.write(inputs.boxes);
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move the box',
    rest: REST,
    resolve(pointer, {inputs, values, outputs, peek}) {
      const center = [snapUnit(pointer.unitX), snapUnit(1 - pointer.unitY)] as const;
      const changed = center[0] !== inputs.center[0] || center[1] !== inputs.center[1];
      inputs.center = center;
      const [minimumX, minimumY, maximumX, maximumY] = getMovingBox(
        center,
        inputs.world,
        values.boxWidth
      );
      const count = peek(outputs.count)?.[0];
      const requiredCount = peek(outputs.requiredCount)?.[0];
      return {
        rerun: changed,
        glyphs: [
          {shape: 'box', minimum: [minimumX, minimumY], maximum: [maximumX, maximumY], dashed: true}
        ],
        readout: `${count ?? '…'}/${requiredCount ?? '…'} conflicts kept`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {layer: 'lines', context: true, segments: outputs.outlines, radius: 1.2},
    {
      layer: 'lines',
      segments: outputs.links,
      count: outputs.count,
      radius: 5,
      color: [...theme.categories[1], 1]
    }
  ]
});
