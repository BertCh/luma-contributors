// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUInstanceDeduplicationParameterValues,
  GPUInstanceDeduplication
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './instance-deduplication.parameters';
import {readUint32} from './support/labels';

const WORDS_PER_OUTLINE = 16;
const THRESHOLD_GESTURE = bindAxes(parameters, {
  kind: 'level',
  hint: 'scrub IoU threshold',
  x: 'intersectionOverUnionThreshold',
  decorate: (_values, pointer) => ({glyphs: [{shape: 'curtain', x: pointer.x}]})
});

export default defineOperationRun({
  parameters,
  rebuildOn: ['classAgnostic'],
  buildCache: 2,
  caption: 'Synthetic overlapping detections. Bright outlines survived hard NMS.',
  createInputs({world}) {
    // Repeat the GPU spec’s three-box chain at different spacings. Offset the tied box
    // of the other class slightly so it can be seen when both classes survive.
    const boxes: number[] = [];
    const outlines: number[] = [];
    const scores: number[] = [];
    const classIds: number[] = [];
    for (const [row, spacing] of [1, 0.75, 0.5].entries()) {
      for (const [column, offset] of [0, spacing, 2 * spacing, 0.2].entries()) {
        const otherClass = column === 3;
        const left = (0.16 + offset * 0.136) * world.width;
        const right = left + 0.408 * world.width;
        const bottom = 0.7 - row * 0.26 + (otherClass ? 0.04 : 0);
        const top = bottom + 0.16;
        boxes.push(left, bottom, right, top);
        scores.push(otherClass ? 0.9 : 0.9 - column * 0.1);
        classIds.push(Number(otherClass));
        outlines.push(
          left,
          bottom,
          right,
          bottom,
          right,
          bottom,
          right,
          top,
          right,
          top,
          left,
          top,
          left,
          top,
          left,
          bottom
        );
      }
    }
    return {
      boxes: Float32Array.from(boxes),
      outlines: Float32Array.from(outlines),
      scores: Float32Array.from(scores),
      classIds: Uint32Array.from(classIds)
    };
  },
  build(builder, inputs, values) {
    const boxCount = inputs.scores.length;
    const parameterBuffer = builder.allocate('parameters', 'float32', 3);
    const ids = builder.allocate('ids', 'uint32', boxCount);
    const count = builder.allocate('count', 'uint32', 1);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUInstanceDeduplication({
        mode: 'boxes',
        classAgnostic: values.classAgnostic === 1,
        boxes: builder.upload('boxes', 'float32x4', inputs.boxes).view,
        scores: builder.upload('input-scores', 'float32', inputs.scores).view,
        classIds: builder.upload('class-ids', 'uint32', inputs.classIds).view,
        parameters: parameterBuffer.view,
        output: {
          ids: ids.view,
          scores: builder.allocate('selected-scores', 'float32', boxCount).view,
          status: {
            count: count.view,
            requiredCount: scalar('required-count'),
            overflow: scalar('overflow'),
            complete: scalar('complete'),
            invalidCount: scalar('invalid-count')
          }
        }
      })
    );
    return {
      outputs: {ids, count, outlines: builder.upload('outlines', 'float32x4', inputs.outlines)},
      update: current =>
        parameterBuffer.write(
          getGPUInstanceDeduplicationParameterValues({
            intersectionOverUnionThreshold: current.intersectionOverUnionThreshold
          })
        )
    };
  },
  async afterRun({inputs, outputs, upload}) {
    const [ids, count] = await Promise.all([readUint32(outputs.ids), readUint32(outputs.count)]);
    return [0, 1].flatMap(classId => {
      const rows = ids.subarray(0, count[0]).filter(row => inputs.classIds[row] === classId);
      if (rows.length === 0) return [];
      const segments = new Float32Array(rows.length * WORDS_PER_OUTLINE);
      for (const [index, row] of rows.entries()) {
        const offset = row * WORDS_PER_OUTLINE;
        segments.set(
          inputs.outlines.subarray(offset, offset + WORDS_PER_OUTLINE),
          index * WORDS_PER_OUTLINE
        );
      }
      return [{classId, segments: upload(`retained-class-${classId}`, 'float32x4', segments)}];
    });
  },
  interaction: {
    ...THRESHOLD_GESTURE,
    resolve(pointer, state) {
      const gesture = THRESHOLD_GESTURE.resolve(pointer, state);
      const threshold =
        gesture.values?.intersectionOverUnionThreshold ??
        state.values.intersectionOverUnionThreshold;
      const count = state.peek(state.outputs.count)?.[0];
      return {...gesture, readout: `IoU ${threshold.toFixed(2)} · ${count ?? '…'} kept`};
    }
  },
  draw: ({outputs, extra, theme}) => [
    {layer: 'lines', segments: outputs.outlines, context: true, radius: 0.65},
    ...(extra ?? []).map(({classId, segments}) => ({
      layer: 'lines' as const,
      segments,
      color: [...theme.categories[classId], 1] as const,
      radius: 1.25
    }))
  ]
});
