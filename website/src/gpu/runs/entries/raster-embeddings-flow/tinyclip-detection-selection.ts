// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUTinyCLIPDetectionSelection,
  getGPUTinyCLIPSelectionParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {bindAxes} from '../../interaction';
import {readFloat32, readUint32} from '../raster-bands-indices/support/labels';
import {parameters} from './tinyclip-detection-selection.parameters';

const CANDIDATE_COUNT = 6;

export function allocateTinyCLIPSelection(builder: RunBuilder, id: string, capacity: number) {
  const scores = builder.allocate(`${id}-scores`, 'float32', capacity);
  const boxes = builder.allocate(`${id}-boxes`, 'float32x4', capacity);
  const objectRows = builder.allocate(`${id}-rows`, 'uint32', capacity);
  const objectIds = builder.allocate(`${id}-ids`, 'uint32', capacity);
  const count = builder.allocate(`${id}-count`, 'uint32', 1);
  const complete = builder.allocate(`${id}-complete`, 'uint32', 1);
  return {
    scores,
    boxes,
    count,
    objectIds,
    output: {
      scores: scores.view,
      boxes: boxes.view,
      objectRows: objectRows.view,
      objectIds: objectIds.view,
      status: {
        count: count.view,
        requiredCount: builder.allocate(`${id}-required`, 'uint32', 1).view,
        overflow: builder.allocate(`${id}-overflow`, 'uint32', 1).view,
        complete: complete.view
      }
    }
  };
}

function boxLines(boxes: Float32Array, count: number) {
  const lines = new Float32Array(count * 16);
  for (let row = 0; row < count; row++) {
    const [left, top, right, bottom] = boxes.subarray(4 * row, 4 * row + 4);
    lines.set(
      [
        left,
        top,
        right,
        top,
        right,
        top,
        right,
        bottom,
        right,
        bottom,
        left,
        bottom,
        left,
        bottom,
        left,
        top
      ],
      row * 16
    );
  }
  return lines;
}

export default defineOperationRun({
  parameters,
  caption:
    'Supplied crop vectors and detector boxes. Outlines mark the matches retained by TinyCLIP.',
  createInputs({world}) {
    return {
      boxes: Float32Array.from({length: 4 * CANDIDATE_COUNT}, (_, index) => {
        const row = Math.floor(index / 4);
        const left = (0.1 + 0.29 * (row % 3)) * world.width;
        const top = row < 3 ? 0.83 : 0.43;
        return [left, top, left + 0.21 * world.width, top - 0.24][index % 4];
      })
    };
  },
  build(builder, {boxes}) {
    // The selector consumes tile pixels with y down; display uses y up.
    const pixelBoxes = boxes.map((value, index) => (index % 2 ? 1 - value : value));
    const cutoff = builder.allocate('cutoff', 'float32', 1);
    const live = builder.allocate('live-detector-count', 'uint32', 1);
    const selection = allocateTinyCLIPSelection(builder, 'selected', CANDIDATE_COUNT);
    const similarities = [0.95, 0.25, -0.45, 0.55, -0.8, 0.75];
    builder.graph.add(
      new GPUTinyCLIPDetectionSelection({
        embeddingWidth: 2,
        text: {
          embedding: builder.upload('text', 'float32', Float32Array.of(1, 0)).view,
          status: {complete: builder.upload('text-complete', 'uint32', Uint32Array.of(1)).view}
        },
        imageEmbeddings: builder.upload(
          'crops',
          'float32',
          Float32Array.from(similarities.flatMap(score => [score, Math.sqrt(1 - score * score)]))
        ).view,
        imageComplete: builder.upload(
          'crop-complete',
          'uint32',
          new Uint32Array(CANDIDATE_COUNT).fill(1)
        ).view,
        detections: {
          boxes: builder.upload('detector-boxes', 'float32x4', pixelBoxes).view,
          status: {count: live.view}
        },
        objectIds: builder.upload(
          'detector-ids',
          'uint32',
          Uint32Array.of(91, 434, 27, 76, 16, 308)
        ).view,
        parameters: cutoff.view,
        output: selection.output
      })
    );
    return {
      outputs: {
        ...selection,
        backdrop: builder.upload('candidates', 'float32x4', boxLines(boxes, CANDIDATE_COUNT))
      },
      update(current) {
        cutoff.write(getGPUTinyCLIPSelectionParameterValues(current.minimumSimilarity));
        live.write(Uint32Array.of(current.count));
      }
    };
  },
  async afterRun({outputs, upload}) {
    const [[count], boxes] = await Promise.all([
      readUint32(outputs.count),
      readFloat32(outputs.boxes)
    ]);
    const display = boxes.map((value, index) => (index % 2 ? 1 - value : value));
    return count ? upload('selected-outlines', 'float32x4', boxLines(display, count)) : null;
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'filter detector boxes',
    x: 'minimumSimilarity',
    y: 'count',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'dot', at: [pointer.x, pointer.y]}],
      readout: `Cutoff ${values.minimumSimilarity.toFixed(2)} · ${values.count} live`
    })
  }),
  draw: ({outputs, extra, theme}) => [
    {layer: 'lines', context: true, segments: outputs.backdrop, color: [...theme.ink, 0.35]},
    ...(extra
      ? [{layer: 'lines' as const, segments: extra, color: [...theme.ink, 1] as const}]
      : [])
  ]
});
