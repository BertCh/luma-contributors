// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatCodebookEncode,
  GPU_SPLAT_CODEBOOK_MISSING_INDEX
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {aimAround} from '../../interaction';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './splat-codebook-encode.parameters';

const FEATURE_COUNT = 8;
export const CODEBOOK_STATUS_FIELDS = ['complete', 'inputIncomplete', 'approximation'] as const;

// As in the retrieval fixture, only the first and last components carry the direction.
export function createCodebookDirection(degrees: number): Float32Array {
  const radians = (degrees * Math.PI) / 180;
  const direction = new Float32Array(FEATURE_COUNT);
  direction[0] = Math.cos(radians);
  direction[FEATURE_COUNT - 1] = Math.sin(radians);
  return direction;
}

export function createCodebookInputs({world}: {world: {width: number; height: number}}) {
  const columns = 17;
  const rows = 11;
  const rowCount = columns * rows;
  const positions = new Float32Array(rowCount * 2);
  const features = new Float32Array(rowCount * FEATURE_COUNT);
  const sourceIds = new Uint32Array(rowCount);
  const weightSum = new Float32Array(rowCount);
  for (let row = 0; row < rowCount; row++) {
    const column = row % columns;
    const line = Math.floor(row / columns);
    const x = (0.08 + (0.84 * column) / (columns - 1)) * world.width;
    const y = (0.12 + (0.76 * line) / (rows - 1)) * world.height;
    const angle = Math.atan2(y - world.height / 2, x - world.width / 2);
    positions.set([x, y], row * 2);
    features.set(createCodebookDirection((angle * 180) / Math.PI), row * FEATURE_COUNT);
    sourceIds[row] = 1000 + 3 * row;
    weightSum[row] = column >= 11 && column <= 13 && line >= 6 && line <= 8 ? 0 : 1;
  }
  return {rowCount, positions, features, sourceIds, weightSum};
}

function createCodebook(codebookCount: number, degrees: number): Float32Array {
  const codebook = new Float32Array(codebookCount * FEATURE_COUNT);
  for (let index = 0; index < codebookCount; index++) {
    codebook.set(
      createCodebookDirection(degrees + (360 * index) / codebookCount),
      index * FEATURE_COUNT
    );
  }
  return codebook;
}

export function addCodebookEncoder(
  builder: RunBuilder,
  inputs: ReturnType<typeof createCodebookInputs>,
  codebookCount: number,
  rotation: number
) {
  const {rowCount} = inputs;
  const positions = builder.upload('positions', 'float32x2', inputs.positions);
  const features = builder.upload('features', 'float32', inputs.features);
  const weightSum = builder.upload('weight-sum', 'float32', inputs.weightSum);
  const codebook = builder.upload('codebook', 'float32', createCodebook(codebookCount, rotation));
  const shape = {rowCount, featureCount: FEATURE_COUNT, codebookCount, codebook: codebook.view};
  const codes = builder.allocate('codes', 'uint32', Math.ceil(rowCount / 2));
  const status = allocateSplatStatus(builder, 'encode', CODEBOOK_STATUS_FIELDS).views;
  builder.graph.add(
    new GPUSplatCodebookEncode({
      ...shape,
      features: features.view,
      weightSum: weightSum.view,
      output: {codes: codes.view, status}
    })
  );
  return {positions, codebook, shape, codes, status};
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['codebookCount'],
  createInputs: createCodebookInputs,
  build(builder, inputs, {codebookCount, codebook: rotation}) {
    const {positions, codebook, codes} = addCodebookEncoder(
      builder,
      inputs,
      codebookCount,
      rotation
    );
    return {
      outputs: {positions, codes},
      update: values => codebook.write(createCodebook(codebookCount, values.codebook))
    };
  },
  // Unpack the GPU's indices only for display. Missing rows retain the muted context dot.
  async afterRun({inputs, outputs, upload}) {
    const bytes = await outputs.codes.buffer.readAsync();
    const words = new Uint32Array(bytes.buffer, bytes.byteOffset, outputs.codes.length);
    const labels = Uint32Array.from({length: inputs.rowCount}, (_, row) => {
      const code = (words[row >>> 1] >>> ((row & 1) * 16)) & 0xffff;
      return code === GPU_SPLAT_CODEBOOK_MISSING_INDEX ? 0xffffffff : code;
    });
    return upload('code-labels', 'uint32', labels);
  },
  interaction: aimAround(parameters, {
    hint: 'rotate the codebook',
    angle: 'codebook',
    convention: 'math'
  }),
  draw: ({outputs, extra}) => {
    const context = {
      layer: 'dots' as const,
      context: true,
      positions: outputs.positions,
      radius: 2
    };
    return extra
      ? [
          context,
          {
            layer: 'dots',
            positions: outputs.positions,
            values: extra,
            radius: 4,
            ramp: 'categorical'
          }
        ]
      : [context];
  }
});
