// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext,
  type GPUTemporalContextSupport
} from '../../analysis-core/contracts/temporal-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {NEURAL_FIELD_MAXIMUM_OBSERVATION_COUNT} from './neural-field-parameters';

/** Aligned frames sharing the declared fit grid and the model's band order. */
export type GPURasterNeuralFieldFrames = Readonly<{
  layout: 'frame-major';
  /** Packed calibrated values at `(frame * cellCount + cell) * bandCount + band`. */
  values: GraphDataView<'float32'>;
  /** Optional packed observation mask at `frame * cellCount + cell`. Zero excludes all bands. */
  mask?: GraphDataView<'uint32'>;
  /** At least two strictly increasing Int64 (low, high) time rows, one per frame. */
  observationTimes: GraphDataView<'uint32x2'>;
  /** Int64 words on an irregular axis. Times are ticks in this context's unit and epoch. */
  temporalContext: GPUTemporalContext;
}>;

const TEMPORAL_CONTEXT_SUPPORT: GPUTemporalContextSupport = {
  encodings: ['int64-words'],
  axisKinds: ['irregular']
};

export function snapshotNeuralFieldTemporalContext(
  id: string,
  name: string,
  context: GPUTemporalContext | undefined
): GPUTemporalContext {
  validateRequirement(
    id,
    context !== null && typeof context === 'object',
    `${name} must describe an irregular int64-words time axis`
  );
  const fields = captureConstructionFields(context, [
    'encoding',
    'unit',
    'epoch',
    'timeZone',
    'axis'
  ]);
  const axisKind = fields.axis?.kind;
  validateRequirement(id, axisKind === 'irregular', `${name}.axis.kind must be irregular`);
  validateRequirement(
    id,
    fields.encoding === 'int64-words',
    `${name}.encoding must be int64-words`
  );
  return Object.freeze(
    resolveGPUTemporalContext(
      `${id} ${name}`,
      {...fields, axis: Object.freeze({kind: axisKind})},
      TEMPORAL_CONTEXT_SUPPORT
    )
  );
}

export function snapshotNeuralFieldFrames(
  id: string,
  frames: GPURasterNeuralFieldFrames | undefined,
  cellCount: number,
  bandCount: number
): GPURasterNeuralFieldFrames {
  validateRequirement(
    id,
    frames !== null && typeof frames === 'object',
    'frames must supply frame-major values and observationTimes for model.temporalLayout aligned-frames'
  );
  const fields = captureConstructionFields(frames, [
    'layout',
    'values',
    'mask',
    'observationTimes',
    'temporalContext'
  ]);
  validateRequirement(id, fields.layout === 'frame-major', 'frames.layout must be frame-major');
  validateSinglePackedView(
    fields.observationTimes,
    ['uint32x2'],
    `${id} frames.observationTimes`,
    id
  );
  const frameCount = fields.observationTimes.length;
  validateCapacity(
    id,
    'frames.observationTimes.length',
    frameCount,
    2,
    NEURAL_FIELD_MAXIMUM_OBSERVATION_COUNT
  );
  const observationCount = cellCount * frameCount;
  validateCapacity(
    id,
    'frames observation count (grid cell count times frames.observationTimes.length)',
    observationCount,
    2,
    NEURAL_FIELD_MAXIMUM_OBSERVATION_COUNT
  );
  validateSinglePackedView(fields.values, ['float32'], `${id} frames.values`, id);
  validateViewLength(id, 'frames.values', fields.values, observationCount * bandCount);
  if (fields.mask !== undefined) {
    validateSinglePackedView(fields.mask, ['uint32'], `${id} frames.mask`, id);
    validateViewLength(id, 'frames.mask', fields.mask, observationCount);
  }
  const temporalContext = snapshotNeuralFieldTemporalContext(
    id,
    'frames.temporalContext',
    fields.temporalContext
  );
  return Object.freeze({...fields, temporalContext});
}

export function validateNeuralFieldTimeView(
  id: string,
  name: string,
  view: GraphDataView<'uint32x2'> | undefined,
  length: number
): asserts view is GraphDataView<'uint32x2'> {
  validateRequirement(id, view !== undefined, `${name} must hold ${length} packed uint32x2 rows`);
  validateSinglePackedView(view, ['uint32x2'], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}
