// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPURasterBlockCodecLayout} from '../block-codec/index';
import type {GPUAnalysisAwareCodecCandidate} from './gpu-analysis-aware-codec-selection';

type Complete = GraphDataView<'uint32'>;

export type AnalysisAwareCodecCandidatePlan = {id: string; encodedByteLength: number} & (
  | {kind: 'bc4'; layout: GPURasterBlockCodecLayout; complete?: Complete}
  | {kind: 'decoded'; band: GPURasterBufferBand<'float32'>; complete: Complete}
  | {kind: 'uncompressed'}
);

export function planAnalysisAwareCodecCandidate({
  id,
  index,
  candidate,
  hasSourceValidity,
  layout,
  copyRaster,
  requiresBlockComplete,
  inputs
}: {
  id: string;
  index: number;
  candidate: GPUAnalysisAwareCodecCandidate;
  hasSourceValidity: boolean;
  layout: GPURasterBlockCodecLayout;
  copyRaster: boolean;
  requiresBlockComplete: boolean;
  inputs: Record<string, GraphDataView | undefined>;
}): AnalysisAwareCodecCandidatePlan {
  const path = `candidates[${index}]`;
  const candidateId = `${id}-candidate-${index}`;
  validateRequirement(id, Boolean(candidate), `${path}.kind must be bc4, decoded or uncompressed`);
  const kind = candidate.kind;
  validateRequirement(
    id,
    kind === 'bc4' || kind === 'decoded' || kind === 'uncompressed',
    `${path}.kind must be bc4, decoded or uncompressed`
  );
  if (kind === 'bc4') {
    const {status} = captureConstructionFields(candidate, ['status']);
    validateRequirement(
      id,
      !requiresBlockComplete || status !== undefined,
      `${path}.status.complete is required when task.compressedFocal is supplied`
    );
    const complete =
      status === undefined ? undefined : snapshotCandidateComplete(id, path, status, inputs);
    return {
      kind,
      id: candidateId,
      layout,
      encodedByteLength: 4 * layout.compressedWordCount,
      complete
    };
  }
  if (kind === 'uncompressed') {
    return {
      kind,
      id: candidateId,
      encodedByteLength: 4 * layout.cellCount * (hasSourceValidity ? 2 : 1)
    };
  }

  const captured = captureConstructionFields(candidate, ['band', 'encodedByteLength', 'status']);
  const {encodedByteLength} = captured;
  validateCapacity(id, `${path}.encodedByteLength`, encodedByteLength, 1);
  const complete = snapshotCandidateComplete(id, path, captured.status, inputs);
  const band = snapshotAnalysisAwareCodecBand(
    id,
    `${path}.band`,
    captured.band,
    layout.cellCount,
    copyRaster
  );
  inputs[`${path}.band.storage.values`] = band.storage.values;
  inputs[`${path}.band.validity`] = band.validity;
  return {kind, id: candidateId, encodedByteLength, band, complete};
}

function snapshotCandidateComplete(
  id: string,
  path: string,
  status: {complete: Complete},
  inputs: Record<string, GraphDataView | undefined>
): Complete {
  validateRequirement(
    id,
    status !== null && typeof status === 'object' && !Array.isArray(status),
    `${path}.status must supply complete`
  );
  const {complete} = captureConstructionFields(status, ['complete']);
  const completePath = `${path}.status.complete`;
  validateSinglePackedView(complete, ['uint32'], `${id} ${completePath}`, id);
  validateViewLength(id, completePath, complete, 1);
  inputs[completePath] = complete;
  return complete;
}

export function snapshotAnalysisAwareCodecBand(
  id: string,
  path: string,
  input: GPURasterBufferBand<'float32'>,
  cellCount: number,
  copyRaster: boolean
): GPURasterBufferBand<'float32'> {
  validateRequirement(id, Boolean(input), `${path} must be a float32 buffer band`);
  const band = captureConstructionFields(input, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    `${path}.id must be a nonempty string`
  );
  validateRequirement(id, band.format === 'float32', `${path}.format must be float32`);
  validateRequirement(id, band.storage?.kind === 'buffer', `${path}.storage.kind must be buffer`);
  const storage = captureConstructionFields(band.storage, ['kind', 'values']);
  validateRequirement(
    id,
    band.scale === undefined || band.scale === 1,
    `${path}.scale must be 1 when supplied`
  );
  validateRequirement(
    id,
    band.offset === undefined || band.offset === 0,
    `${path}.offset must be 0 when supplied`
  );
  validateRequirement(
    id,
    band.noDataValue === undefined || Number.isNaN(band.noDataValue),
    `${path}.noDataValue must be omitted or NaN; use ${path}.validity for finite sentinels`
  );
  const valuesPath = `${path}.storage.values`;
  const validityPath = `${path}.validity`;
  validateSinglePackedView(storage.values, ['float32'], `${id} ${valuesPath}`, id);
  validateViewLength(id, valuesPath, storage.values, cellCount);
  if (band.validity !== undefined) {
    validateSinglePackedView(band.validity, ['uint32'], `${id} ${validityPath}`, id);
    validateViewLength(id, validityPath, band.validity, cellCount);
  }
  if (copyRaster) {
    validateRequirement(
      id,
      (storage.values.buffer.usage & Buffer.COPY_SRC) !== 0,
      `${valuesPath} buffer usage must include Buffer.COPY_SRC when task.copyRaster is true`
    );
    if (band.validity !== undefined) {
      validateRequirement(
        id,
        (band.validity.buffer.usage & Buffer.COPY_SRC) !== 0,
        `${validityPath} buffer usage must include Buffer.COPY_SRC when task.copyRaster is true`
      );
    }
  }
  return Object.freeze({id: band.id, format: band.format, storage, validity: band.validity});
}
