// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {captureConstructionFieldSubset} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

export function validateRadiosityView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length?: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: id}, name);
  if (length !== undefined) validateViewLength(id, name, view, length);
}

/** Snapshots named status views after rejecting unsupported or missing destinations. */
export function captureRadiosityStatus<Field extends string>(
  id: string,
  status: Record<Field, GraphDataView<'uint32'>>,
  fields: readonly Field[]
): Record<Field, GraphDataView<'uint32'>> {
  validateRequirement(id, status != null, 'output.status must be supplied');
  validateStatusFields(
    id,
    status,
    fields,
    field => `output.status.${String(field)} is unsupported`
  );
  const captured = captureConstructionFieldSubset(status, fields);
  for (const name of fields) {
    const view = captured[name];
    validateRequirement(id, view != null, `output.status.${name} must be one packed uint32 row`);
    validateRadiosityView(id, `output.status.${name}`, view, 'uint32', 1);
  }
  return captured as Record<Field, GraphDataView<'uint32'>>;
}
