// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import type {AnalysisValidationIdentity} from '../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_COMPOSITION_ROWS,
  PARTICLE_FOOTPRINT_COMPOSITION_ROWS_PER_PARTICLE
} from './particle-footprint-parameters';

/** Caller-owned diagnostics in release order, including cyclic releases from a mask. */
export type GPUParticleFootprintCompositionOutput = {
  /** Terminal column and row in pixels, rounded within the endpoint cell and error budget.
   * Both are NaN for an unaccepted query. */
  positions: GraphDataView<'float32x2'>;
  /** Pixel-to-pixel derivative in column-major order: [dColumn/dSeedColumn, dRow/dSeedColumn,
   * dColumn/dSeedRow, dRow/dSeedRow]. All components are NaN for an unaccepted query. */
  jacobian: GraphDataView<'float32x4'>;
  /** Largest estimated max-component position discrepancy from direct RK2 over the tested prefix,
   * in pixels. Includes the over-budget comparison on fallback and any terminal float32
   * encoding error checked. NaN before any comparison. */
  errorEstimate: GraphDataView<'float32'>;
  /** One for a full, in-budget composed path. Zero if unavailable or routed to direct RK2. */
  validity: GraphDataView<'uint32'>;
  status: {
    /** Queries resolved by direct fallback, either at the horizon or at a resolved exit. */
    uncertainCount: GPUStatusScalar;
  };
};

/** @internal Computes the number of float32x2 rows in the shared diagnostic and map storage. */
export function getParticleFootprintCompositionRowCount(
  particleCount: number,
  mapRowCount: number
): number {
  return PARTICLE_FOOTPRINT_COMPOSITION_ROWS_PER_PARTICLE * particleCount + mapRowCount;
}

/** @internal */
export function captureParticleFootprintComposition(
  label: Exclude<AnalysisValidationIdentity, string>,
  source: GPUParticleFootprintCompositionOutput,
  parameters: GraphDataView<'float32'>,
  particleCount: number,
  mapRowCount: number
): {output: GPUParticleFootprintCompositionOutput; views: Record<string, GraphDataView>} {
  validateRequirement(
    label,
    source && typeof source === 'object',
    'output.composition must contain caller-owned per-release destinations'
  );
  const captured = captureConstructionFields(source, [
    'positions',
    'jacobian',
    'errorEstimate',
    'validity',
    'status'
  ]);
  validateRequirement(
    label,
    parameters.length >= GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH,
    `parameters must hold at least ${GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH} float32 rows with output.composition`
  );
  validateMaximumCount(
    label,
    'grid cell count * maximumSteps + 4 * release particle count with output.composition',
    getParticleFootprintCompositionRowCount(particleCount, mapRowCount),
    GPU_PARTICLE_FOOTPRINT_MAXIMUM_COMPOSITION_ROWS
  );
  const views: Record<string, GraphDataView> = {};
  for (const [field, format] of [
    ['positions', 'float32x2'],
    ['jacobian', 'float32x4'],
    ['errorEstimate', 'float32'],
    ['validity', 'uint32']
  ] as const) {
    const name = `output.composition.${field}`;
    const view = captured[field];
    validateSinglePackedView(view, [format], label, name);
    validateViewLength(label, name, view, particleCount);
    views[name] = view;
  }
  validateRequirement(
    label,
    captured.status && typeof captured.status === 'object',
    'output.composition.status must contain the one-row uint32 uncertainCount destination'
  );
  const status = captureWritableStatusFields(
    label,
    captured.status,
    ['uncertainCount'],
    'output.composition.status'
  );
  const countName = 'output.composition.status.uncertainCount';
  validateSinglePackedView(status.uncertainCount, ['uint32'], label, countName);
  validateViewLength(label, countName, status.uncertainCount, 1);
  views[countName] = status.uncertainCount;
  return {output: Object.freeze({...captured, status}), views};
}
