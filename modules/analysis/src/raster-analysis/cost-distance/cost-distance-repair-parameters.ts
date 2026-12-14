// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Four packed uint32 rows encode the origin and size of a half-open edit rectangle. */
const EDIT_BOUNDS_LENGTH = 4;

/** Inputs for repairing a converged `GPUCostDistance` field. */
export type GPUCostDistanceRepair = {
  /** One previously published cost per cell on the same grid and device. Import persistent storage across submissions. */
  previousCosts: GraphDataView<'float32'>;
  /** One uint32 row from the preceding run's `output.status.converged`. Import persistent storage across submissions. */
  previousConverged: GraphDataView<'uint32'>;
  /**
   * Four per-frame uint32 rows `[column, row, width, height]` in raster coordinates. The rectangle
   * must enclose every change to effective friction or its validity. Either zero extent makes it
   * empty. An out-of-grid rectangle or a previous convergence word other than 1 starts a full run.
   */
  editBounds: GraphDataView<'uint32'>;
};

/** Checks the compile-time shapes of the repair inputs. @internal */
export function validateCostDistanceRepair(
  id: string,
  repair: GPUCostDistanceRepair,
  cellCount: number
): void {
  const identity = {id, contributor: 'GPUCostDistance'};
  validateSinglePackedView(repair.previousCosts, ['float32'], identity, 'repair.previousCosts');
  validateViewLength(identity, 'repair.previousCosts', repair.previousCosts, cellCount, 'grid');
  validateSinglePackedView(
    repair.previousConverged,
    ['uint32'],
    identity,
    'repair.previousConverged'
  );
  validateViewLength(identity, 'repair.previousConverged', repair.previousConverged, 1);
  validateSinglePackedView(repair.editBounds, ['uint32'], identity, 'repair.editBounds');
  validateViewLength(identity, 'repair.editBounds', repair.editBounds, EDIT_BOUNDS_LENGTH);
}
