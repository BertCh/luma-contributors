// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSplatToPointCloudStatus} from '../../src/splat-analysis/operations/gpu-splat-to-point-cloud';

/** Stable order for status views and their readbacks. */
export const SAMPLE_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'approximation',
  'complete'
] as const;

/** Creates the contributor's six scalar destinations with one view per word. */
export function makeSampleStatus(
  makeScalar: () => GraphDataView<'uint32'>
): Required<GPUSplatToPointCloudStatus> {
  return {
    count: makeScalar(),
    requiredCount: makeScalar(),
    overflow: makeScalar(),
    invalidCount: makeScalar(),
    approximation: makeScalar(),
    complete: makeScalar()
  };
}
