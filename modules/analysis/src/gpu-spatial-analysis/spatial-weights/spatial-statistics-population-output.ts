// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GraphDataView} from '@luma.gl/graph/gpu-core';

/**
 * Exact cardinality of the input population used by a statistic, distinct from output status.
 * @internal
 */
export type SpatialStatisticsPopulationOutput = {
  /** Exact number of included rows or bins. */
  includedCount?: GraphDataView<'uint32'>;
};
