// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** One invocation scans a bounded training neighborhood per query. */
export const GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_TRAINING_ROW_COUNT = 4096;
/** Caps the number of independent prediction invocations per submission. */
export const GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_QUERY_ROW_COUNT = 65536;
/** Caps the aggregate dense search independently of the separate row limits. */
export const GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_PAIR_COUNT = 8388608;
