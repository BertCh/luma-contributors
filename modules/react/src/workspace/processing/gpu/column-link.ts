// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Transient binding, never carried into a saved recipe or a worker message. */
export const columnLink = Symbol('rank to standardization');
export type ColumnLink = {field: string; standardized?: Float32Array};
