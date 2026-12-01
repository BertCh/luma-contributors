// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const POINT_CLOUD_ICP_MAXIMUM_ITERATIONS_PARAMETER = Object.freeze({
  name: 'maximumIterations',
  label: 'Maximum registration iterations',
  kind: 'integer',
  defaultValue: 10,
  minimum: 1,
  maximum: 30
} as const);
