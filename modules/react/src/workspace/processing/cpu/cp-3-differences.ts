// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const LOCAL_SPATIAL_DIFFERENCE =
  'CPU scores and analytic tails use float64 arithmetic. CPU scoring preserves exact zeros and returns p = 1 when every draw uses all equally weighted donors. WebGPU rounding can break these ties. Both engines use the same seeded draws and float32 cutoffs.';
