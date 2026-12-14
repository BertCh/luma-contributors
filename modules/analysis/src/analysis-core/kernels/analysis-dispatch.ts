// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from './analysis-validation-error';

export type AnalysisDispatch = {x: number; y: number; z: number};
export type AnalysisWorkgroups = readonly [number, number, number];

/** Tile the analysis row domain across a device's dispatch dimensions. */
export function planAnalysisDispatch(
  id: string,
  rows: number,
  width: number,
  limit: number
): AnalysisDispatch {
  validateRequirement(
    id,
    Number.isInteger(width) && width > 1 && (width & (width - 1)) === 0,
    'workgroupSize must be a power of two greater than one'
  );
  validateRequirement(
    id,
    Number.isInteger(limit) && limit > 0,
    'maxComputeWorkgroupsPerDimension must be a positive integer'
  );
  validateRequirement(
    id,
    Number.isSafeInteger(rows) && rows >= 0 && rows <= 0xffffffff,
    'invocationCount must fit uint32'
  );
  const groups = Math.max(1, Math.ceil(rows / width));
  const x = Math.min(limit, groups);
  const planes = Math.ceil(groups / x);
  const y = Math.min(limit, planes);
  const z = Math.ceil(planes / y);
  validateRequirement(
    id,
    z <= limit,
    `requires ${groups} workgroups, exceeding the 3D dispatch limit (maxComputeWorkgroupsPerDimension ${limit})`
  );
  return {x, y, z};
}

/** Index source for analysis kernels using workgroupId and localInvocationIndex. */
export function getAnalysisIndexWGSL({x, y}: AnalysisDispatch, width: number): string {
  return `let analysisGroup = workgroupId.x + ${x}u * (workgroupId.y + ${y}u * workgroupId.z);
  if (analysisGroup > ${Math.floor(0xffffffff / width)}u) { return; }
  let index = analysisGroup * ${width}u + localInvocationIndex;`;
}
