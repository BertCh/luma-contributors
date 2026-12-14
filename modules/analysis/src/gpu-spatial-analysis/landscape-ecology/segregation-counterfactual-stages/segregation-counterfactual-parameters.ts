// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateLandscapeStorage} from '../landscape-validation';

/** The reference GPU kernels insertion-sort and rank at most this many rows per direction. */
export const SEGREGATION_COUNTERFACTUAL_MAXIMUM_UNIT_COUNT = 2048;

/** Two group columns each for own shares, sorted comparison shares and mapped shares. @internal */
export const SEGREGATION_COUNTERFACTUAL_SCRATCH_COMPONENTS = 6;

export type SegregationCounterfactualMethod = 'composition' | 'dual-composition' | 'share';

/** Shared by the direct recipe, contributor and operation constructors. @internal */
export function validateSegregationCounterfactualMethod(
  id: string,
  method: SegregationCounterfactualMethod
): void {
  validateRequirement(
    id,
    method === 'composition' || method === 'dual-composition' || method === 'share',
    "method must be 'composition', 'dual-composition' or 'share'"
  );
}

/** Each direction uses its own packed scratch binding. @internal */
export function validateSegregationCounterfactualScratch(
  device: Device,
  id: string,
  unitCount: number
): void {
  validateLandscapeStorage(
    device,
    id,
    'counterfactual scratch',
    unitCount * SEGREGATION_COUNTERFACTUAL_SCRATCH_COMPONENTS * Float32Array.BYTES_PER_ELEMENT
  );
}
