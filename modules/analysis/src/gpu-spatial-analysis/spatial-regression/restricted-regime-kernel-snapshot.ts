// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';
import {
  RESTRICTED_REGIME_KERNEL_STATUS_KEYS,
  validateRestrictedRegimeKernelStatusKeys
} from './restricted-regime-robust';

/** @internal Capture declared status properties, including class/proxy getters, exactly once. */
export function snapshotRestrictedRegimeKernelStatus<Status extends object>(
  id: string,
  status: Status
): Readonly<Partial<Status>> {
  validateRestrictedRegimeKernelStatusKeys(id, status);
  const statusFields: Readonly<Record<string, unknown>> = status as Readonly<
    Record<string, unknown>
  >;
  const captured = captureConstructionFieldSubset(
    statusFields,
    RESTRICTED_REGIME_KERNEL_STATUS_KEYS
  );
  return Object.fromEntries(
    Object.entries(captured).filter(([, value]) => value !== undefined)
  ) as Readonly<Partial<Status>>;
}

/** @internal Snapshot metadata without spreading a caller's prototype getters away. */
export function snapshotRestrictedRegimeKernelInformation(
  information: GPUSpatialWeights['information']
) {
  if (!information) return undefined;
  const captured = captureConstructionFields(information, [
    'rowCount',
    'transform',
    'symmetric',
    'hasSelfWeights',
    'provenance'
  ]);
  return {
    ...captured,
    provenance:
      captured.provenance &&
      captureConstructionFields(captured.provenance, [
        'source',
        'criterion',
        'neighborCount',
        'radius',
        'order'
      ])
  };
}
