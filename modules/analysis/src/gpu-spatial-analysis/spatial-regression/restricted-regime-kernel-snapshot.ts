// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields,
  type WritableStatusDestinations
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';
import {
  RESTRICTED_REGIME_KERNEL_STATUS_KEYS,
  validateRestrictedRegimeKernelStatusKeys,
  type RestrictedRegimeKernelStatus
} from './restricted-regime-robust';

/** @internal Capture declared status properties, including class/proxy getters, exactly once. */
export function snapshotRestrictedRegimeKernelStatus<Value>(
  id: string,
  status: RestrictedRegimeKernelStatus<Value>,
  destinations: WritableStatusDestinations = 'views'
): Readonly<RestrictedRegimeKernelStatus<Value>> {
  const captured = captureWritableStatusFields(
    id,
    status,
    RESTRICTED_REGIME_KERNEL_STATUS_KEYS,
    'robust.kernelWeights.status',
    destinations,
    'supported-order',
    {
      beforeRead: () => validateRestrictedRegimeKernelStatusKeys(id, status, true),
      afterRead: () => validateRestrictedRegimeKernelStatusKeys(id, status)
    }
  );
  // Named operation ports must not include explicit undefined resource names.
  return Object.freeze(
    Object.fromEntries(Object.entries(captured).filter(([, value]) => value !== undefined))
  );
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
