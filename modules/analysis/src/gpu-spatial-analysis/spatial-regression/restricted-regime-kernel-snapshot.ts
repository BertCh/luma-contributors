// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';

/** @internal Capture declared status properties, including class/proxy getters, exactly once. */
export function snapshotRestrictedRegimeKernelStatus<Status extends object>(
  status: Status
): Readonly<Partial<Status>> {
  const fields = new Set([
    ...Object.keys(status),
    'count',
    'requiredCount',
    'overflow',
    'candidateOverflow',
    'complete',
    'converged',
    'iterationCount',
    'iterationLimitReached',
    'iterationLimit',
    'invalidInput',
    'invalidCount',
    'uncertainCount',
    'unresolvedCount',
    'approximation'
  ]);
  const statusFields: Readonly<Record<string, unknown>> = status as Readonly<
    Record<string, unknown>
  >;
  const captured = captureConstructionFieldSubset(statusFields, [...fields]);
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
