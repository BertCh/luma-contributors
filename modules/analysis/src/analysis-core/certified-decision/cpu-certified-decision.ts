// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import {validateCapacity, validateRequirement} from '../kernels/gpu-contributor-utils';
import {
  computeTriangulationIncircle,
  computeTriangulationOrientation
} from '../polygon-triangulation/cpu-triangulation-predicates';
import {
  CERTIFIED_DECISION_ID,
  CERTIFIED_DECISION_UNCERTAIN,
  MAXIMUM_CERTIFIED_DECISION_ROW_COUNT,
  type CertifiedDecision
} from './certified-decision-parameters';

type DecisionPoint = readonly [horizontal: number, vertical: number];

function isFinitePoint(point: DecisionPoint): boolean {
  return Number.isFinite(point[0]) && Number.isFinite(point[1]);
}

/** Compare the original finite binary64 operands, including equality. */
export function getCertifiedThresholdDecisionOnCPU(
  estimate: number,
  threshold: number
): CertifiedDecision {
  if (!Number.isFinite(estimate) || !Number.isFinite(threshold)) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  return estimate < threshold ? -1 : estimate > threshold ? 1 : 0;
}

/**
 * Recheck a turn using the original source coordinates as binary64 numbers.
 * The shared triangulation predicate resolves remaining cancellation exactly.
 */
export function getCertifiedOrientationDecisionOnCPU(
  first: DecisionPoint,
  second: DecisionPoint,
  third: DecisionPoint
): CertifiedDecision {
  if (!(isFinitePoint(first) && isFinitePoint(second) && isFinitePoint(third))) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  return getCertifiedThresholdDecisionOnCPU(
    computeTriangulationOrientation(first, second, third),
    0
  );
}

/**
 * Recheck a circle test using the original source coordinates as binary64 numbers.
 * The sign is relative to vertex order. The shared predicate resolves remaining cancellation exactly.
 */
export function getCertifiedIncircleDecisionOnCPU(
  first: DecisionPoint,
  second: DecisionPoint,
  third: DecisionPoint,
  query: DecisionPoint
): CertifiedDecision {
  if (
    !(isFinitePoint(first) && isFinitePoint(second) && isFinitePoint(third) && isFinitePoint(query))
  ) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  return getCertifiedThresholdDecisionOnCPU(
    computeTriangulationIncircle(first, second, third, query),
    0
  );
}

export type CertifiedDecisionRecheckResult = {
  /** One patch value per retained ID, in the order of the supplied IDs. */
  decisions: Int32Array;
  status: {
    /** The number of retained rows the recheck resolved, including true ties. */
    uncertainCount: number;
    /** The number of skipped or still unresolved rows. */
    unresolvedCount: number;
    /** One when the GPU decisions and all patches together give a complete result. */
    complete: 0 | 1;
  };
};

/**
 * Recheck only the live prefix read back from `output.uncertain.ids`.
 * Pass the GPU's unclamped `requiredCount` so missing rows remain unresolved. The callback
 * receives source row indices. Apply patches by those same indices to the GPU decision column.
 */
export function recheckCertifiedDecisionsOnCPU(
  uncertainRows: Uint32Array,
  requiredCount: number,
  rowCount: number,
  recheck: (row: number) => CertifiedDecision
): CertifiedDecisionRecheckResult {
  validateCapacity(
    CERTIFIED_DECISION_ID,
    'rowCount',
    rowCount,
    0,
    MAXIMUM_CERTIFIED_DECISION_ROW_COUNT
  );
  validateCapacity(
    CERTIFIED_DECISION_ID,
    'requiredCount',
    requiredCount,
    uncertainRows.length,
    rowCount
  );
  let previousRow = -1;
  for (const row of uncertainRows) {
    validateRequirement(
      CERTIFIED_DECISION_ID,
      row > previousRow && row < rowCount,
      `uncertainRows must be strictly increasing indices in [0, ${rowCount})`
    );
    previousRow = row;
  }
  let uncertainCount = 0;
  const decisions = Int32Array.from(uncertainRows, row => {
    const decision = recheck(row);
    if (decision === -1 || decision === 0 || decision === 1) {
      uncertainCount++;
      return decision;
    }
    return CERTIFIED_DECISION_UNCERTAIN;
  });
  const unresolvedCount = requiredCount - uncertainCount;
  return {
    decisions,
    status: {uncertainCount, unresolvedCount, complete: unresolvedCount === 0 ? 1 : 0}
  };
}
