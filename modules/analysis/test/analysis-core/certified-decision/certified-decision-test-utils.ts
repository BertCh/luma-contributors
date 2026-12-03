// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  CertifiedDecision,
  GPUCertifiedDecisionKind
} from '../../../src/analysis-core/certified-decision/certified-decision-parameters';
import {
  getCertifiedIncircleDecisionOnCPU,
  getCertifiedOrientationDecisionOnCPU,
  getCertifiedThresholdDecisionOnCPU
} from '../../../src/analysis-core/certified-decision/cpu-certified-decision';
import type {DecisionInput} from './certified-decision-oracle';

/** Calls the production CPU fallback on the fixture's original operands. */
export function recheckFixtureOnCPU(
  kind: GPUCertifiedDecisionKind,
  fixture: DecisionInput
): CertifiedDecision {
  if (kind === 'threshold') {
    const [estimate, threshold] = fixture.operands ?? fixture.words;
    return getCertifiedThresholdDecisionOnCPU(estimate, threshold);
  }
  const [firstX, firstY, secondX, secondY, thirdX, thirdY, queryX, queryY] = fixture.words;
  const first = [firstX, firstY] as const;
  const second = [secondX, secondY] as const;
  const third = [thirdX, thirdY] as const;
  return kind === 'orientation'
    ? getCertifiedOrientationDecisionOnCPU(first, second, third)
    : getCertifiedIncircleDecisionOnCPU(first, second, third, [queryX, queryY]);
}
