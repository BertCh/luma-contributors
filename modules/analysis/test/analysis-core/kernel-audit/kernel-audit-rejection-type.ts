// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RejectionPhase} from './kernel-audit-context';
import type {AnalysisValidationCode} from '../../../src/analysis-core/kernels/analysis-validation-error';

/** A case outside a contributor's documented bounds that must be refused while it is declared. */
export type KernelAuditRejection = {
  /** Required operation boundary; fixture allocations are excluded. */
  phase?: RejectionPhase;
  /** Stable fields for refusals migrated to AnalysisValidationError. */
  validation?: {
    code: AnalysisValidationCode;
    path: string;
    received: unknown;
    expected: unknown;
    id: string;
    contributor: string;
  };
  /** Barrel export of the case. */
  exportName: string;
  /** Case name. */
  name: string;
  /**
   * `'binding'`: an invalid binding size or range. `'dispatch'`: `capacity x lanes` or a 1-D
   * dispatch above its limit.
   */
  kind: 'binding' | 'dispatch';
  /**
   * The documented maximum or binding constraint named by the refusal. For a numeric maximum,
   * the contributor's companion case at exactly this value must pass.
   */
  limit?: number | string;
  /**
   * Error the declaration must throw: the contributor's own `${id}`-prefixed prop check, never a
   * generic graph or kernel guard (see `GENERIC_REFUSAL_PATTERNS`).
   */
  rejects: RegExp;
};
