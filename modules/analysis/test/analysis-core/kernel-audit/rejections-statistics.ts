// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Core WebGPU permits at most 128 MiB in each storage-buffer binding. */
const CORE_STORAGE_BINDING_BYTE_LIMIT = 134217728;

/** Expected declaration refusals of the statistics cases. */
export const STATISTICS_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUFacilityScenarioEvaluation',
    name: 'demand terms above the maximum',
    kind: 'dispatch',
    limit: 1048576,
    rejects:
      /^Error: facility-scenario-evaluation decisionCount \* scenarioCount \* scenario\.demandCount must be at most 1048576$/
  },
  {
    exportName: 'GPUFacilityScenarioEvaluation',
    name: 'input completeness status above one row',
    kind: 'binding',
    limit: 1,
    rejects:
      /^Error: facility-scenario-evaluation output\.status\.inputIncomplete must have 1 rows$/
  },
  {
    exportName: 'GPUKrigingVarianceReduction',
    name: 'observation count above the maximum',
    kind: 'dispatch',
    limit: 32,
    rejects:
      /^Error: kriging-variance-reduction observationPositions\.length must be an integer in \[0, 32\]$/
  },
  {
    exportName: 'GPUKrigingVarianceReduction',
    name: 'candidate count above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects:
      /^Error: kriging-variance-reduction candidatePositions\.length must be an integer in \[1, 128\]$/
  },
  {
    exportName: 'GPUKrigingVarianceReduction',
    name: 'target count above the maximum',
    kind: 'dispatch',
    limit: 256,
    rejects:
      /^Error: kriging-variance-reduction targetPositions\.length must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUKrigingVarianceReduction',
    name: 'pick budget above the maximum',
    kind: 'dispatch',
    limit: 32,
    rejects: /^Error: kriging-variance-reduction maximumIterations must be an integer in \[0, 32\]$/
  },
  {
    exportName: 'GPUSpatialInterferenceSensitivity',
    name: 'configuration count above the maximum',
    kind: 'dispatch',
    limit: 16,
    rejects:
      /^Error: spatial-interference-sensitivity configurations length must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPUKrigingMutualInformation',
    name: 'observation count above the maximum',
    kind: 'dispatch',
    limit: 32,
    rejects:
      /^Error: kriging-mutual-information observationPositions\.length must be an integer in \[0, 32\]$/
  },
  {
    exportName: 'GPUKrigingMutualInformation',
    name: 'candidate count above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects:
      /^Error: kriging-mutual-information candidatePositions\.length must be an integer in \[1, 128\]$/
  },
  {
    exportName: 'GPUKrigingMutualInformation',
    name: 'target count above the maximum',
    kind: 'dispatch',
    limit: 256,
    rejects:
      /^Error: kriging-mutual-information targetPositions\.length must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUKrigingMutualInformation',
    name: 'pick budget above the maximum',
    kind: 'dispatch',
    limit: 32,
    rejects: /^Error: kriging-mutual-information maximumIterations must be an integer in \[0, 32\]$/
  },
  {
    exportName: 'GPUIndicatorKriging',
    name: 'threshold count above the maximum',
    kind: 'dispatch',
    limit: 15,
    rejects: /^Error: indicator-kriging thresholds\.length must be an integer in \[1, 15\]$/
  },
  {
    exportName: 'GPUIndicatorKriging',
    name: 'neighbor count above the maximum',
    kind: 'dispatch',
    limit: 32,
    rejects: /^Error: indicator-kriging neighborCount must be an integer in \[1, 32\]$/
  },
  ...[false, true].flatMap(includeGramTraces => [
    {
      exportName: 'GPUSpatialWeightsTraces',
      name: `exact gram ${includeGramTraces} next batch above the command limit`,
      kind: 'dispatch' as const,
      limit: 32768,
      rejects: /^Error: spatial-weights-traces estimated command node count must be at most 32768$/
    },
    {
      exportName: 'GPUSpatialWeightsTraces',
      name: `exact gram ${includeGramTraces} binding-limited rows exceed the command limit`,
      kind: 'dispatch' as const,
      limit: 32768,
      rejects: /^Error: spatial-weights-traces estimated command node count must be at most 32768$/
    }
  ]),
  ...['none', 'bonferroni', 'holm', 'benjamini-hochberg', 'benjamini-yekutieli'].map(method => ({
    exportName: 'GPUMultipleTestingAdjustment',
    name: `${method} one row above the binding limit`,
    kind: 'binding' as const,
    limit: CORE_STORAGE_BINDING_BYTE_LIMIT,
    rejects:
      /^Error: multiple-testing-adjustment binding 0 chunk 0 needs 134217732 bytes in one binding \(limit 134217728\); reduce the chunk row count or output capacity$/
  })),
  {
    exportName: 'GPUGlobalPermutationTest',
    name: 'moran permutations x row blocks above the maximum',
    kind: 'dispatch',
    limit: 16777215,
    rejects: /^Error: global-moran permutations x row blocks must be at most 16777215$/
  },
  {
    exportName: 'GPUGlobalPermutationTest',
    name: 'geary permutations x row blocks above the maximum',
    kind: 'dispatch',
    limit: 16777215,
    rejects: /^Error: global-geary permutations x row blocks must be at most 16777215$/
  },
  {
    exportName: 'GPUGlobalPermutationTest',
    name: 'getisOrdG permutations x row blocks above the maximum',
    kind: 'dispatch',
    limit: 16777215,
    rejects: /^Error: global-getisOrdG permutations x row blocks must be at most 16777215$/
  },
  {
    exportName: 'GPUGlobalPermutationTest',
    name: 'bivariateMoran permutations x row blocks above the maximum',
    kind: 'dispatch',
    limit: 16777215,
    rejects: /^Error: global-bivariateMoran permutations x row blocks must be at most 16777215$/
  },
  {
    exportName: 'GPUGlobalPermutationTest',
    name: 'leesL permutations x row blocks above the maximum',
    kind: 'dispatch',
    limit: 16777215,
    rejects: /^Error: global-leesL permutations x row blocks must be at most 16777215$/
  },
  {
    exportName: 'GPUSpatialRegressionDiagnostics',
    name: 'restandardize false rows above the maximum',
    kind: 'binding',
    limit: 33554432,
    rejects:
      /^Error: spatial-regression-diagnostics rows x \(predictorCount \+ 3\) must be at most 33554432$/
  },
  {
    exportName: 'GPUSpatialRegressionDiagnostics',
    name: 'restandardize true rows above the maximum',
    kind: 'binding',
    limit: 33554432,
    rejects:
      /^Error: spatial-regression-diagnostics rows x \(predictorCount \+ 3\) must be at most 33554432$/
  }
];
