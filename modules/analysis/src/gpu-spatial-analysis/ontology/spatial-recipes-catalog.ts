// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  LOCAL_PERMUTATION_STATUS,
  type GPUSpatialAnalysisCapability,
  type GPUSpatialAnalysisOperator
} from './spatial-analysis-ontology';
import {
  freezeCatalog,
  withCatalogStability,
  type CatalogCapabilityDefinition
} from './freeze-catalog';

const TEST_ROOT = 'modules/analysis/test/gpu-spatial-analysis';
const DOCUMENTATION_ROOT = 'docs/api/gpu-spatial-analysis';

/** Discovery keeps bounded numerical contracts separate from upstream API parity. */
const SPATIAL_RECIPE_CAPABILITY_DEFINITIONS: readonly CatalogCapabilityDefinition[] = [
  {
    id: 'quantile-local-association',
    title: 'Quantile local association',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'infer',
    summary:
      'Univariate or multivariate type-5 quantile intersection and conditional local join-count permutations.',
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'source-sized',
    operators: ['GPUQuantileLISA'],
    limitation:
      'Up to 64 variables with one selected class each. Empty intersections stay empty, and islands and missing observations retain explicit labels. The complete word certifies every eligible row in a nonempty analysis. The ineligibleCount word counts design exclusions such as nonmembers and zero observed joins. Requires an explicit greater, two-sided or geoda-legacy alternative. Inclusive tails return 1 on all ties. The geoda-legacy tail uses the anti-conservative strict-complement pseudo p-value. No implicit multiple-testing correction.',
    evidence: {
      representativeSourceRows: 8,
      transientMemory: 'linear-source',
      dispatch: 'multi-pass',
      correctnessOracle: `${TEST_ROOT}/recipes/quantile-lisa.spec.ts`
    }
  },
  {
    id: 'dorling-cartogram',
    title: 'Dorling circle cartogram',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary:
      'Bounded planar circle relaxation with stable source identities and convergence diagnostics.',
    inputs: ['points', 'attributes'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUDorlingCartogram'],
    limitation:
      'Heuristic layout, indexed rows device-binding bound up to 1,073,741,822 (neighborGrid auto from 32,768); all-pairs retains 65,536 rows. At most 256 iterations; neither route guarantees overlap removal or GeoDa coordinate parity.',
    evidence: {
      representativeSourceRows: 4,
      transientMemory: 'linear-source',
      dispatch: 'bounded-iterative',
      correctnessOracle: `${TEST_ROOT}/dorling-cartogram/gpu-dorling-cartogram.spec.ts`
    }
  },
  {
    id: 'rate-mapping',
    title: 'Excess risk and spatial rates',
    status: 'available',
    domain: 'workflow',
    stage: 'orchestrate',
    summary: 'Pooled expected-event excess risk and binary-neighborhood event/population rates.',
    inputs: ['attributes', 'spatial-weights'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'source-sized',
    operators: ['addExcessRiskRecipe', 'addSpatialRateRecipe'],
    limitation:
      'Binary CSR adjacency ignores numeric edge weights; islands are undefined by default with an explicit own-rate opt-in. These descriptive rates do not establish significance.',
    evidence: {
      representativeSourceRows: 4,
      transientMemory: 'linear-source',
      dispatch: 'multi-pass',
      correctnessOracle: `${TEST_ROOT}/rate-smoothing/rate-mapping-recipes.spec.ts`
    }
  }
];

export const SPATIAL_RECIPE_CAPABILITIES: readonly GPUSpatialAnalysisCapability[] = freezeCatalog(
  SPATIAL_RECIPE_CAPABILITY_DEFINITIONS.map(withCatalogStability)
);

type OperatorOverride = Partial<
  Pick<
    GPUSpatialAnalysisOperator,
    | 'semantics'
    | 'status'
    | 'deterministic'
    | 'topology'
    | 'cardinality'
    | 'dimensionality'
    | 'coordinateModels'
  >
> & {tests: string; documentation: string; contract: string; evidence: 'partial'};

export const SPATIAL_RECIPE_OPERATOR_OVERRIDES: Readonly<Record<string, OperatorOverride>> = {
  GPUQuantileLISA: {
    semantics: 'stochastic',
    deterministic: true,
    topology: 'fixed',
    cardinality: 'source-sized',
    dimensionality: 'topology',
    coordinateModels: ['topological'],
    status: LOCAL_PERMUTATION_STATUS,
    evidence: 'partial',
    tests: `${TEST_ROOT}/recipes/quantile-lisa.spec.ts`,
    documentation: 'docs/api/gpu-spatial-analysis/quantile-lisa.md',
    contract: 'GPUQuantileLISAProps'
  },
  GPUDorlingCartogram: {
    semantics: 'approximate',
    deterministic: true,
    topology: 'fixed',
    cardinality: 'source-sized',
    dimensionality: '2d',
    status: ['converged', 'iterationLimitReached', 'invalidCount'],
    evidence: 'partial',
    tests: `${TEST_ROOT}/dorling-cartogram/gpu-dorling-cartogram.spec.ts`,
    documentation: `${DOCUMENTATION_ROOT}/gpu-dorling-cartogram.md`,
    contract: 'GPUDorlingCartogramProps'
  },
  addExcessRiskRecipe: {
    semantics: 'model-based',
    deterministic: true,
    topology: 'fixed',
    cardinality: 'source-sized',
    dimensionality: '2d',
    // Stage `excess-risk` of `result.status.stages` (rate-mapping-recipes.ts).
    status: ['invalidCount'],
    evidence: 'partial',
    tests: `${TEST_ROOT}/rate-smoothing/rate-mapping-recipes.spec.ts`,
    documentation: `${DOCUMENTATION_ROOT}/rate-mapping.md`,
    contract: 'GPUExcessRiskRecipeProps'
  },
  addSpatialRateRecipe: {
    semantics: 'model-based',
    deterministic: true,
    topology: 'fixed',
    cardinality: 'source-sized',
    dimensionality: '2d',
    status: ['overflow', 'requiredCount', 'candidateOverflow'],
    evidence: 'partial',
    tests: `${TEST_ROOT}/rate-smoothing/rate-mapping-recipes.spec.ts`,
    documentation: `${DOCUMENTATION_ROOT}/rate-mapping.md`,
    contract: 'GPUSpatialRateRecipeProps'
  }
};
