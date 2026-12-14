// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUGeneratedGeometryStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_VARIATIONAL_HYPERBOLIC_LCS_MAXIMUM_ITERATIONS,
  VARIATIONAL_LCS_ID
} from '../variational-lcs-parameters';

/** Bounds the exhaustive pair pass and the serial greedy walk over the pair table. */
export const GPU_VARIATIONAL_LCS_RANKING_MAXIMUM_SEED_COUNT = 128;
/** Two bounded RK2 branches and the seed per representative at maximum input size. */
const MAXIMUM_RANKED_VERTEX_CAPACITY =
  GPU_VARIATIONAL_LCS_RANKING_MAXIMUM_SEED_COUNT *
  (2 * GPU_VARIATIONAL_HYPERBOLIC_LCS_MAXIMUM_ITERATIONS + 1);
export const GPU_VARIATIONAL_LCS_RANKING_PARAMETER_LENGTH = 1;

export const RANKING_CARDINALITY_FIELDS = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete'
] as const;
export const RANKING_DIAGNOSTIC_FIELDS = [
  'validity',
  'approximation',
  'iterationLimitReached',
  'unresolvedCount'
] as const;
export const RANKING_STATUS_FIELDS = [
  ...RANKING_CARDINALITY_FIELDS,
  ...RANKING_DIAGNOSTIC_FIELDS
] as const;

/** Each field is a one-row uint32 view. */
export type GPUVariationalLCSRankingStatus = Required<
  Pick<GPUGeneratedGeometryStatusPort, Exclude<(typeof RANKING_STATUS_FIELDS)[number], 'validity'>>
> & {validity: GPUStatusScalar};

/** Caller-owned ranked prefix of whole, deduplicated trace records. */
export type GPUVariationalLCSRankingOutput = {
  /** Original traced coordinates through status.vertexCount, in their original orientation. */
  positions: GraphDataView<'float32x2'>;
  /** One more row than sourceFeatureRows. The live prefix ends at offsets[status.count]. */
  offsets: GraphDataView<'uint32'>;
  /** Seed row per ranked representative, through status.count. Its length sets line capacity. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /** Smallest sampled lambda2 per retained curve, through status.count. */
  scores: GraphDataView<'float32'>;
  /**
   * Required counts cover all representatives of completed, scoreable traces. overflow denotes
   * ranked output capacity loss. With valid settings, iterationLimitReached inherits any seed
   * branch budget stop.
   * unresolvedCount counts seeds with a numerical branch stop or an unscoreable completed line,
   * once per seed. validity covers both parameter views. approximation is one for valid settings.
   * complete certifies valid settings, no budget or numerical stops, and room for all representatives.
   * Invalid settings clear every status word. Rows beyond the live prefixes keep their prior bytes.
   */
  status: GPUVariationalLCSRankingStatus;
};

export type GPUVariationalLCSRanking = {
  /** Packed by getGPUVariationalLCSRankingParameterValues. Contents can change on replay. */
  parameters: GraphDataView<'float32'>;
  output: GPUVariationalLCSRankingOutput;
};

export type GPUVariationalLCSRankingSettings = {
  /**
   * Inclusive maximum separation at equal normalized arc length in planar trace units.
   * Defaults to zero, which requires certified equality of the ordered geometric corners.
   */
  distanceTolerance?: number;
};

/** Packs the nonnegative distance tolerance in planar trace units. */
export function getGPUVariationalLCSRankingParameterValues(
  settings: GPUVariationalLCSRankingSettings = {},
  destination = new Float32Array(GPU_VARIATIONAL_LCS_RANKING_PARAMETER_LENGTH)
): Float32Array {
  validateCapacity(
    VARIATIONAL_LCS_ID,
    'ranking parameter destination length',
    destination.length,
    GPU_VARIATIONAL_LCS_RANKING_PARAMETER_LENGTH
  );
  const distanceTolerance = settings.distanceTolerance ?? 0;
  validateFiniteNumber(VARIATIONAL_LCS_ID, 'ranking.distanceTolerance', distanceTolerance, 0);
  destination[0] = distanceTolerance;
  return destination;
}

export function captureVariationalLCSRanking<Settings, Positions, Index, Score, Status>(
  id: string,
  ranking: {
    parameters: Settings;
    output: {
      positions: Positions;
      offsets: Index;
      sourceFeatureRows: Index;
      scores: Score;
      status: Record<(typeof RANKING_STATUS_FIELDS)[number], Status>;
    };
  }
) {
  const captured = captureConstructionFields(ranking, ['parameters', 'output']);
  validateRequirement(
    id,
    captured.output != null,
    'ranking.output must supply positions, offsets, sourceFeatureRows, scores and status'
  );
  const output = captureConstructionFields(captured.output, [
    'positions',
    'offsets',
    'sourceFeatureRows',
    'scores',
    'status'
  ]);
  validateRequirement(
    id,
    output.status != null,
    'ranking.output.status must supply the ranked cardinality and diagnostic scalars'
  );
  validateStatusFields(
    id,
    output.status,
    RANKING_STATUS_FIELDS,
    name =>
      `ranking.output.status.${String(name)} is unsupported; accepted fields are ${RANKING_STATUS_FIELDS.join(', ')}`
  );
  return Object.freeze({
    parameters: captured.parameters,
    output: Object.freeze({
      ...output,
      status: captureConstructionFields(output.status, RANKING_STATUS_FIELDS)
    })
  });
}

export function validateVariationalLCSRanking(
  id: string,
  ranking: GPUVariationalLCSRanking,
  seedCount: number
) {
  validateCapacity(
    id,
    'seeds length with ranking',
    seedCount,
    0,
    GPU_VARIATIONAL_LCS_RANKING_MAXIMUM_SEED_COUNT
  );
  const {output} = ranking;
  const inputs = [
    [
      'ranking.parameters',
      ranking.parameters,
      'float32',
      GPU_VARIATIONAL_LCS_RANKING_PARAMETER_LENGTH
    ]
  ] as const;
  const outputs = [
    ['ranking.output.positions', output.positions, 'float32x2', undefined],
    ['ranking.output.offsets', output.offsets, 'uint32', undefined],
    ['ranking.output.sourceFeatureRows', output.sourceFeatureRows, 'uint32', undefined],
    ['ranking.output.scores', output.scores, 'float32', undefined],
    ...RANKING_STATUS_FIELDS.map(
      name => [`ranking.output.status.${name}`, output.status[name], 'uint32', 1] as const
    )
  ] as const;
  for (const [name, view, format, length] of [...inputs, ...outputs]) {
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    if (length !== undefined) validateViewLength(id, name, view, length);
  }
  validateVariationalLCSRankingCapacity(
    id,
    output.sourceFeatureRows.length,
    output.positions.length,
    ['ranking.output.sourceFeatureRows length', 'ranking.output.positions length']
  );
  validateViewLength(
    id,
    'ranking.output.offsets',
    output.offsets,
    output.sourceFeatureRows.length + 1
  );
  validateViewLength(id, 'ranking.output.scores', output.scores, output.sourceFeatureRows.length);
  return {inputs, outputs};
}

export function validateVariationalLCSRankingCapacity(
  id: string,
  lineCapacity: number,
  vertexCapacity: number,
  [linePath, vertexPath] = ['ranking.lineCapacity', 'ranking.vertexCapacity']
): void {
  validateCapacity(id, linePath, lineCapacity, 0, GPU_VARIATIONAL_LCS_RANKING_MAXIMUM_SEED_COUNT);
  validateCapacity(id, vertexPath, vertexCapacity, 0, MAXIMUM_RANKED_VERTEX_CAPACITY);
}
