// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUSpatialPanelErrorMaximumLikelihood,
  type GPUSpatialPanelErrorMaximumLikelihoodProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-error-maximum-likelihood';
import {
  GPUSpatialPanelErrorMaximumLikelihoodOperation,
  type SpatialPanelErrorMaximumLikelihoodOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-error-maximum-likelihood-operation';
import {
  computeSpatialPanelErrorMaximumLikelihoodOnCPU,
  CPUSpatialPanelErrorMaximumLikelihoodOperation
} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-spatial-panel-error-maximum-likelihood-operation';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  ENTITY_COUNT,
  ENTITY_PERMUTATION,
  makeExtremeScalePanel,
  makeLastScoreTilePanel,
  makePanelFixture,
  makeRoundedSlopePanel,
  oracleChiSquareOneSurvival,
  oracleExtremeScalePanelCovariance,
  oraclePanelCovariance,
  oraclePanelDiagnostics,
  oracleSandwich,
  PERIOD_COUNT,
  PREDICTOR_COUNT,
  TIME_CLUSTER_IDS
} from './panel-error-fixed-effects-oracle';

const CONTRIBUTOR_ID = 'spatial-panel-error-maximum-likelihood';
const CPU_OPTIONS = {periodCount: PERIOD_COUNT, predictorCount: PREDICTOR_COUNT, maximumPower: 16};

function createContributorProps() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let viewCount = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `panel-covariance-test-${viewCount++}`, format, length);
  const cluster = {
    axis: 'entity' as 'entity' | 'time',
    matrix: view('float32', 4),
    validity: view('uint32', 1),
    clusterIds: view('uint32', ENTITY_COUNT)
  };
  const rows = ENTITY_COUNT * PERIOD_COUNT;
  const props: GPUSpatialPanelErrorMaximumLikelihoodProps = {
    ...CPU_OPTIONS,
    effects: 'twoWay',
    predictors: view('float32', rows * PREDICTOR_COUNT),
    response: view('float32', rows),
    weights: {
      offsets: view('uint32', ENTITY_COUNT + 1),
      neighbors: view('uint32', 2 * ENTITY_COUNT),
      weights: view('float32', 2 * ENTITY_COUNT),
      status: {candidateOverflow: view('uint32', 1)}
    },
    output: {
      table: view('float32', 16),
      summary: view('float32', 22),
      status: {code: view('uint32', 1)},
      clusteredCovariance: cluster
    }
  };
  return {graph, props, cluster, view};
}

type Setup = ReturnType<typeof createContributorProps>;
const refusals: [string, (setup: Setup) => void][] = [
  [
    "axis must be 'entity' or 'time'",
    ({cluster}) => {
      cluster.axis = 'both' as 'entity';
    }
  ],
  [
    'matrix must have 4 rows',
    ({cluster, view}) => {
      cluster.matrix = view('float32', 3);
    }
  ],
  [
    'matrix must be packed',
    ({cluster, view}) => {
      cluster.matrix = view('uint32', 4) as unknown as GraphDataView<'float32'>;
    }
  ],
  [
    'validity must have 1 rows',
    ({cluster, view}) => {
      cluster.validity = view('uint32', 2);
    }
  ],
  [
    'validity must be packed',
    ({cluster, view}) => {
      cluster.validity = view('float32', 1) as unknown as GraphDataView<'uint32'>;
    }
  ],
  [
    'clusterIds must have 6 rows',
    ({cluster, view}) => {
      cluster.clusterIds = view('uint32', 5);
    }
  ],
  [
    'clusterIds must be packed',
    ({cluster, view}) => {
      cluster.clusterIds = view('float32', 6) as unknown as GraphDataView<'uint32'>;
    }
  ]
];

it.each(refusals)('refuses an invalid covariance port: %s', (reason, mutate) => {
  const setup = createContributorProps();
  mutate(setup);
  expect(() => new GPUSpatialPanelErrorMaximumLikelihood(setup.props)).toThrow(
    new RegExp(`^${CONTRIBUTOR_ID}(?:[: ]+)output\\.clusteredCovariance\\.${reason}`)
  );
});

it('refuses overlapping covariance outputs and input aliases', () => {
  const {graph, props, cluster, view} = createContributorProps();
  const shared = view('float32', 4);
  cluster.matrix = shared;
  cluster.validity = graph.createDataView(shared.buffer, {format: 'uint32', length: 1});
  expect(() => new GPUSpatialPanelErrorMaximumLikelihood(props)).toThrow(
    /output\.clusteredCovariance\.matrix and output\.clusteredCovariance\.validity.*must not overlap/
  );
  cluster.validity = view('uint32', 1);
  cluster.clusterIds = graph.createDataView(props.output.table.buffer, {
    format: 'uint32',
    length: ENTITY_COUNT
  });
  expect(() => new GPUSpatialPanelErrorMaximumLikelihood(props)).toThrow(
    /output\.clusteredCovariance\.clusterIds/
  );
});

it('snapshots the covariance routes and declares bounded tiled WGSL within its node estimate', () => {
  const {graph, props, cluster} = createContributorProps();
  const originalMatrix = cluster.matrix;
  const originalIds = cluster.clusterIds;
  const contributor = new GPUSpatialPanelErrorMaximumLikelihood(props);
  cluster.axis = 'time';
  cluster.matrix = props.output.table;
  expect(contributor.props.output.clusteredCovariance).toMatchObject({axis: 'entity'});
  expect(contributor.props.output.clusteredCovariance?.matrix).toBe(originalMatrix);
  expect(contributor.props.output.clusteredCovariance?.clusterIds).toBe(originalIds);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const kernels = getParsedKernelSources(nodes);
  const profileResiduals = kernels.get(`${CONTRIBUTOR_ID}-error-panel-profile-residuals`);
  expect(profileResiduals).toContain('getRow(index, &rowValues)');
  expect(profileResiduals).toContain('W_PROFILE_CORRECTION');
  expect(profileResiduals).toContain('getRoundedDifference(firstStageResidual, correction');
  const covarianceKernels = kernels.configurations.filter(kernel =>
    kernel.id.includes('-clustered-covariance-')
  );
  expect(covarianceKernels.map(kernel => kernel.id)).toEqual(
    expect.arrayContaining([
      `${CONTRIBUTOR_ID}-clustered-covariance-score-tiles`,
      `${CONTRIBUTOR_ID}-clustered-covariance-sandwich-merge`
    ])
  );
  const bread = kernels.get(`${CONTRIBUTOR_ID}-clustered-covariance-bread`);
  const scores = kernels.get(`${CONTRIBUTOR_ID}-clustered-covariance-score-tiles`);
  const sandwich = kernels.get(`${CONTRIBUTOR_ID}-clustered-covariance-sandwich-tiles`);
  expect(bread).toMatch(
    /if \(inverseEntryNeedsFactor[\s\S]+BREAD_SCALED_FACTOR;[\s\S]+let value = \(direction\[column\] \/ scales\[column\]\)/
  );
  expect(bread).toContain('intermediateExponent - secondDivisor.exp + quotient.exp');
  expect(bread).toContain('bread[breadOffset] = BREAD_INVERSE;');
  expect(scores).toContain('useFactor && !scoreProductInRange');
  expect(sandwich).toContain('abs(scaledScore[column]) <= MAXIMUM_INFLUENCE * columnScale');
  expect(sandwich).toContain('atomicStore(&numericalFailure[numericalFailureOffset], 1u)');
  expect(sandwich).toContain(
    `solveDenseCholesky_${PREDICTOR_COUNT + PERIOD_COUNT}(&factor, &factorization, &scaledScore)`
  );
  expect(sandwich).toContain(
    'influence[slope] += bread[breadOffset + 1u + slope * WIDTH + column]'
  );
  for (const kernel of covarianceKernels)
    expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
});

it('enforces the slope and design width bounds used by the dense covariance kernels', () => {
  const {props} = createContributorProps();
  expect(() => new GPUSpatialPanelErrorMaximumLikelihood({...props, predictorCount: 16})).toThrow(
    'predictorCount must be an integer in [1, 15]'
  );
  expect(() => new GPUSpatialPanelErrorMaximumLikelihood({...props, periodCount: 15})).toThrow(
    'predictorCount + periodCount - 1 <= 15'
  );
});

it('validates both named operation forms and declares matching covariance shapes', () => {
  const props: SpatialPanelErrorMaximumLikelihoodOperationProps = {
    ...CPU_OPTIONS,
    entityCount: ENTITY_COUNT,
    predictors: 'predictors',
    response: 'response',
    weights: {offsets: 'offsets', neighbors: 'neighbors', weights: 'weights'},
    output: {
      table: 'table',
      summary: 'summary',
      status: {code: 'code'},
      clusteredCovariance: {axis: 'time', matrix: 'matrix', validity: 'validity'}
    }
  };
  const cluster = props.output.clusteredCovariance!;
  for (const Operation of [
    GPUSpatialPanelErrorMaximumLikelihoodOperation,
    CPUSpatialPanelErrorMaximumLikelihoodOperation
  ]) {
    for (const field of ['matrix', 'validity', 'clusterIds'] as const) {
      expect(
        () =>
          new Operation({
            ...props,
            output: {...props.output, clusteredCovariance: {...cluster, [field]: ''}}
          })
      ).toThrow(
        `${CONTRIBUTOR_ID} output.clusteredCovariance.${field} must name a non-empty graph value`
      );
    }
    expect(
      () =>
        new Operation({
          ...props,
          output: {...props.output, clusteredCovariance: {...cluster, axis: 'both' as 'time'}}
        })
    ).toThrow("output.clusteredCovariance.axis must be 'entity' or 'time'");
  }
  const operation = new GPUSpatialPanelErrorMaximumLikelihoodOperation(props);
  expect(operation.outputs['covariance']).toMatchObject({
    value: 'matrix',
    format: 'float32',
    length: 4
  });
  expect(operation.outputs['covarianceValidity']).toMatchObject({
    value: 'validity',
    format: 'uint32',
    length: 1
  });
});

it('checks the hand-derived scalar-weight covariance before slope rounding and across two score tiles', () => {
  const roundedSlope = makeRoundedSlopePanel();
  const exactOptions = {logDeterminant: 'exact', predictorCount: 1, maximumPower: 2} as const;
  const roundedFit = computeSpatialPanelErrorMaximumLikelihoodOnCPU(roundedSlope, {
    ...exactOptions,
    periodCount: roundedSlope.periodCount,
    clusterAxis: 'entity'
  });
  expect(roundedFit.status).toEqual(Uint32Array.of(0));
  expect(roundedFit.table[4]).toBe(2 ** 23);
  expect(roundedFit.covarianceValidity).toEqual(Uint32Array.of(1));
  expect(roundedFit.covariance![0]).toBeCloseTo(3 / 64, 7);

  const lastTile = makeLastScoreTilePanel();
  for (const [clusterAxis, expected] of [
    ['entity', 1 / 32],
    ['time', 1 / 4]
  ] as const) {
    const fit = computeSpatialPanelErrorMaximumLikelihoodOnCPU(lastTile, {
      ...exactOptions,
      periodCount: lastTile.periodCount,
      clusterAxis
    });
    expect(fit.status).toEqual(Uint32Array.of(0));
    expect(fit.covarianceValidity).toEqual(Uint32Array.of(1));
    expect(fit.covariance![0]).toBeCloseTo(expected, 7);
  }
});

it('the sandwich oracle gives the hand-computed result for unequal groups and singleton rows', () => {
  const design = [-2, -1, 0, 1, 2].map(value => [1, value]);
  const response = [1, -1, 0, -1, 1];
  // X'u=0, X'X=10. Group slope scores -1 and 1 give (1+1)/100.
  expect(oracleSandwich(design, response, [0, 0, 2, 2, 2])[1][1]).toBeCloseTo(0.02, 14);
  // Singleton scores are -2, 1, 0, -1 and 2.
  expect(oracleSandwich(design, response, [0, 1, 2, 3, 4])[1][1]).toBeCloseTo(0.1, 14);
});

it.each([
  'entity',
  'time'
] as const)('%s covariance fits float32 despite an overflowing slope inverse on a full-rank panel', axis => {
  const fixture = makeExtremeScalePanel();
  const {predictorScale, innovationScale, predictors} = fixture;
  // The Gram of the sign columns A and C is 16 I. The slopes use A and 2(A+d C).
  const contrast = predictors[1] / (2 * predictorScale) - 1;
  expect(Math.fround(1 / (64 * predictorScale ** 2 * contrast ** 2))).toBe(Infinity);
  const entityVariance = innovationScale ** 2 / (4 * predictorScale ** 2 * contrast ** 2);
  // Entity scores in (A, C) are proportional to (0, +/-1). The added period term gives
  // time scores proportional to (2 C, 2 A), with zero cross-product summed over periods.
  const expected = axis === 'entity' ? [1, -0.5, -0.5, 0.25] : [4 * (1 + contrast ** 2), -2, -2, 1];
  const covariance = oracleExtremeScalePanelCovariance(fixture, axis);
  covariance.forEach((value, index) => {
    expect(Number.isFinite(Math.fround(value))).toBe(true);
    expect(value / entityVariance).toBeCloseTo(expected[index], 9);
  });
  for (const singular of [fixture.singularPredictors, fixture.dependentPredictors]) {
    expect(() =>
      oracleExtremeScalePanelCovariance({...fixture, predictors: singular}, axis)
    ).toThrow('Singular oracle fixture');
  }
});

it('establishes that the small-innovation fixture loses raw slope products and has normal covariance', () => {
  const fixture = makeExtremeScalePanel(2 ** -92);
  const {predictors, profileResiduals, predictorScale, innovationScale} = fixture;
  for (let row = 0; row < profileResiduals.length; row++) {
    for (let slope = 0; slope < 2; slope++) {
      expect(Math.abs(Math.fround(predictors[row * 2 + slope] * profileResiduals[row]))).toBe(0);
    }
  }
  const contrast = predictors[1] / (2 * predictorScale) - 1;
  const firstVariance = innovationScale ** 2 / (4 * predictorScale ** 2 * contrast ** 2);
  expect(firstVariance).toBeGreaterThan(2 ** -126);
  expect(oracleExtremeScalePanelCovariance(fixture, 'entity')[0] / firstVariance).toBeCloseTo(1, 9);
});

it.each([
  'unit',
  'time',
  'twoWay'
] as const)('%s CPU slopes use a float64 sandwich with the nuisance design and the requested clusters', effects => {
  const axis = effects === 'time' ? 'time' : 'entity';
  const fixture = makePanelFixture();
  const labels = axis === 'entity' ? fixture.clusterIds : TIME_CLUSTER_IDS;
  const options = {...CPU_OPTIONS, effects, clusterAxis: axis} as const;
  const fit = computeSpatialPanelErrorMaximumLikelihoodOnCPU(
    {...fixture, clusterIds: labels},
    options
  );
  const unclustered = computeSpatialPanelErrorMaximumLikelihoodOnCPU(
    {...fixture, clusterIds: undefined},
    {...CPU_OPTIONS, effects}
  );
  expect(Array.from(fit.status)).toEqual([0]);
  expect(fit.covarianceValidity).toEqual(Uint32Array.of(1));
  expect(fit.table).toEqual(unclustered.table);
  expect(fit.summary).toEqual(unclustered.summary);
  const expected = oraclePanelCovariance(fixture, effects, fit.summary[1], axis, labels);
  const singleton = oraclePanelCovariance(fixture, effects, fit.summary[1], axis);
  expect(expected.some((value, index) => Math.abs(value - singleton[index]) > 1e-5)).toBe(true);
  expect(Math.abs(expected[1])).toBeGreaterThan(1e-6);
  expected.forEach((value, index) => expect(fit.covariance![index]).toBeCloseTo(value, 6));
  if (axis === 'entity') {
    const permuted = makePanelFixture(ENTITY_PERMUTATION);
    const permutedFit = computeSpatialPanelErrorMaximumLikelihoodOnCPU(permuted, options);
    expect(permutedFit.covarianceValidity).toEqual(Uint32Array.of(1));
    expected.forEach((value, index) =>
      expect(permutedFit.covariance![index]).toBeCloseTo(value, 6)
    );
  }
});

it('validates label shape and preserves pooled diagnostics and loss semantics', () => {
  const fixture = makePanelFixture();
  const options = {...CPU_OPTIONS, clusterAxis: 'entity'} as const;
  expect(() => computeSpatialPanelErrorMaximumLikelihoodOnCPU(fixture, CPU_OPTIONS)).toThrow(
    'computeSpatialPanelErrorMaximumLikelihoodOnCPU clusterIds requires clusterAxis'
  );
  expect(() =>
    computeSpatialPanelErrorMaximumLikelihoodOnCPU(
      {...fixture, clusterIds: Uint32Array.of(0)},
      options
    )
  ).toThrow('computeSpatialPanelErrorMaximumLikelihoodOnCPU clusterIds must have 6 rows');
  const fit = computeSpatialPanelErrorMaximumLikelihoodOnCPU(fixture, options);
  expect(fit.diagnosticStatus).toEqual(Uint32Array.of(0));
  expect(oracleChiSquareOneSurvival(0)).toBeCloseTo(1, 10);
  expect(oracleChiSquareOneSurvival(3.841458820694124)).toBeCloseTo(0.05, 10);
  oraclePanelDiagnostics(fixture).forEach((value, index) => {
    expect(fit.diagnosticTests[index * 2]).toBeCloseTo(value, 5);
    expect(fit.diagnosticTests[index * 2 + 1]).toBeCloseTo(oracleChiSquareOneSurvival(value), 5);
  });
  const loss = computeSpatialPanelErrorMaximumLikelihoodOnCPU(
    {
      ...fixture,
      weights: {...fixture.weights, status: {candidateOverflow: Uint32Array.of(1)}}
    },
    options
  );
  expect(loss.status).toEqual(Uint32Array.of(3));
  expect(loss.diagnosticStatus).toEqual(Uint32Array.of(1));
  expect(loss.diagnosticTests.every(Number.isNaN)).toBe(true);
  expect(loss.covarianceValidity).toEqual(Uint32Array.of(0));
  expect(loss.covariance?.every(Number.isNaN)).toBe(true);
});
