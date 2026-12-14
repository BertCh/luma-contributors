// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  CPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation,
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihood as PublicGPUSpatialPanelErrorRandomEffectsMaximumLikelihood,
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ENTITY_COUNT,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ITERATIONS,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PERIOD_COUNT,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PREDICTOR_COUNT
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  computeSpatialPanelErrorRandomEffectsMaximumLikelihoodOnCPU,
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihood,
  type GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodProps,
  getGPUSpatialPanelErrorRandomEffectsParameterValues
} from '../../../src/gpu-spatial-analysis/spatial-panel-error/index';
import {
  getGPUAnalysisOperator,
  getGPUAnalysisOperatorForms
} from '../../../src/gpu-spatial-analysis/ontology/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computePanelErrorProfileOracle,
  LAMBDA_SCALE_FIXTURE,
  POOLED_FIXTURE,
  TIME_CLUSTER_QUASI_DEMEANING_FIXTURE,
  VARIANCE_COMPONENTS_FIXTURE
} from './spatial-panel-error-random-effects-oracle';

const ID = 'spatial-panel-error-random-effects-maximum-likelihood';

it('registers the public spatial contributor and both operation forms', () => {
  const identity = {
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    exportName: 'GPUSpatialPanelErrorRandomEffectsMaximumLikelihood'
  } as const;
  expect(PublicGPUSpatialPanelErrorRandomEffectsMaximumLikelihood).toBe(
    GPUSpatialPanelErrorRandomEffectsMaximumLikelihood
  );
  expect(getGPUAnalysisOperator(identity)).toMatchObject({
    ...identity,
    tier: 'reference',
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    readback: 'none'
  });
  expect(getGPUAnalysisOperatorForms(identity)).toMatchObject({
    cpu: {
      package: identity.package,
      exportName: CPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation.name
    },
    gpu: {
      package: identity.package,
      exportName: GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation.name
    },
    arrays: [
      {
        package: identity.package,
        exportName: computeSpatialPanelErrorRandomEffectsMaximumLikelihoodOnCPU.name
      }
    ]
  });
});

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let sequence = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `panel-view-${sequence++}`, format, length);
  const props: GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodProps = {
    periodCount: 2,
    predictorCount: 1,
    maximumIterations: 2,
    predictors: view('float32', 8),
    response: view('float32', 8),
    parameters: view('float32', 3),
    weights: {
      offsets: view('uint32', 5),
      neighbors: view('uint32', 4),
      weights: view('float32', 4),
      status: {complete: view('uint32', 1)}
    },
    output: {
      coefficients: view('float32', 2),
      summary: view('float32', 6),
      residuals: view('float32', 8),
      clusteredCovariance: {
        axis: 'entity',
        matrix: view('float32', 4),
        validity: view('uint32', 1)
      },
      status: {
        code: view('uint32', 1),
        approximation: view('uint32', 1),
        converged: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
  return {graph, props, view};
}

it('audits the kernels at the panel and search limits with optional covariance and weight status', () => {
  const {graph, props, view} = createFixture();
  const entityCount = GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ENTITY_COUNT;
  props.periodCount = GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PERIOD_COUNT;
  props.predictorCount = GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PREDICTOR_COUNT;
  props.maximumIterations = GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ITERATIONS;
  const rowCount = entityCount * props.periodCount;
  const coefficientCount = props.predictorCount + 1;
  const edgeCapacity = entityCount * (entityCount - 1);
  props.predictors = view('float32', rowCount * props.predictorCount);
  props.response = view('float32', rowCount);
  props.weights = {
    offsets: view('uint32', entityCount + 1),
    neighbors: view('uint32', edgeCapacity),
    weights: view('float32', edgeCapacity),
    status: {
      complete: view('uint32', 1),
      count: view('uint32', 1),
      requiredCount: view('uint32', 1),
      overflow: view('uint32', 1),
      candidateOverflow: view('uint32', 1)
    }
  };
  props.output.coefficients = view('float32', coefficientCount);
  props.output.residuals = view('float32', rowCount);
  props.output.clusteredCovariance = {
    axis: 'time',
    matrix: view('float32', coefficientCount ** 2),
    validity: view('uint32', 1)
  };
  const contributor = new GPUSpatialPanelErrorRandomEffectsMaximumLikelihood(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  const kernels = getParsedKernelSources(nodes);
  expect(
    [...kernels.values()].some(source => source.includes('fn publishClusteredCovariance'))
  ).toBe(true);
  for (const kernel of kernels.configurations) {
    expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
  }
});

const refusals: [string, (fixture: ReturnType<typeof createFixture>) => void][] = [
  [
    'weights entityCount must be an integer in [2, 16]',
    ({props, view}) => {
      props.weights.offsets = view('uint32', 18);
    }
  ],
  [
    'weights.weights length must equal neighbors length',
    ({props, view}) => {
      props.weights.weights = view('float32', 3);
    }
  ],
  [
    'periodCount must be an integer in [2, 16]',
    ({props}) => {
      props.periodCount = 1;
    }
  ],
  [
    'predictorCount must be an integer in [1, 7]',
    ({props}) => {
      props.predictorCount = 8;
    }
  ],
  [
    'maximumIterations must be an integer in [1, 8]',
    ({props}) => {
      props.maximumIterations = 9;
    }
  ],
  [
    'response rowCount must exceed predictorCount + 1',
    ({props}) => {
      props.predictorCount = 7;
    }
  ],
  [
    'predictors must have 8 rows',
    ({props, view}) => {
      props.predictors = view('float32', 7);
    }
  ],
  [
    'response must be packed, uint32-aligned float32 GPU data',
    ({props, view}) => {
      props.response = view('uint32', 8) as unknown as GraphDataView<'float32'>;
    }
  ],
  [
    'output.summary must have 6 rows',
    ({props, view}) => {
      props.output.summary = view('float32', 5);
    }
  ],
  [
    'parameters must have 3 rows',
    ({props, view}) => {
      props.parameters = view('float32', 2);
    }
  ],
  [
    "output.clusteredCovariance.axis must be 'entity' or 'time'",
    ({props, view}) => {
      props.output.clusteredCovariance = {
        axis: 'row' as 'time',
        matrix: view('float32', 4),
        validity: view('uint32', 1)
      };
    }
  ],
  [
    'output.clusteredCovariance.matrix must have 4 rows',
    ({props, view}) => {
      props.output.clusteredCovariance = {
        axis: 'time',
        matrix: view('float32', 3),
        validity: view('uint32', 1)
      };
    }
  ],
  [
    'output.clusteredCovariance.validity must have 1 rows',
    ({props, view}) => {
      props.output.clusteredCovariance = {
        axis: 'entity',
        matrix: view('float32', 4),
        validity: view('uint32', 2)
      };
    }
  ],
  [
    'output.status.approximation must have 1 rows',
    ({props, view}) => {
      props.output.status.approximation = view('uint32', 2);
    }
  ],
  [
    'output.status.complete is not a supported status field',
    ({props, view}) => {
      Object.assign(props.output.status, {complete: view('uint32', 1)});
    }
  ],
  [
    'weights.status.unresolvedCount is unsupported',
    ({props, view}) => {
      props.weights.status = {unresolvedCount: view('uint32', 1)};
    }
  ],
  [
    'weights.status.converged is unsupported',
    ({props, view}) => {
      props.weights.status = {converged: view('uint32', 1)};
    }
  ],
  [
    'weights.status.iterationLimitReached is unsupported',
    ({props, view}) => {
      props.weights.status = {iterationLimitReached: view('uint32', 1)};
    }
  ],
  [
    'weights.status.invalidCount is unsupported',
    ({props, view}) => {
      props.weights.status = {invalidCount: view('uint32', 1)};
    }
  ],
  [
    'output.status.approximation',
    ({props}) => {
      props.output.status.approximation = props.output.status.code;
    }
  ],
  [
    'output.residuals conflicts with response',
    ({props}) => {
      props.output.residuals = props.response;
    }
  ]
];

it.each(refusals)('refuses invalid construction with %s', (message, mutate) => {
  const fixture = createFixture();
  mutate(fixture);
  expect(() => new GPUSpatialPanelErrorRandomEffectsMaximumLikelihood(fixture.props)).toThrow(
    message
  );
});

it('packs finite per-frame values and refuses values outside each documented bound', () => {
  expect(getGPUSpatialPanelErrorRandomEffectsParameterValues()).toEqual(
    Float32Array.of(0.9, 32, 0.001)
  );
  expect(
    getGPUSpatialPanelErrorRandomEffectsParameterValues({
      maximumScaledLambda: 0,
      maximumVarianceRatio: 0,
      tolerance: 1
    })
  ).toEqual(Float32Array.of(0, 0, 1));
  expect(() =>
    getGPUSpatialPanelErrorRandomEffectsParameterValues({maximumScaledLambda: 1})
  ).toThrow(new RegExp(`^${ID}.*maximumScaledLambda.*0.95`));
  expect(() =>
    getGPUSpatialPanelErrorRandomEffectsParameterValues({maximumVarianceRatio: 65})
  ).toThrow(new RegExp(`^${ID}.*maximumVarianceRatio.*64`));
  expect(() => getGPUSpatialPanelErrorRandomEffectsParameterValues({tolerance: 0})).toThrow(
    new RegExp(`^${ID}.*tolerance.*1e-6`)
  );
});

it('captures nested ports, emits parsable WGSL within eight bindings, and budgets its commands', () => {
  const {graph, props, view} = createFixture();
  const contributor = new GPUSpatialPanelErrorRandomEffectsMaximumLikelihood(props);
  const originalMatrix = props.output.clusteredCovariance?.matrix;
  const originalComplete = props.weights.status?.complete;
  props.periodCount = 99;
  props.maximumIterations = 99;
  props.weights.status = {complete: view('uint32', 1)};
  const cluster = props.output.clusteredCovariance;
  if (cluster) {
    cluster.axis = 'time';
    cluster.matrix = view('float32', 4);
  }
  expect(contributor.props.output.clusteredCovariance?.matrix).toBe(originalMatrix);
  expect(contributor.props.output.clusteredCovariance?.axis).toBe('entity');
  expect(contributor.props.weights.status?.complete).toBe(originalComplete);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
  const resources = nodes.flatMap(node => node.resources ?? []);
  expect(resources.some(use => 'buffer' in use && use.buffer === originalComplete)).toBe(true);
  expect(
    resources.some(use => 'buffer' in use && use.buffer === props.weights.status?.complete)
  ).toBe(false);
  const kernels = getParsedKernelSources(nodes);
  expect(kernels.size).toBeGreaterThan(0);
  for (const {source} of kernels.configurations) {
    expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
  }
  const profile = [...kernels.values()].find(shader => shader.includes('fn fitProfile'));
  expect(profile).toContain('const ENTITY_COUNT = 4u;');
  expect(profile).toContain('const PERIOD_COUNT = 2u;');
  expect(profile).toContain('getDenseCholeskyLogDeterminant_4(&meanCovariance, &meanFactor)');
});

it('checks the dense oracle against closed-form variance components and entity scores', () => {
  const result = computePanelErrorProfileOracle(VARIANCE_COMPONENTS_FIXTURE, 0, 2);
  // Within RSS = 8 and normalized between RSS = 40/5. The ML divisor is 8.
  expect(result.innovationVariance).toBeCloseTo(2, 12);
  expect(result.logDeterminant).toBeCloseTo(4 * Math.log(5), 12);
  expect(result.logLikelihood).toBeCloseTo(-4 * (1 + Math.log(4 * Math.PI)) - 2 * Math.log(5), 12);
  expect(result.coefficients[0]).toBeCloseTo(10, 12);
  expect(result.coefficients[1]).toBeCloseTo(2, 12);
  for (const [slot, value] of [1.25, -0.5, -0.5, 0.25].entries()) {
    expect(result.clusteredCovariance[slot]).toBeCloseTo(value, 12);
  }
  const time = computePanelErrorProfileOracle(VARIANCE_COMPONENTS_FIXTURE, 0, 2, 'time');
  for (const value of time.clusteredCovariance) expect(value).toBeCloseTo(0, 12);
});

it('checks both determinant factors on a graph with known spatial eigenvalues', () => {
  // Two disjoint swaps give eigenvalues (-1,-1,1,1). At lambda=1/2 and ratio=2,
  // A A' eigenvalues are (9/4,9/4,1/4,1/4) and I+4 A A' has (10,10,2,2).
  const base = computePanelErrorProfileOracle(VARIANCE_COMPONENTS_FIXTURE, 0.5, 0);
  const random = computePanelErrorProfileOracle(VARIANCE_COMPONENTS_FIXTURE, 0.5, 2);
  expect(base.logDeterminant).toBeCloseTo(-8 * Math.log(0.75), 12);
  expect(random.logDeterminant - base.logDeterminant).toBeCloseTo(2 * Math.log(20), 12);
});

it('counts only declared commands with or without weight status', () => {
  for (const hasComplete of [false, true]) {
    const {graph, props} = createFixture();
    props.maximumIterations = 1;
    props.output.residuals = undefined;
    props.output.clusteredCovariance = undefined;
    if (!hasComplete) props.weights.status = undefined;
    const contributor = new GPUSpatialPanelErrorRandomEffectsMaximumLikelihood(props);
    expect(contributor.estimatedCommandNodeCount).toBe(hasComplete ? 9 : 7);
    expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
  }
});

it('accepts disjoint output ranges across dispatches and refuses aligned overlaps in one dispatch', () => {
  const {graph, props, view} = createFixture();
  const packed = view('float32', 9);
  props.output.summary = graph.createDataView(packed.buffer, {format: 'float32', length: 6});
  props.output.status.iterationCount = graph.createDataView(packed.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 24
  });
  const contributor = new GPUSpatialPanelErrorRandomEffectsMaximumLikelihood(props);
  expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
  props.output.coefficients = graph.createDataView(packed.buffer, {
    format: 'float32',
    length: 2,
    byteOffset: 28
  });
  expect(() => new GPUSpatialPanelErrorRandomEffectsMaximumLikelihood(props)).toThrow(
    /aligned binding/
  );
});

it('uses scale-relative pivots for a full-rank oracle design in small predictor units', () => {
  const tiny = {
    ...POOLED_FIXTURE,
    predictors: Float32Array.from(POOLED_FIXTURE.predictors, value => value * 2 ** -30)
  };
  const fit = computePanelErrorProfileOracle(tiny, 0, 0);
  expect(fit.coefficients[1] / 2 ** 30).toBeCloseTo(2, 12);
  expect(fit.residuals).toEqual([-1, 1, -1, 1]);
});

it('pins the transformed time-cluster score result independently of the old precision scores', () => {
  const fixture = TIME_CLUSTER_QUASI_DEMEANING_FIXTURE;
  // At ratio 1/2 the transformed intercept is 1/sqrt(2), the period residual sums
  // are +3 and -3, and the intercept bread is 1/3. Its CR0 variance is exactly 1.
  const oracle = computePanelErrorProfileOracle(fixture, 0, 0.5, 'time');
  expect(oracle.clusteredCovariance[0]).toBeCloseTo(1, 12);
  const fit = computeSpatialPanelErrorRandomEffectsMaximumLikelihoodOnCPU(
    {
      ...fixture,
      parameters: getGPUSpatialPanelErrorRandomEffectsParameterValues({
        maximumScaledLambda: 0,
        maximumVarianceRatio: 2
      })
    },
    {entityCount: 3, periodCount: 2, predictorCount: 1, clusterAxis: 'time'}
  );
  expect(fit.code).toEqual(Uint32Array.of(0));
  expect(fit.converged).toEqual(Uint32Array.of(1));
  expect(fit.covarianceValidity).toEqual(Uint32Array.of(1));
  expect(fit.summary[1]).toBeCloseTo(0.5, 3);
  expect(fit.summary[2]).toBeCloseTo(2, 3);
  expect(fit.covariance[0]).toBeCloseTo(1, 3);
});

it('fits a nonzero spatial parameter on the CPU and matches a full-panel conditional solution', () => {
  const fixture = LAMBDA_SCALE_FIXTURE;
  const fit = computeSpatialPanelErrorRandomEffectsMaximumLikelihoodOnCPU(
    {
      ...fixture,
      parameters: getGPUSpatialPanelErrorRandomEffectsParameterValues({
        maximumScaledLambda: 0.8,
        maximumVarianceRatio: 16
      })
    },
    {entityCount: 4, periodCount: 3, predictorCount: 2, clusterAxis: 'entity'}
  );
  expect(fit.code).toEqual(Uint32Array.of(0));
  expect(fit.covarianceValidity).toEqual(Uint32Array.of(1));
  expect(Math.abs(fit.summary[0])).toBeGreaterThan(0.05);
  const oracle = computePanelErrorProfileOracle(fixture, fit.summary[0], fit.summary[1]);
  expect(fit.summary[4]).toBeCloseTo(oracle.logLikelihood, 4);
  expect(oracle.logLikelihood).toBeGreaterThan(
    computePanelErrorProfileOracle(fixture, 0, fit.summary[1]).logLikelihood
  );
  for (const [slot, value] of oracle.clusteredCovariance.entries()) {
    expect(fit.covariance[slot]).toBeCloseTo(value, 4);
  }
});
