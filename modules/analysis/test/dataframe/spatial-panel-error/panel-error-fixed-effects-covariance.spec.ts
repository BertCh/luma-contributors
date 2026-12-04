// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUSpatialPanelErrorMaximumLikelihood} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-error-maximum-likelihood';
import {
  GPUSpatialPanelErrorMaximumLikelihoodOperation,
  type SpatialPanelErrorMaximumLikelihoodOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-error-maximum-likelihood-operation';
import {CPUSpatialPanelErrorMaximumLikelihoodOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-spatial-panel-error-maximum-likelihood-operation';
import {getPanelErrorClusteredCovarianceNodes} from '../../../src/gpu-spatial-analysis/spatial-regression/panel-error-clustered-covariance';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {recordWGSLKernelNodes} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphRows} from '../../utils/mixed-execution-test-utils';
import {addLegacyPanelCovariance} from './panel-error-covariance-legacy-test-utils';
import {
  ENTITY_COUNT,
  ENTITY_PERMUTATION,
  IDENTITY_ENTITY_COUNT,
  makeExtremeScalePanel,
  makeLastScoreTilePanel,
  makePanelFixture,
  makeRoundedSlopePanel,
  oracleChiSquareOneSurvival,
  oracleExtremeScalePanelCovariance,
  oraclePanelCovariance,
  oraclePanelDiagnostics,
  PERIOD_COUNT,
  PREDICTOR_COUNT,
  TIME_CLUSTER_IDS
} from './panel-error-fixed-effects-oracle';

const FIT_OUTPUTS = [
  'table',
  'summary',
  'code',
  'converged',
  'residuals',
  'traceErrors',
  'tests',
  'status'
];
const COVARIANCE_OUTPUTS = ['covariance', 'covarianceValidity'];
const ISOLATED_PANEL_ID = 'scaled-cluster-sandwich';

function rawWords(rows: OperationGraphRows): Uint8Array {
  return new Uint8Array(rows.buffer, rows.byteOffset, rows.byteLength);
}

function expectCovariance(
  observed: ArrayLike<number>,
  expected: readonly number[],
  relativeTolerance = 0.003
) {
  expect(observed.length).toBe(expected.length);
  expect(observed[1]).toBe(observed[2]);
  for (const [index, value] of expected.entries()) {
    expect(Number.isFinite(observed[index])).toBe(true);
    expect(Math.abs(observed[index] - value)).toBeLessThan(
      2e-6 + Math.abs(value) * relativeTolerance
    );
  }
}

for (const {axis, effects, permutation} of [
  {axis: 'entity', effects: 'unit', permutation: undefined},
  {axis: 'entity', effects: 'twoWay', permutation: ENTITY_PERMUTATION},
  {axis: 'time', effects: 'time', permutation: ENTITY_PERMUTATION}
] as const) {
  it(`${effects} effects and ${axis} clusters match the dense sandwich through GPU and CPU operations`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makePanelFixture(permutation);
    const labels = axis === 'time' ? TIME_CLUSTER_IDS : permutation && fixture.clusterIds;
    const props: SpatialPanelErrorMaximumLikelihoodOperationProps = {
      entityCount: ENTITY_COUNT,
      periodCount: PERIOD_COUNT,
      predictorCount: PREDICTOR_COUNT,
      maximumPower: 16,
      effects,
      predictors: 'predictors',
      response: 'response',
      weights: {
        offsets: 'offsets',
        neighbors: 'neighbors',
        weights: 'weights',
        status: {candidateOverflow: 'candidateOverflow'}
      },
      diagnostics: {tests: 'tests', status: 'status'},
      output: {
        table: 'table',
        summary: 'summary',
        residuals: 'residuals',
        powerTraceStandardErrors: 'traceErrors',
        status: {code: 'code', converged: 'converged'}
      }
    };
    const inputs = {
      predictors: {format: 'float32', values: fixture.predictors},
      response: {format: 'float32', values: fixture.response},
      offsets: {format: 'uint32', values: fixture.weights.offsets},
      neighbors: {format: 'uint32', values: fixture.weights.neighbors},
      weights: {format: 'float32', values: fixture.weights.weights},
      candidateOverflow: {format: 'uint32', values: Uint32Array.of(0)}
    } as const;
    const baseline = await runOperationGraph(device, {
      inputs,
      operations: [new GPUSpatialPanelErrorMaximumLikelihoodOperation(props)],
      outputs: FIT_OUTPUTS
    });
    const withCluster: SpatialPanelErrorMaximumLikelihoodOperationProps = {
      ...props,
      output: {
        ...props.output,
        clusteredCovariance: {
          axis,
          clusterIds: labels ? 'clusterIds' : undefined,
          matrix: 'covariance',
          validity: 'covarianceValidity'
        }
      }
    };
    for (const Operation of [
      GPUSpatialPanelErrorMaximumLikelihoodOperation,
      CPUSpatialPanelErrorMaximumLikelihoodOperation
    ]) {
      const result = await runOperationGraph(device, {
        inputs: labels ? {...inputs, clusterIds: {format: 'uint32', values: labels}} : inputs,
        operations: [new Operation(withCluster)],
        outputs: [...FIT_OUTPUTS, ...COVARIANCE_OUTPUTS]
      });
      expect(Array.from(result['code'])).toEqual([0]);
      expect(Array.from(result['covarianceValidity'])).toEqual([1]);
      expectCovariance(
        result['covariance'],
        oraclePanelCovariance(fixture, effects, result['summary'][1], axis, labels)
      );
      if (Operation === GPUSpatialPanelErrorMaximumLikelihoodOperation) {
        for (const output of FIT_OUTPUTS)
          expect(rawWords(result[output]), output).toEqual(rawWords(baseline[output]));
      }
      expect(Array.from(result['status'])).toEqual([0]);
      oraclePanelDiagnostics(fixture).forEach((expected, index) => {
        const statistic = result['tests'][index * 2];
        const probability = result['tests'][index * 2 + 1];
        expect(Number.isFinite(statistic)).toBe(true);
        expect(Math.abs(statistic - expected)).toBeLessThan(1e-4 + 1e-3 * Math.abs(expected));
        expect(Number.isFinite(probability)).toBe(true);
        expect(Math.abs(probability - oracleChiSquareOneSurvival(expected))).toBeLessThan(2e-4);
      });
    }
  });
}

function runIdentityWeightPanel(
  device: Device,
  fixture: ReturnType<typeof makeRoundedSlopePanel>,
  axis?: 'entity' | 'time'
) {
  return runOperationGraph(device, {
    inputs: {
      predictors: {format: 'float32', values: fixture.predictors},
      response: {format: 'float32', values: fixture.response},
      eigenvalues: {format: 'float32', values: fixture.eigenvalues},
      offsets: {format: 'uint32', values: fixture.weights.offsets},
      neighbors: {format: 'uint32', values: fixture.weights.neighbors},
      weights: {format: 'float32', values: fixture.weights.weights}
    },
    operations: [
      new GPUSpatialPanelErrorMaximumLikelihoodOperation({
        entityCount: IDENTITY_ENTITY_COUNT,
        periodCount: fixture.periodCount,
        predictorCount: 1,
        maximumPower: 2,
        effects: 'unit',
        logDeterminant: 'exact',
        eigenvalues: 'eigenvalues',
        predictors: 'predictors',
        response: 'response',
        weights: {offsets: 'offsets', neighbors: 'neighbors', weights: 'weights'},
        output: {
          table: 'table',
          summary: 'summary',
          residuals: 'residuals',
          status: {code: 'code'},
          clusteredCovariance: axis
            ? {axis, matrix: 'covariance', validity: 'covarianceValidity'}
            : undefined
        }
      })
    ],
    outputs: ['table', 'summary', 'residuals', 'code', ...(axis ? COVARIANCE_OUTPUTS : [])]
  });
}

it('preserves the sub-ULP slope correction in covariance while keeping published residual words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeRoundedSlopePanel();
  const baseline = await runIdentityWeightPanel(device, fixture);
  const clustered = await runIdentityWeightPanel(device, fixture, 'entity');
  expect(clustered['code']).toEqual(Uint32Array.of(0));
  expect(clustered['table'][4]).toBe(2 ** 23);
  expect(clustered['covarianceValidity']).toEqual(Uint32Array.of(1));
  // Cluster influences are (-1, -1, -1, 3)/16. Reconstructing from the rounded slope gives 1/16.
  expect(clustered['covariance'][0]).toBeCloseTo(3 / 64, 6);
  for (const name of ['table', 'summary', 'residuals', 'code']) {
    expect(rawWords(clustered[name]), name).toEqual(rawWords(baseline[name]));
  }
});

it('merges the second score tile and clusters the same unit fit along either axis', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeLastScoreTilePanel();
  const entity = await runIdentityWeightPanel(device, fixture, 'entity');
  const time = await runIdentityWeightPanel(device, fixture, 'time');
  // X'X=16. Entity scores (2, -2, 0, 0) give 1/32. Time scores (4, 4, -4, -4) give 1/4.
  for (const [result, expected] of [
    [entity, 1 / 32],
    [time, 1 / 4]
  ] as const) {
    expect(result['code']).toEqual(Uint32Array.of(0));
    expect(result['covarianceValidity']).toEqual(Uint32Array.of(1));
    expect(result['covariance'][0]).toBeCloseTo(expected, 6);
  }
  expect(rawWords(entity['table'])).toEqual(rawWords(time['table']));
});

function createPanelGraph(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, values.length)};
  };
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  return {
    graph,
    input,
    output,
    destroy: () => {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it('rewrites covariance when valid label groups change and suppresses lost panel outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makePanelFixture();
  const {graph, input, output, destroy} = createPanelGraph(device);
  try {
    const identity = Uint32Array.from({length: ENTITY_COUNT}, (_, index) => index);
    const labels = input('labels', 'uint32', identity);
    const loss = input('loss', 'uint32', Uint32Array.of(0));
    const response = input('response', 'float32', fixture.response);
    const matrix = output('matrix', 'float32', 4);
    const summary = output('summary', 'float32', 22);
    const validity = output('validity', 'uint32', 1);
    const code = output('code', 'uint32', 1);
    const tests = output('tests', 'float32', 6);
    const diagnosticStatus = output('diagnostic-status', 'uint32', 1);
    graph.add(
      new GPUSpatialPanelErrorMaximumLikelihood({
        periodCount: PERIOD_COUNT,
        predictorCount: PREDICTOR_COUNT,
        maximumPower: 16,
        predictors: input('predictors', 'float32', fixture.predictors).view,
        response: response.view,
        weights: {
          offsets: input('offsets', 'uint32', fixture.weights.offsets).view,
          neighbors: input('neighbors', 'uint32', fixture.weights.neighbors).view,
          weights: input('weights', 'float32', fixture.weights.weights).view,
          status: {candidateOverflow: loss.view}
        },
        diagnostics: {tests: tests.view, status: diagnosticStatus.view},
        output: {
          table: output('table', 'float32', 16).view,
          summary: summary.view,
          status: {code: code.view},
          clusteredCovariance: {
            axis: 'entity',
            clusterIds: labels.view,
            matrix: matrix.view,
            validity: validity.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      const invalid = identity.slice();
      invalid[1] = 0xffffffff;
      const missing = fixture.response.slice();
      missing[0] = NaN;
      for (const frame of [
        {labels: identity, loss: 0, response: fixture.response, fit: 0, diagnostic: 0, valid: 1},
        {
          labels: fixture.clusterIds,
          loss: 0,
          response: fixture.response,
          fit: 0,
          diagnostic: 0,
          valid: 1
        },
        {labels: invalid, loss: 0, response: fixture.response, fit: 0, diagnostic: 0, valid: 0},
        {labels: identity, loss: 1, response: fixture.response, fit: 3, diagnostic: 1, valid: 0},
        {labels: identity, loss: 0, response: missing, fit: 3, diagnostic: 1, valid: 0},
        {labels: identity, loss: 0, response: fixture.response, fit: 0, diagnostic: 0, valid: 1}
      ]) {
        labels.buffer.write(frame.labels);
        loss.buffer.write(Uint32Array.of(frame.loss));
        response.buffer.write(frame.response);
        submitGraph(device, compiled, undefined);
        expect(Array.from(await readUint32(code.buffer, 1))).toEqual([frame.fit]);
        expect(Array.from(await readUint32(validity.buffer, 1))).toEqual([frame.valid]);
        expect(Array.from(await readUint32(diagnosticStatus.buffer, 1))).toEqual([
          frame.diagnostic
        ]);
        const result = await readFloat32(matrix.buffer, 4);
        if (frame.valid) {
          const fittedSummary = await readFloat32(summary.buffer, 22);
          const expected = oraclePanelCovariance(
            fixture,
            'unit',
            fittedSummary[1],
            'entity',
            frame.labels
          );
          expectCovariance(result, expected);
          if (frame.labels === fixture.clusterIds) {
            const singleton = oraclePanelCovariance(fixture, 'unit', fittedSummary[1], 'entity');
            expect(
              expected.some(
                (value, index) =>
                  Math.abs(value - singleton[index]) > 2e-6 + Math.abs(value) * 0.003
              )
            ).toBe(true);
          }
        } else {
          expect(result.every(Number.isNaN)).toBe(true);
        }
        const diagnostics = await readFloat32(tests.buffer, 6);
        expect(diagnostics.every(frame.diagnostic ? Number.isNaN : Number.isFinite)).toBe(true);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});

function addIsolatedPanelCovariance(
  {graph, input, output}: ReturnType<typeof createPanelGraph>,
  fixture: Pick<
    ReturnType<typeof makeExtremeScalePanel>,
    'entityCount' | 'periodCount' | 'predictors' | 'profileResiduals'
  >,
  axis: 'entity' | 'time'
) {
  const {entityCount, periodCount, predictors, profileResiduals} = fixture;
  const rowCount = entityCount * periodCount;
  const predictorCount = predictors.length / rowCount;
  const design = input('design', 'float32', predictors);
  const residuals = input('profile-residuals', 'float32', profileResiduals);
  const matrix = output('matrix', 'float32', predictorCount ** 2);
  const validity = output('validity', 'uint32', 1);
  // Isolate covariance with a successful upstream status and lambda = 0.
  graph.add({
    getCommandNodes: commandGraph =>
      getPanelErrorClusteredCovarianceNodes(commandGraph, {
        id: ISOLATED_PANEL_ID,
        entityCount,
        periodCount,
        designWidth: predictorCount + 1,
        predictorCount,
        axis,
        offsets: input('offsets', 'uint32', new Uint32Array(rowCount + 1)).view,
        neighbors: input('neighbors', 'uint32', Uint32Array.of(0)).view,
        weights: input('weights', 'float32', Float32Array.of(0)).view,
        predictors: design.view,
        profileResiduals: residuals.view,
        summary: input('summary', 'float32', Float32Array.of(rowCount, 0)).view,
        code: input('code', 'uint32', Uint32Array.of(0)).view,
        matrix: matrix.view,
        validity: validity.view
      })
  });
  return {design, residuals, matrix, validity};
}

it.each([
  'entity',
  'time'
] as const)('%s covariance solves with an overflowing inverse and rewrites validity after range failures', async axis => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeExtremeScalePanel();
  const {predictors, profileResiduals} = fixture;
  const panel = createPanelGraph(device);
  const {graph, destroy} = panel;
  try {
    const {design, residuals, matrix, validity} = addIsolatedPanelCovariance(panel, fixture, axis);
    const expected = oracleExtremeScalePanelCovariance(fixture, axis);
    const compiled = graph.compile();
    try {
      const readCovariance = async (valid: boolean) => {
        submitGraph(device, compiled, undefined);
        expect(await readUint32(validity.buffer, 1)).toEqual([Number(valid)]);
        return readFloat32(matrix.buffer, 4);
      };
      // The normalized Gram's last pivot is about 1e-4, amplifying float32 rounding.
      expectCovariance(await readCovariance(true), expected, 0.03);

      design.buffer.write(fixture.singularPredictors);
      expect((await readCovariance(false)).every(Number.isNaN)).toBe(true);

      design.buffer.write(predictors);
      // In the first case individual outer products fit but their sum exceeds float32 range.
      for (const residualMultiplier of [2 ** (axis === 'entity' ? 7 : 6), 2 ** 12]) {
        expect(Math.fround(expected[0] * residualMultiplier ** 2)).toBe(Infinity);
        residuals.buffer.write(profileResiduals.map(value => value * residualMultiplier));
        expect((await readCovariance(false)).every(Number.isNaN)).toBe(true);
      }

      const tiny = makeExtremeScalePanel(2 ** -92);
      expect(oracleExtremeScalePanelCovariance(tiny, axis)[0]).toBeGreaterThan(2 ** -126);
      residuals.buffer.write(tiny.profileResiduals);
      expect((await readCovariance(false)).every(Number.isNaN)).toBe(true);

      residuals.buffer.write(profileResiduals);
      expectCovariance(await readCovariance(true), expected, 0.03);
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});

it('withholds covariance for a tiny third slope equal to the sum of the first two', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeExtremeScalePanel();
  const panel = createPanelGraph(device);
  try {
    const {matrix, validity} = addIsolatedPanelCovariance(
      panel,
      {...fixture, predictors: fixture.dependentPredictors},
      'entity'
    );
    const compiled = panel.graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readUint32(validity.buffer, 1)).toEqual([0]);
      expect((await readFloat32(matrix.buffer, 9)).every(Number.isNaN)).toBe(true);
    } finally {
      compiled.destroy();
    }
  } finally {
    panel.destroy();
  }
});

it.each([
  'entity',
  'time'
] as const)('%s covariance preserves the previous inverse-times-score words for a nonorthogonal design', async axis => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeExtremeScalePanel();
  const panel = createPanelGraph(device);
  const {graph, output, destroy} = panel;
  try {
    recordWGSLKernelNodes(graph);
    const {matrix, validity} = addIsolatedPanelCovariance(
      panel,
      {...fixture, predictors: fixture.ordinaryPredictors},
      axis
    );
    const reference = output('legacy-matrix', 'float32', 4);
    const covarianceMode = output('covariance-mode', 'float32', 1);
    const clusterCount = axis === 'entity' ? fixture.entityCount : fixture.periodCount;
    addLegacyPanelCovariance(
      graph,
      `${ISOLATED_PANEL_ID}-clustered-covariance`,
      clusterCount,
      reference.view,
      covarianceMode.view
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readUint32(validity.buffer, 1)).toEqual([1]);
      expect(await readFloat32(covarianceMode.buffer, 1)).toEqual([1]);
      const referenceValues = await readFloat32(reference.buffer, 4);
      expect(referenceValues.every(Number.isFinite)).toBe(true);
      expect(referenceValues[0]).toBeGreaterThan(0);
      expect(referenceValues[1]).toBeLessThan(0);
      expect(await readUint32(matrix.buffer, 4)).toEqual(await readUint32(reference.buffer, 4));
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});
