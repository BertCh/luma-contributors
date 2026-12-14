// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUSensitivityIndicesProps, GPUSensitivitySobolProps} from './gpu-sensitivity-indices';
import {
  SENSITIVITY_BOOTSTRAP_BODY_WGSL,
  SENSITIVITY_BOOTSTRAP_WGSL,
  SENSITIVITY_CENTER_WGSL,
  SENSITIVITY_CONFIDENCE_WGSL,
  SENSITIVITY_MORRIS_STEP_CHECK_BODY_WGSL,
  SENSITIVITY_MORRIS_STEP_CHECK_WGSL,
  SENSITIVITY_MORRIS_WGSL,
  SENSITIVITY_SOBOL_ESTIMATE_BODY_WGSL,
  SENSITIVITY_SOBOL_ESTIMATE_WGSL,
  SENSITIVITY_SUMMARY_READ_WGSL,
  SENSITIVITY_SUMMARY_WGSL,
  SENSITIVITY_TREE_BODY_WGSL,
  SENSITIVITY_TREE_WGSL,
  getSensitivitySummaryMergeWGSL,
  getSobolContributionWGSL
} from './sensitivity-indices-kernels';
import {
  getSensitivityReductionLevels,
  SENSITIVITY_CONFIDENCE_MULTIPLIER,
  SENSITIVITY_INDICES_ID,
  SENSITIVITY_SUMMARY_WORD_COUNT,
  SENSITIVITY_WORKGROUP_SIZE
} from './sensitivity-indices-parameters';

type SensitivityReduction = {
  name: string;
  rowCount: number;
  seriesCount: number;
  bindings: WGSLKernelBinding[];
  declarations: string;
  constants?: Record<string, number>;
  compensateSignedSum?: boolean;
};

function reduceSensitivity<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  reduction: SensitivityReduction
): GraphDataView<'float32'> {
  const {name, rowCount, seriesCount, bindings, declarations, constants, compensateSignedSum} =
    reduction;
  const levels = getSensitivityReductionLevels(rowCount);
  let previous: GraphDataView<'float32'> | undefined;
  for (const [level, tileCount] of levels.entries()) {
    const nodeId = `${id}-${name}-${level}`;
    const output = createTransientView(
      graph,
      `${nodeId}-summaries`,
      'float32',
      tileCount * seriesCount * SENSITIVITY_SUMMARY_WORD_COUNT
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: nodeId,
        operation: SENSITIVITY_INDICES_ID,
        bindings: [
          ...(previous ? [getWGSLKernelBinding('inputSummaries', previous)] : bindings),
          getWGSLKernelBinding('outputSummaries', output, 'read_write')
        ],
        invocationCount: tileCount * seriesCount * SENSITIVITY_WORKGROUP_SIZE,
        workgroupSize: SENSITIVITY_WORKGROUP_SIZE,
        guardIndex: false,
        constants: {
          ROW_COUNT: level === 0 ? rowCount : levels[level - 1],
          SERIES_COUNT: seriesCount,
          TILE_COUNT: tileCount,
          ...(level === 0 ? constants : {})
        },
        declarations: /* wgsl */ `
override ROW_COUNT: u32;
override SERIES_COUNT: u32;
override TILE_COUNT: u32;
${SENSITIVITY_SUMMARY_WGSL}
${getSensitivitySummaryMergeWGSL(compensateSignedSum === true)}
${SENSITIVITY_TREE_WGSL}
${
  previous
    ? /* wgsl */ `
${SENSITIVITY_SUMMARY_READ_WGSL}
fn getContribution(series: u32, row: u32) -> SensitivitySummary {
  return readSummary(series * ROW_COUNT + row);
}
`
    : declarations
}
`,
        body: SENSITIVITY_TREE_BODY_WGSL
      })
    );
    previous = output;
  }
  return previous!;
}

function addSobolNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  props: GPUSensitivitySobolProps,
  resultCount: number
): GraphDataView<'uint32'> {
  const {
    parameterCount,
    columnCount,
    baseSampleCount,
    resampleCount,
    modelOutputs,
    parameters,
    output
  } = props;
  const modelBinding = getWGSLKernelBinding('modelOutputs', modelOutputs);
  const centers = reduceSensitivity(graph, nodes, id, {
    name: 'center',
    rowCount: baseSampleCount * (parameterCount + 2),
    seriesCount: columnCount,
    bindings: [modelBinding],
    constants: {COLUMN_COUNT: columnCount},
    declarations: `override COLUMN_COUNT: u32;\n${SENSITIVITY_CENTER_WGSL}`
  });

  const drawCount = baseSampleCount * resampleCount;
  const draws =
    drawCount > 0 ? createTransientView(graph, `${id}-draws`, 'uint32', drawCount) : undefined;
  if (draws) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-bootstrap-draws`,
        operation: SENSITIVITY_INDICES_ID,
        bindings: [
          getWGSLKernelBinding('parameters', parameters),
          getWGSLKernelBinding('draws', draws, 'read_write')
        ],
        invocationCount: drawCount,
        constants: {BASE_SAMPLE_COUNT: baseSampleCount},
        declarations: SENSITIVITY_BOOTSTRAP_WGSL,
        body: SENSITIVITY_BOOTSTRAP_BODY_WGSL
      })
    );
  }

  const estimateCount = resultCount * (resampleCount + 1);
  const totals = reduceSensitivity(graph, nodes, id, {
    name: 'sobol',
    rowCount: baseSampleCount,
    seriesCount: estimateCount,
    bindings: [
      modelBinding,
      getWGSLKernelBinding('centers', centers),
      ...(draws ? [getWGSLKernelBinding('draws', draws)] : [])
    ],
    constants: {
      COLUMN_COUNT: columnCount,
      PARAMETER_COUNT: parameterCount,
      RESULT_COUNT: resultCount
    },
    declarations: `override COLUMN_COUNT: u32;\n${getSobolContributionWGSL(Boolean(draws))}`
  });
  const estimates = createTransientView(graph, `${id}-estimates`, 'float32', estimateCount * 4);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-sobol-estimates`,
      operation: SENSITIVITY_INDICES_ID,
      bindings: [
        getWGSLKernelBinding('inputSummaries', totals),
        getWGSLKernelBinding('centers', centers),
        getWGSLKernelBinding('estimates', estimates, 'read_write')
      ],
      invocationCount: estimateCount,
      constants: {COLUMN_COUNT: columnCount},
      declarations: `override COLUMN_COUNT: u32;\n${SENSITIVITY_SOBOL_ESTIMATE_WGSL}`,
      body: SENSITIVITY_SOBOL_ESTIMATE_BODY_WGSL
    })
  );

  const confidence = draws
    ? reduceSensitivity(graph, nodes, id, {
        name: 'confidence',
        rowCount: resampleCount,
        seriesCount: resultCount,
        bindings: [getWGSLKernelBinding('estimates', estimates)],
        constants: {RESULT_COUNT: resultCount},
        declarations: SENSITIVITY_CONFIDENCE_WGSL
      })
    : undefined;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-sobol`,
      operation: SENSITIVITY_INDICES_ID,
      bindings: [
        getWGSLKernelBinding('estimates', estimates),
        ...(confidence ? [getWGSLKernelBinding('inputSummaries', confidence)] : []),
        getWGSLKernelBinding('firstOrder', output.firstOrder, 'read_write'),
        getWGSLKernelBinding('totalOrder', output.totalOrder, 'read_write'),
        getWGSLKernelBinding('firstConfidence', output.firstOrderConfidence, 'read_write'),
        getWGSLKernelBinding('totalConfidence', output.totalOrderConfidence, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write'),
        getWGSLKernelBinding('confidenceValidity', output.confidenceValidity, 'read_write')
      ],
      invocationCount: resultCount,
      declarations: `${GET_NAN_WGSL}\n${confidence ? SENSITIVITY_SOBOL_ESTIMATE_WGSL : ''}`,
      body: /* wgsl */ `
  let offset = estimatesOffset + index * 4u;
  let valid = estimates[offset + 2u] != 0.0;
  firstOrder[firstOrderOffset + index] = select(getNaN(), estimates[offset], valid);
  totalOrder[totalOrderOffset + index] = select(getNaN(), estimates[offset + 1u], valid);
  validity[validityOffset + index] = u32(valid);
  ${
    confidence
      ? /* wgsl */ `
  let summary = readSummary(index);
  let divisor = max(summary.count - 1.0, 1.0);
  let firstHalfWidth = ${SENSITIVITY_CONFIDENCE_MULTIPLIER} * sqrt(summary.moment / divisor);
  let totalHalfWidth = ${SENSITIVITY_CONFIDENCE_MULTIPLIER} * sqrt(summary.secondMoment / divisor);
  let confidenceValid = valid && summary.invalid == 0.0 &&
    isFiniteValue(firstHalfWidth) && isFiniteValue(totalHalfWidth);
  firstConfidence[firstConfidenceOffset + index] = select(getNaN(), firstHalfWidth, confidenceValid);
  totalConfidence[totalConfidenceOffset + index] = select(getNaN(), totalHalfWidth, confidenceValid);
  confidenceValidity[confidenceValidityOffset + index] = u32(confidenceValid);
  `
      : /* wgsl */ `
  firstConfidence[firstConfidenceOffset + index] = getNaN();
  totalConfidence[totalConfidenceOffset + index] = getNaN();
  confidenceValidity[confidenceValidityOffset + index] = 0u;
  `
  }
`
    })
  );
  // Confidence validity already includes point validity whenever intervals are enabled.
  return confidence ? output.confidenceValidity : output.validity;
}

export function getSensitivityIndicesNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUSensitivityIndicesProps
): GPUCommandNode<Parameters>[] {
  const {parameterCount, columnCount, modelOutputs, parameters, output} = props;
  const resultCount = parameterCount * columnCount;
  const nodes: GPUCommandNode<Parameters>[] = [];
  let completionFlags: GraphDataView<'uint32'>;
  if (props.method === 'sobol') {
    completionFlags = addSobolNodes(graph, nodes, id, props, resultCount);
  } else {
    const {output, steps, trajectoryCount} = props;
    const trajectoryValidity = createTransientView(
      graph,
      `${id}-trajectory-validity`,
      'uint32',
      trajectoryCount
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-check-morris-steps`,
        operation: SENSITIVITY_INDICES_ID,
        bindings: [
          getWGSLKernelBinding('steps', steps),
          getWGSLKernelBinding('trajectoryValidity', trajectoryValidity, 'read_write')
        ],
        invocationCount: trajectoryCount,
        constants: {PARAMETER_COUNT: parameterCount},
        declarations: SENSITIVITY_MORRIS_STEP_CHECK_WGSL,
        body: SENSITIVITY_MORRIS_STEP_CHECK_BODY_WGSL
      })
    );
    const moments = reduceSensitivity(graph, nodes, id, {
      name: 'morris',
      rowCount: trajectoryCount,
      seriesCount: resultCount,
      bindings: [
        getWGSLKernelBinding('modelOutputs', modelOutputs),
        getWGSLKernelBinding('steps', steps),
        getWGSLKernelBinding('trajectoryValidity', trajectoryValidity),
        getWGSLKernelBinding('parameters', parameters)
      ],
      constants: {PARAMETER_COUNT: parameterCount, COLUMN_COUNT: columnCount},
      declarations: SENSITIVITY_MORRIS_WGSL,
      compensateSignedSum: true
    });
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-morris`,
        operation: SENSITIVITY_INDICES_ID,
        bindings: [
          getWGSLKernelBinding('inputSummaries', moments),
          getWGSLKernelBinding('mu', output.mu, 'read_write'),
          getWGSLKernelBinding('muStar', output.muStar, 'read_write'),
          getWGSLKernelBinding('sigma', output.sigma, 'read_write'),
          getWGSLKernelBinding('validity', output.validity, 'read_write')
        ],
        invocationCount: resultCount,
        declarations: `${GET_NAN_WGSL}\n${SENSITIVITY_SOBOL_ESTIMATE_WGSL}`,
        body: /* wgsl */ `
  let summary = readSummary(index);
  // Morris uses the otherwise unused second moment for the signed sum's rounding correction.
  let signedSum = summary.totalSum + summary.secondMoment;
  let signedMean = select(summary.firstSum + summary.mean, signedSum / summary.count, isFiniteValue(signedSum));
  let absoluteMean = abs(summary.firstSum) + summary.secondMean;
  let standardDeviation = sqrt(summary.moment / max(summary.count - 1.0, 1.0));
  let valid = summary.invalid == 0.0 && isFiniteValue(signedMean) &&
    isFiniteValue(absoluteMean) && isFiniteValue(standardDeviation);
  mu[muOffset + index] = select(getNaN(), signedMean, valid);
  muStar[muStarOffset + index] = select(getNaN(), absoluteMean, valid);
  sigma[sigmaOffset + index] = select(getNaN(), standardDeviation, valid);
  validity[validityOffset + index] = u32(valid);
`
      })
    );
    completionFlags = output.validity;
  }
  nodes.push(
    ...new GPUReduction({
      id: `${id}-complete`,
      input: completionFlags,
      output: output.status.complete,
      operation: 'min'
    }).getCommandNodes(graph)
  );
  return nodes;
}
