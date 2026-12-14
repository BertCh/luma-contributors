// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {SEGMENT_WORKGROUP_SIZE} from '../../../analysis-core/kernels/sorted-segment-sums';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding as bind,
  preflightWGSLKernelNode,
  type WGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUGlobalPoissonGLMProps} from './gpu-global-poisson-glm';
import {
  getGLMFieldReductionDispatchShape,
  getGLMFieldReductionLevelSizes,
  getGLMFieldReductionNodes
} from '../../../analysis-core/kernels/glm-field-reduction';
import {
  getGlobalPoissonGLMInformationFieldCount,
  getGlobalPoissonGLMKernelSources,
  GLOBAL_POISSON_GLM_HEADER_WORDS,
  GLOBAL_POISSON_GLM_ROW_WORDS,
  INITIAL_FIELD_COUNT,
  STEP_FIELD_COUNT
} from './global-poisson-glm-kernels';
import {
  GLOBAL_POISSON_GLM_DEFAULT_MAXIMUM_ITERATIONS,
  GLOBAL_POISSON_GLM_OPERATION
} from './global-poisson-glm-parameters';

const ROW_WORKGROUP_SIZE = 32;
// Seven independent outputs plus fit state in the status pass.
const MAXIMUM_STORAGE_BINDING_COUNT = 8;

/** @internal */
export function getGlobalPoissonGLMNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUGlobalPoissonGLMProps
): GPUCommandNode<Parameters>[] {
  const {output, maximumIterations = GLOBAL_POISSON_GLM_DEFAULT_MAXIMUM_ITERATIONS} = props;
  const rowCount = props.response.length;
  const coefficientCount = props.predictorCount + 1;
  const sizes = getGLMFieldReductionLevelSizes(rowCount);
  const initialFields = INITIAL_FIELD_COUNT + props.predictorCount;
  const informationFields = getGlobalPoissonGLMInformationFieldCount(coefficientCount);
  const getReductionShapes = (fieldCount: number) =>
    sizes.map(size => getGLMFieldReductionDispatchShape(size, fieldCount));
  const informationShapes = getReductionShapes(informationFields);
  const stepShapes = getReductionShapes(STEP_FIELD_COUNT);
  const gateShapes = [
    [rowCount, ROW_WORKGROUP_SIZE],
    [1, ROW_WORKGROUP_SIZE],
    ...informationShapes,
    ...stepShapes
  ] as const;
  const stateLength = GLOBAL_POISSON_GLM_HEADER_WORDS + 2 * coefficientCount;
  const rowLength = rowCount * GLOBAL_POISSON_GLM_ROW_WORDS;
  for (const [name, length] of [
    ['row statistics', rowLength],
    ['initial partials', sizes[0] * initialFields],
    ['information partials', sizes[0] * informationFields],
    ['step partials', sizes[0] * STEP_FIELD_COUNT],
    ['fit state', stateLength],
    ['dispatch gate', 3 * gateShapes.length]
  ] as const) {
    const byteLength = length * 4;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      byteLength,
      'Reduce response.length or predictorCount'
    );
    validateMaximumCount(id, `${name} bytes`, byteLength, graph.device.limits.maxBufferSize);
  }
  validateMaximumCount(
    id,
    'storage bindings per shader stage',
    MAXIMUM_STORAGE_BINDING_COUNT,
    graph.device.limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(
    id,
    'reduction workgroup storage bytes',
    SEGMENT_WORKGROUP_SIZE * 4,
    graph.device.limits.maxComputeWorkgroupStorageSize
  );
  for (const [invocationCount, workgroupSize] of [
    ...gateShapes,
    ...getReductionShapes(initialFields)
  ]) {
    preflightWGSLKernelNode(graph, {
      id,
      operation: id,
      invocationCount,
      workgroupSize,
      bindings: []
    });
  }

  const operation = GLOBAL_POISSON_GLM_OPERATION;
  const scratch = (name: string, length: number) =>
    createContributorTransientView(graph, `${id}-internal-${name}`, 'float32', length);
  const state = scratch('fit-state', stateLength);
  const rows = scratch('row-statistics', rowLength);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-internal-dispatch`,
    operation: id,
    shapes: gateShapes
  });
  const stateRead = bind('state', state);
  const stateWrite = bind('state', state, 'read_write');
  const rowsRead = bind('rows', rows);
  const rowsWrite = bind('rows', rows, 'read_write');
  const response = bind('response', props.response);
  const parameters = bind('parameters', props.parameters);
  const predictors = props.predictors ? [bind('predictors', props.predictors)] : [];
  const offsets = props.offset ? [bind('logOffsets', props.offset)] : [];
  const mask = props.mask ? [bind('rowMask', props.mask)] : [];
  const source = getGlobalPoissonGLMKernelSources(props);
  const createPartials = (name: string, fieldCount: number) =>
    sizes.map((size, level) => scratch(`${name}-${level}`, size * fieldCount));
  const initialPartials = createPartials('initial-partials', initialFields);
  const informationPartials = createPartials('information-partials', informationFields);
  const stepPartials = createPartials('step-partials', STEP_FIELD_COUNT);
  const initialTotals = bind('initialTotals', initialPartials[sizes.length - 1]);
  const informationTotals = bind('totals', informationPartials[sizes.length - 1]);
  const stepTotals = bind('totals', stepPartials[sizes.length - 1]);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const append = (
    name: string,
    bindings: WGSLKernelBinding[],
    declarations: string,
    body: string,
    invocationCount = 1,
    gateSlot?: number
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation,
        bindings,
        declarations: source.shape + declarations,
        body,
        invocationCount,
        workgroupSize: ROW_WORKGROUP_SIZE,
        ...(gateSlot === undefined ? {} : gate.getGate(gateSlot))
      })
    );
  };

  const appendReduction = (
    name: string,
    fieldCount: number,
    partials: typeof initialPartials,
    leafBindings: WGSLKernelBinding[],
    leafDeclarations: string,
    leafExpression: string,
    reduction: 'sum' | 'max',
    gateStart?: number
  ) => {
    nodes.push(
      ...getGLMFieldReductionNodes(graph, {
        id: `${id}-${name}`,
        operation,
        rowCount,
        fieldCount,
        partials,
        leafBindings,
        leafDeclarations: source.shape + leafDeclarations,
        leafExpression,
        reduction,
        neutralValue: '0.0',
        ...(gateStart === undefined ? {} : {gate: {dispatch: gate, firstSlot: gateStart}})
      })
    );
  };

  append(
    'classify',
    [response, ...predictors, ...offsets, ...mask, rowsWrite],
    source.finite + source.design + source.logOffset,
    source.classify,
    rowCount
  );
  appendReduction(
    'initial',
    initialFields,
    initialPartials,
    [rowsRead, response, ...offsets, ...predictors],
    source.design + source.logOffset + source.initialContribution,
    'getInitialContribution(row, field)',
    'sum'
  );
  // contract-allow: single-invocation initializes at most nine coefficient slots.
  append(
    'initialize',
    [initialTotals, parameters, stateWrite, gate.binding],
    source.finite,
    `
  ${source.initialize}
  if (statusCode == OK) { ${gate.armWGSL} } else { ${gate.disarmWGSL} }
`
  );

  const appendInformation = (name: string, gated: boolean) => {
    append(
      `${name}-rows`,
      [stateRead, rowsWrite, response, ...predictors, ...offsets],
      source.finite + source.design + source.logOffset + source.linearCombination,
      source.mapRows,
      rowCount,
      gated ? 0 : undefined
    );
    appendReduction(
      `${name}-information`,
      informationFields,
      informationPartials,
      [stateRead, rowsRead, ...predictors],
      source.design + source.informationContribution,
      'getInformationContribution(row, field)',
      'sum',
      gated ? 2 : undefined
    );
  };

  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const name = `iteration-${iteration}`;
    appendInformation(name, true);
    // contract-allow: single-invocation factors and solves a matrix of at most nine columns.
    append(
      `${name}-solve`,
      [stateWrite, informationTotals, initialTotals],
      source.cholesky,
      source.solve,
      1,
      1
    );
    appendReduction(
      `${name}-step`,
      STEP_FIELD_COUNT,
      stepPartials,
      [stateRead, rowsRead, ...predictors],
      source.finite + source.design + source.linearCombination + source.stepContribution,
      'getStepContribution(row, field)',
      'max',
      2 + sizes.length
    );
    // The gate writer uses a direct dispatch. After termination it returns without reading totals.
    // contract-allow: single-invocation advances at most nine coefficients.
    append(
      `${name}-advance`,
      [stateWrite, stepTotals, parameters, gate.binding],
      source.finite,
      `
  if (dispatch[dispatchOffset] == 0u) { return; }
  if (state[stateOffset + CODE] == OK) { ${source.advance} }
  if (state[stateOffset + CODE] != OK || state[stateOffset + CONVERGED] == 1.0) {
    ${gate.disarmWGSL}
  }
`
    );
  }

  appendInformation('final', false);
  // contract-allow: single-invocation factors a matrix of at most nine columns.
  append(
    'check-final-rank',
    [stateWrite, informationTotals, initialTotals],
    source.cholesky,
    source.factor
  );
  append(
    'publish-coefficients',
    [stateRead, bind('coefficients', output.coefficients, 'read_write')],
    source.nan,
    source.publishCoefficients,
    coefficientCount
  );
  append(
    'publish-means',
    [stateRead, rowsRead, bind('fittedMeans', output.fittedMeans, 'read_write')],
    source.nan,
    source.publishMeans,
    rowCount
  );
  append(
    'publish-status',
    [
      stateRead,
      bind('validity', output.validity, 'read_write'),
      bind('validCount', output.status.validCount, 'read_write'),
      bind('invalidCount', output.status.invalidCount, 'read_write'),
      bind('iterationCount', output.status.iterationCount, 'read_write'),
      bind('converged', output.status.converged, 'read_write'),
      bind('iterationLimitReached', output.status.iterationLimitReached, 'read_write'),
      bind('code', output.status.code, 'read_write')
    ],
    '',
    source.publishStatus
  );
  return nodes;
}
