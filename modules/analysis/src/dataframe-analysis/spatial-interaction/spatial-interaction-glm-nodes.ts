// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getSegmentTreeSumWGSL,
  SEGMENT_PARTIAL_SUMS_WGSL,
  SEGMENT_WORKGROUP_SIZE
} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  preflightWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSpatialInteractionGLMProps} from './gpu-spatial-interaction-glm';
import {
  getFitStateLayout,
  getInformationFieldCount,
  getSpatialInteractionGLMKernelSources,
  INITIAL_FIELD_COUNT,
  OFFSET_EXTENT_FIELD_COUNT,
  ROW_STATISTIC_COUNT,
  STEP_FIELD_COUNT
} from './spatial-interaction-glm-kernels';
import {
  SPATIAL_INTERACTION_GLM_DEFAULT_MAXIMUM_ITERATIONS,
  SPATIAL_INTERACTION_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN
} from './spatial-interaction-glm-parameters';

const OPERATION = 'GPUSpatialInteractionGLM';
const ROW_WORKGROUP_SIZE = 32;
// Status binds six outputs and fit state. The maximal NB2 row pass also binds seven buffers.
const MAXIMUM_STORAGE_BINDING_COUNT = 7;

/** Fixed tree levels over rows, then over per-workgroup partials. */
export function getSpatialInteractionGLMReductionSizes(pairCount: number): number[] {
  const sizes: number[] = [];
  let inputSize = pairCount;
  do {
    inputSize = Math.ceil(inputSize / SEGMENT_WORKGROUP_SIZE);
    sizes.push(inputSize);
  } while (inputSize > 1);
  return sizes;
}

/** Packed, gated trees for the coupled score, information and step bounds. */
export function getSpatialInteractionGLMNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUSpatialInteractionGLMProps>
): GPUCommandNode<Parameters>[] {
  const {output, maximumIterations = SPATIAL_INTERACTION_GLM_DEFAULT_MAXIMUM_ITERATIONS} = props;
  const pairCount = props.flows.length;
  const coefficientCount = props.covariateCount + 1;
  const informationFieldCount = getInformationFieldCount(coefficientCount);
  const sizes = getSpatialInteractionGLMReductionSizes(pairCount);
  const stateLength = getFitStateLayout(coefficientCount).length;
  const rowLength = pairCount * ROW_STATISTIC_COUNT;
  const offsetFieldCount = props.offset ? OFFSET_EXTENT_FIELD_COUNT : 0;
  const getReductionInvocationCount = (size: number, fieldCount: number) =>
    size * fieldCount * SEGMENT_WORKGROUP_SIZE;
  const getShapes = (fieldCount: number) =>
    sizes.map(
      size => [getReductionInvocationCount(size, fieldCount), SEGMENT_WORKGROUP_SIZE] as const
    );
  const informationGateStart = 2;
  const stepGateStart = informationGateStart + sizes.length;
  const gateShapes = [
    [pairCount, ROW_WORKGROUP_SIZE],
    [1, ROW_WORKGROUP_SIZE],
    ...getShapes(informationFieldCount),
    ...getShapes(STEP_FIELD_COUNT)
  ] as const;

  // Preflight every allocation and dispatch shape before reserving any transient IDs.
  for (const [name, length] of [
    ['row statistics', rowLength],
    ['information partials', sizes[0] * informationFieldCount],
    ['initialization partials', sizes[0] * INITIAL_FIELD_COUNT],
    ['offset extrema partials', sizes[0] * offsetFieldCount],
    ['step partials', sizes[0] * STEP_FIELD_COUNT],
    ['fit state', stateLength],
    ['dispatch gate', 3 * (2 + 2 * sizes.length)]
  ] as const) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      length * 4,
      'Reduce flows.length or covariateCount'
    );
    validateMaximumCount(id, `${name} bytes`, length * 4, graph.device.limits.maxBufferSize);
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
    ...getShapes(INITIAL_FIELD_COUNT),
    ...(offsetFieldCount ? getShapes(offsetFieldCount) : [])
  ]) {
    preflightWGSLKernelNode(graph, {
      id,
      operation: id,
      invocationCount,
      workgroupSize,
      // The binding count and actual caller and scratch byte ranges are checked separately.
      bindings: []
    });
  }
  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const createPartials = (name: string, fieldCount: number) =>
    sizes.map((size, level) => scratch(`${name}-${level}`, size * fieldCount));
  const state = scratch('fit-state', stateLength);
  const rows = scratch('row-statistics', rowLength);
  const initialPartials = createPartials('initial-partials', INITIAL_FIELD_COUNT);
  const offsetPartials = props.offset
    ? createPartials('offset-partials', offsetFieldCount)
    : undefined;
  const informationPartials = createPartials('information-partials', informationFieldCount);
  const stepPartials = createPartials('step-partials', STEP_FIELD_COUNT);
  const initialTotals = initialPartials[initialPartials.length - 1];
  const informationTotals = informationPartials[informationPartials.length - 1];
  const stepTotals = stepPartials[stepPartials.length - 1];

  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: OPERATION,
    shapes: gateShapes
  });

  const fitRead = bind('fitState', state, 'read');
  const fitWrite = bind('fitState', state, 'read_write');
  const rowRead = bind('rowStatistics', rows, 'read');
  const parameters = bind('parameters', props.parameters, 'read');
  const flows = bind('flows', props.flows, 'read');
  const pairState = props.pairState ? [bind('pairStates', props.pairState, 'read')] : [];
  const covariates = bind('covariates', props.covariates, 'read');
  const design = props.offset ? [covariates, bind('offsets', props.offset, 'read')] : [covariates];
  const source = getSpatialInteractionGLMKernelSources(props);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const append = (
    suffix: string,
    bindings: WGSLKernelBinding[],
    declarations: string,
    body: string,
    invocationCount = 1,
    gateSlot?: number
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${suffix}`,
        operation: OPERATION,
        bindings,
        declarations: source.shape + declarations,
        body,
        invocationCount,
        workgroupSize: ROW_WORKGROUP_SIZE,
        ...(gateSlot === undefined ? {} : gate.getGate(gateSlot))
      })
    );
  };

  // Field is the fastest-moving workgroup index. Every lane in a tile participates in
  // the shared fixed-order tree, with a neutral value for lanes beyond the input range.
  const appendReduction = (
    name: string,
    fieldCount: number,
    partials: GraphDataView<'float32'>[],
    leafBindings: WGSLKernelBinding[],
    leafDeclarations: string,
    leafFunction: string,
    operation: 'sum' | 'max',
    gateStart?: number,
    neutralValue = '0.0'
  ) => {
    for (const [level, size] of sizes.entries()) {
      const leaf = level === 0;
      const inputSize = leaf ? pairCount : sizes[level - 1];
      const bindings = leaf ? [...leafBindings] : [bind('previous', partials[level - 1], 'read')];
      bindings.push(bind('nextPartials', partials[level], 'read_write'));
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-${name}-${level}`,
          operation: OPERATION,
          bindings,
          declarations: SEGMENT_PARTIAL_SUMS_WGSL + (leaf ? leafDeclarations : ''),
          body: /* wgsl */ `
  if (workgroupIndex >= INVOCATION_COUNT / ${SEGMENT_WORKGROUP_SIZE}u) { return; }
  let field = workgroupIndex % ${fieldCount}u;
  let tile = workgroupIndex / ${fieldCount}u;
  let row = tile * ${SEGMENT_WORKGROUP_SIZE}u + localInvocationIndex;
  var partialSum = ${neutralValue};
  if (row < ${inputSize}u) {
    partialSum = ${leaf ? `${leafFunction}(row, field)` : `previous[previousOffset + row * ${fieldCount}u + field]`};
  }
  ${getSegmentTreeSumWGSL(operation)}
  if (localInvocationIndex == 0u) {
    nextPartials[nextPartialsOffset + workgroupIndex] = partialSums[0];
  }
`,
          invocationCount: getReductionInvocationCount(size, fieldCount),
          workgroupSize: SEGMENT_WORKGROUP_SIZE,
          guardIndex: false,
          ...(gateStart === undefined ? {} : gate.getGate(gateStart + level))
        })
      );
    }
  };

  appendReduction(
    'initial-reduce',
    INITIAL_FIELD_COUNT,
    initialPartials,
    [flows, ...pairState, ...design],
    source.shape + source.pairState + source.design + source.initialContribution,
    'getInitialContribution',
    'sum'
  );
  if (offsetPartials) {
    appendReduction(
      'offset-extrema',
      offsetFieldCount,
      offsetPartials,
      [...pairState, ...design],
      source.shape + source.pairState + source.design + source.offsetExtentContribution,
      'getOffsetExtentContribution',
      'max',
      undefined,
      getWGSLFloatLiteral(-SPATIAL_INTERACTION_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN)
    );
  }
  // contract-allow: single-invocation initializes at most 9 coefficient slots.
  append(
    'initialize',
    [
      bind('totals', initialTotals, 'read'),
      parameters,
      fitWrite,
      gate.binding,
      ...(offsetPartials
        ? [bind('offsetExtrema', offsetPartials[offsetPartials.length - 1], 'read')]
        : [])
    ],
    '',
    `${source.initialize}
  if (valid) { ${gate.armWGSL} } else { ${gate.disarmWGSL} }`
  );

  const appendInformation = (name: string, gated: boolean) => {
    append(
      `${name}-rows`,
      [
        flows,
        ...pairState,
        ...design,
        fitRead,
        bind('rowStatistics', rows, 'read_write'),
        ...(props.family === 'negative-binomial' ? [parameters] : [])
      ],
      source.pairState + source.design + source.linearPredictor,
      source.mapRows,
      pairCount,
      gated ? 0 : undefined
    );
    appendReduction(
      `${name}-information`,
      informationFieldCount,
      informationPartials,
      [rowRead, ...design],
      source.shape + source.design + source.informationContribution,
      'getInformationContribution',
      'sum',
      gated ? informationGateStart : undefined
    );
  };

  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const name = `iteration-${iteration}`;
    appendInformation(name, true);
    // contract-allow: single-invocation the equilibration and solve use at most 9 rows and columns.
    append(
      `${name}-solve`,
      [fitWrite, bind('totals', informationTotals, 'read')],
      source.factorInformation,
      source.solve,
      1,
      1
    );
    appendReduction(
      `${name}-step`,
      STEP_FIELD_COUNT,
      stepPartials,
      [fitRead, rowRead, ...design],
      source.shape + source.design + source.linearPredictor + source.stepContribution,
      'getStepContribution',
      'max',
      stepGateStart
    );
    // The gate-writing dispatch cannot itself use the same buffer as an indirect argument.
    // contract-allow: single-invocation advances at most 9 coefficients.
    append(
      `${name}-advance`,
      [fitWrite, parameters, bind('totals', stepTotals, 'read'), gate.binding],
      '',
      `
  if (fitState[fitStateOffset + FIT_VALIDITY] == 0.0 ||
      fitState[fitStateOffset + CONVERGED] != 0.0) { ${gate.disarmWGSL} return; }
  ${source.advance}
  if (fitState[fitStateOffset + FIT_VALIDITY] == 0.0 ||
      fitState[fitStateOffset + CONVERGED] != 0.0) { ${gate.disarmWGSL} }`
    );
  }

  appendInformation('final', false);
  // contract-allow: single-invocation factors at most 9 columns and solves 9 unit vectors.
  append(
    'finalize',
    [
      fitWrite,
      bind('totals', informationTotals, 'read'),
      bind('coefficients', output.coefficients, 'read_write'),
      bind('standardErrors', output.coefficientStandardErrors, 'read_write')
    ],
    source.factorInformation,
    source.finalize
  );
  append(
    'predict',
    [
      flows,
      ...pairState,
      ...design,
      fitRead,
      bind('predictions', output.predictions, 'read_write')
    ],
    source.pairState + source.design + source.linearPredictor,
    source.predict,
    pairCount
  );
  append(
    'status',
    [
      fitRead,
      bind('validity', output.validity, 'read_write'),
      bind('validCount', output.status.validCount, 'read_write'),
      bind('invalidCount', output.status.invalidCount, 'read_write'),
      bind('iterationCount', output.status.iterationCount, 'read_write'),
      bind('convergedFlag', output.status.converged, 'read_write'),
      bind('iterationLimitReached', output.status.iterationLimitReached, 'read_write')
    ],
    '',
    source.publishStatus
  );
  return nodes;
}

function bind(
  name: string,
  view: GraphDataView<'float32' | 'uint32'>,
  access: WGSLKernelBinding['access']
): WGSLKernelBinding {
  return {name, view, access, type: view.format === 'float32' ? 'f32' : 'u32'};
}
