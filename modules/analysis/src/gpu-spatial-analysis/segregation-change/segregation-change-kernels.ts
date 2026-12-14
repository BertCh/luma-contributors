// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {PERMUTATION_RANDOM_WGSL} from '../../analysis-core/kernels/permutation-random';
import {getPermutationShuffleWGSL} from '../../analysis-core/kernels/permutation-shuffle';
import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSegregation} from '../segregation/gpu-segregation';
import {getGPUSegregationLayout} from '../segregation/segregation-layout';
import {GPU_SEGREGATION_PARAMETER_LENGTH} from '../segregation/segregation-parameters';
import type {GPUSegregationChange} from './gpu-segregation-change';
import {createPersonAllocationNodes} from './person-allocation-kernels';

const OPERATION = 'GPUSegregationChange';
const FINITE_OR_MISSING_WGSL = GET_NAN_WGSL + IS_FINITE_VALUE_WGSL;
const FINITE_DIFFERENCE_WGSL = `
fn getFiniteDifference(firstValue: f32, lastValue: f32) -> f32 {
  if (!isFiniteValue(firstValue) || !isFiniteValue(lastValue)) {
    return getNaN();
  }
  return lastValue - firstValue;
}`;
const OBSERVED_CHANGE_WGSL = `
fn getObservedChange(valueIndex: u32) -> f32 {
  return getFiniteDifference(
    indices[indicesOffset + valueIndex],
    indices[indicesOffset + 3u * INVOCATION_COUNT + valueIndex]
  );
}`;
/** Cooperative lanes loading the shared Philox shuffle round keys for one workgroup. */
const SHUFFLE_WORKGROUP_SIZE = 128;

function writeBinding(name: string, view: GraphDataView) {
  return getWGSLKernelBinding(name, view, 'read_write');
}

/** Checks a bounded group row so overflow cannot turn its composition into valid all-zero shares. */
function getEnvironmentCheckWGSL(functionName: string, bindingName: string, groupCount: number) {
  return `
fn ${functionName}(valueIndex: u32) -> bool {
  let rowStart = ${bindingName}Offset + valueIndex - valueIndex % ${groupCount}u;
  var hasPositiveShare = false;
  for (var member = 0u; member < ${groupCount}u; member++) {
    let share = ${bindingName}[rowStart + member];
    if (!isFiniteValue(share) || share < 0.0 || share > 1.0) {
      return false;
    }
    hasPositiveShare = hasPositiveShare || share > 0.0;
  }
  return hasPositiveShare;
}`;
}

/**
 * Returns both randomized endpoints to the existing population-index pipeline, using one
 * invocation per destination unit. Float32 counts are only copied, including no-data.
 */
function createExchangeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  change: GPUSegregationChange,
  replicate: number,
  firstPopulation: GraphDataView<'float32'>,
  lastPopulation: GraphDataView<'float32'>,
  seed: GraphDataView<'uint32'> | undefined,
  swaps: GraphDataView<'uint32'> | undefined
): GPUCommandNode<Parameters> {
  const {id, props, unitCount} = change;
  const pooled = props.randomization?.model === 'pooled-row-permutation';
  const shuffleCode = pooled
    ? PERMUTATION_RANDOM_WGSL + getPermutationShuffleWGSL(PHILOX_PURPOSES.permutationShuffle.id)
    : swaps
      ? GET_NAN_WGSL
      : PHILOX_WGSL;
  const chooseSource = pooled
    ? `let pooledCount = 2u * UNIT_COUNT;
  loadSwapOrNotRounds(
    vec2<u32>(seed[seedOffset], 0u), REPLICATE, pooledCount,
    localInvocationIndex, ${SHUFFLE_WORKGROUP_SIZE}u
  );
  workgroupBarrier();
  if (index >= INVOCATION_COUNT) { return; }
  let firstSource = getSwapOrNotPermutationIndex(index, pooledCount);
  let lastSource = getSwapOrNotPermutationIndex(index + UNIT_COUNT, pooledCount);`
    : `let swap = ${
        swaps
          ? 'swaps[swapsOffset + REPLICATE * UNIT_COUNT + index]'
          : `philox4x32(vec4<u32>(index, REPLICATE, 0u, 0u),
    vec2<u32>(seed[seedOffset], ${PHILOX_PURPOSES.segregationPairedExchange.id}u)).x & 1u`
      };
  let firstSource = index + select(0u, UNIT_COUNT, swap == 1u);
  let lastSource = index + select(UNIT_COUNT, 0u, swap == 1u);`;
  return createWGSLKernelNode(graph, {
    id: `${id}-draw-${replicate}-exchange`,
    operation: OPERATION,
    variant: pooled ? 'pooled-row-permutation' : 'paired-support-label-exchange',
    bindings: [
      getWGSLKernelBinding('baseline', props.populations[0]),
      getWGSLKernelBinding('finalPopulation', props.populations[3]),
      ...(seed ? [getWGSLKernelBinding('seed', seed)] : []),
      ...(swaps ? [getWGSLKernelBinding('swaps', swaps)] : []),
      writeBinding('firstPopulation', firstPopulation),
      writeBinding('lastPopulation', lastPopulation)
    ],
    invocationCount: unitCount,
    ...(pooled ? {guardIndex: false, workgroupSize: SHUFFLE_WORKGROUP_SIZE} : {}),
    constants: {UNIT_COUNT: unitCount, GROUP_COUNT: props.groupCount, REPLICATE: replicate},
    declarations: `${shuffleCode}
override UNIT_COUNT: u32;
override GROUP_COUNT: u32;
override REPLICATE: u32;
fn getSourceCount(sourceRow: u32, member: u32) -> f32 {
  if (sourceRow < UNIT_COUNT) {
    return baseline[baselineOffset + sourceRow * GROUP_COUNT + member];
  }
  return finalPopulation[finalPopulationOffset + (sourceRow - UNIT_COUNT) * GROUP_COUNT + member];
}`,
    body: `${chooseSource}
  for (var member = 0u; member < GROUP_COUNT; member++) {
    let destination = index * GROUP_COUNT + member;
    ${
      swaps
        ? `if (swap > 1u) {
      firstPopulation[firstPopulationOffset + destination] = getNaN();
      lastPopulation[lastPopulationOffset + destination] = getNaN();
      continue;
    }`
        : ''
    }
    firstPopulation[firstPopulationOffset + destination] = getSourceCount(firstSource, member);
    lastPopulation[lastPopulationOffset + destination] = getSourceCount(lastSource, member);
  }`
  });
}

/**
 * Builds the four observed evaluations and a bounded pair of evaluations per draw.
 * Internal fixtures can drive specific allocation paths with a replacement random-word function.
 * @internal
 */
export function getSegregationChangeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  change: GPUSegregationChange,
  parameterValues: GraphDataView<'float32'> | Float32Array,
  personAllocationRandomWordWGSL?: string
): GPUCommandNode<Parameters>[] {
  const {id, props, scope, valueCount} = change;
  const {groupCount, scales, spatialForm, populations, output, randomization} = props;
  const runtime = createSpatialStatisticsParameterNodes(graph, `${id}-parameters`, parameterValues);
  const nodes = [...runtime.nodes];
  const layout = getGPUSegregationLayout(groupCount);
  const globalValueCount = scales.length * layout.stride;
  const checkedParameters = createTransientView(
    graph,
    `${id}-checked-parameters`,
    'float32',
    GPU_SEGREGATION_PARAMETER_LENGTH
  );
  const parameterIssues = createTransientView(graph, `${id}-parameter-issues`, 'uint32', 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-validate-parameters`,
      operation: OPERATION,
      variant: 'validate-parameters',
      bindings: [
        getWGSLKernelBinding('parameters', runtime.parameters),
        writeBinding('checkedParameters', checkedParameters),
        writeBinding('parameterIssues', parameterIssues)
      ],
      invocationCount: 1,
      declarations: IS_FINITE_VALUE_WGSL,
      // Keep the child arithmetic in bounds even when the caller writes invalid runtime values.
      // Publication uses the issue bits to suppress only the columns that depend on them.
      body: `let selfWeight = parameters[parametersOffset];
  let aversion = parameters[parametersOffset + 1u];
  let validSelfWeight = isFiniteValue(selfWeight) && selfWeight >= 0.0;
  let validAversion = isFiniteValue(aversion) && aversion > 0.0 && aversion < 1.0;
  checkedParameters[checkedParametersOffset] = select(1.0, selfWeight, validSelfWeight);
  checkedParameters[checkedParametersOffset + 1u] = select(0.5, aversion, validAversion);
  parameterIssues[parameterIssuesOffset] = u32(!validSelfWeight) | (u32(!validAversion) << 1u);`
    })
  );
  const weightedScales = scales.reduce(
    (mask, weights, scaleIndex) => (weights ? mask | (1 << scaleIndex) : mask),
    0
  );
  const valuesPerScale = valueCount / scales.length;
  const parameterCheckWGSL = `
fn hasUsableParameters(valueIndex: u32) -> bool {
  let issues = parameterIssues[parameterIssuesOffset];
  let scale = valueIndex / ${valuesPerScale}u;
  let column = valueIndex % ${valuesPerScale}u;
  let weighted = ((${weightedScales}u >> scale) & 1u) != 0u;
  let usesSelfWeight = weighted${scope === 'global' && spatialForm !== 'smoothed-population' ? ` && column != ${layout.diversity}u` : ''};
  let usesAversion = ${scope === 'global' ? `column >= ${layout.atkinson}u && column < ${layout.atkinson + groupCount}u` : 'false'};
  return (!usesSelfWeight || (issues & 1u) == 0u) &&
    (!usesAversion || (issues & 2u) == 0u);
}`;
  const checkEnvironment = scope === 'localEnvironment';
  const createEvaluation = (label: string) => {
    const prefix = `${id}-${label}`;
    const indices = createTransientView(graph, `${prefix}-indices`, 'float32', globalValueCount);
    const invalidCount = createTransientView(graph, `${prefix}-invalid-count`, 'uint32', 1);
    if (scope === 'global') {
      return {values: indices, invalidCount, output: {indices, invalidUnitCount: invalidCount}};
    }
    const local = createTransientView(graph, `${prefix}-local`, 'float32', valueCount);
    return {
      values: local,
      invalidCount,
      output: {indices, invalidUnitCount: invalidCount, [scope]: local}
    };
  };
  const firstEvaluation = createEvaluation('first-evaluation');
  const evaluate = (
    label: string,
    groupCounts: GraphDataView<'float32'>,
    destination: ReturnType<typeof createEvaluation>
  ) => {
    const segregation = new GPUSegregation({
      id: `${id}-${label}`,
      groupCount,
      groupCounts,
      scales,
      spatialForm,
      parameters: checkedParameters,
      output: destination.output
    });
    nodes.push(...segregation.getCommandNodes(graph));
  };

  // Each publication reads the scratch before the next evaluation can overwrite it.
  for (const [scenario, population] of populations.entries()) {
    evaluate(`scenario-${scenario}`, population, firstEvaluation);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-scenario-${scenario}-publish`,
        operation: OPERATION,
        variant: 'publish-scenario',
        bindings: [
          getWGSLKernelBinding('values', firstEvaluation.values),
          getWGSLKernelBinding('invalidCount', firstEvaluation.invalidCount),
          getWGSLKernelBinding('parameterIssues', parameterIssues),
          writeBinding('indices', output.indices),
          writeBinding('validity', output.validity)
        ],
        invocationCount: valueCount,
        constants: {SCENARIO: scenario},
        declarations:
          FINITE_OR_MISSING_WGSL +
          parameterCheckWGSL +
          '\noverride SCENARIO: u32;' +
          (checkEnvironment
            ? getEnvironmentCheckWGSL('hasUsableShares', 'values', groupCount)
            : ''),
        body: `let value = values[valuesOffset + index];
  let valid = invalidCount[invalidCountOffset] == 0u && isFiniteValue(value) &&
    hasUsableParameters(index)${checkEnvironment ? ' && hasUsableShares(index)' : ''};
  let destination = SCENARIO * INVOCATION_COUNT + index;
  indices[indicesOffset + destination] = select(getNaN(), value, valid);
  validity[validityOffset + destination] = u32(valid);`
      })
    );
  }

  const complete = createTransientView(graph, `${id}-complete-rows`, 'uint32', valueCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-shapley`,
      operation: OPERATION,
      variant: 'shapley',
      bindings: [
        getWGSLKernelBinding('indices', output.indices),
        writeBinding('decomposition', output.decomposition),
        writeBinding('completeRows', complete)
      ],
      invocationCount: valueCount,
      declarations: FINITE_OR_MISSING_WGSL + FINITE_DIFFERENCE_WGSL + OBSERVED_CHANGE_WGSL,
      body: `let baseline = indices[indicesOffset + index];
  let compositionOnly = indices[indicesOffset + INVOCATION_COUNT + index];
  let spatialOnly = indices[indicesOffset + 2u * INVOCATION_COUNT + index];
  let finalValue = indices[indicesOffset + 3u * INVOCATION_COUNT + index];
  let change = getObservedChange(index);
  let validChange = isFiniteValue(change);
  var composition = getNaN();
  var spatial = getNaN();
  var residual = getNaN();
  var valid = false;
  if (validChange && isFiniteValue(compositionOnly) && isFiniteValue(spatialOnly)) {
    composition = 0.5 * ((compositionOnly - baseline) + (finalValue - spatialOnly));
    spatial = 0.5 * ((spatialOnly - baseline) + (finalValue - compositionOnly));
    residual = change - composition - spatial;
    valid = isFiniteValue(composition) && isFiniteValue(spatial) && isFiniteValue(residual);
  }
  let destination = decompositionOffset + 4u * index;
  decomposition[destination] = select(getNaN(), change, validChange);
  decomposition[destination + 1u] = select(getNaN(), composition, valid);
  decomposition[destination + 2u] = select(getNaN(), spatial, valid);
  decomposition[destination + 3u] = select(getNaN(), residual, valid);
  completeRows[completeRowsOffset + index] = u32(valid);`
    })
  );

  const inference = output.randomization;
  if (randomization && inference) {
    const {replicates, swaps, seed} = randomization;
    const randomSeed =
      seed === undefined
        ? undefined
        : createSpatialStatisticsParameterNodes(
            graph,
            `${id}-seed`,
            typeof seed === 'number' ? Uint32Array.of(seed) : seed
          );
    if (randomSeed) nodes.push(...randomSeed.nodes);
    const firstPopulation = createTransientView(
      graph,
      `${id}-first-draw-population`,
      'float32',
      populations[0].length
    );
    const lastPopulation = createTransientView(
      graph,
      `${id}-last-draw-population`,
      'float32',
      populations[0].length
    );
    const personAllocation =
      randomization.model === 'person-allocation' && randomSeed && inference.personAllocation
        ? createPersonAllocationNodes(
            graph,
            change,
            randomSeed.parameters,
            replicates,
            inference.personAllocation,
            personAllocationRandomWordWGSL
          )
        : undefined;
    if (personAllocation) nodes.push(personAllocation.prepare);
    const lastEvaluation = createEvaluation('last-evaluation');
    const counts = createTransientView(graph, `${id}-draw-counts`, 'uint32x2', valueCount);
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-draw-counts`,
        operation: OPERATION,
        view: counts,
        type: 'u32',
        value: '0u'
      })
    );
    for (let replicate = 0; replicate < replicates; replicate++) {
      nodes.push(
        personAllocation
          ? personAllocation.createDraw(replicate, firstPopulation, lastPopulation)
          : createExchangeNode(
              graph,
              change,
              replicate,
              firstPopulation,
              lastPopulation,
              randomSeed?.parameters,
              swaps
            )
      );
      evaluate(`draw-${replicate}-first`, firstPopulation, firstEvaluation);
      evaluate(`draw-${replicate}-last`, lastPopulation, lastEvaluation);
      // Dispatches serialize through this buffer; within a dispatch one lane owns each count pair.
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-draw-${replicate}-collect`,
          operation: OPERATION,
          variant: 'collect-draw',
          bindings: [
            getWGSLKernelBinding('firstValues', firstEvaluation.values),
            getWGSLKernelBinding('lastValues', lastEvaluation.values),
            getWGSLKernelBinding('firstInvalid', firstEvaluation.invalidCount),
            getWGSLKernelBinding('lastInvalid', lastEvaluation.invalidCount),
            getWGSLKernelBinding('parameterIssues', parameterIssues),
            getWGSLKernelBinding('indices', output.indices),
            writeBinding('distribution', inference.distribution),
            writeBinding('counts', counts)
          ],
          invocationCount: valueCount,
          constants: {REPLICATE: replicate},
          declarations:
            FINITE_OR_MISSING_WGSL +
            FINITE_DIFFERENCE_WGSL +
            OBSERVED_CHANGE_WGSL +
            parameterCheckWGSL +
            '\noverride REPLICATE: u32;' +
            (checkEnvironment
              ? getEnvironmentCheckWGSL('hasFirstShares', 'firstValues', groupCount) +
                getEnvironmentCheckWGSL('hasLastShares', 'lastValues', groupCount)
              : ''),
          body: `var difference = getNaN();
  if (firstInvalid[firstInvalidOffset] == 0u && lastInvalid[lastInvalidOffset] == 0u &&
      hasUsableParameters(index)${checkEnvironment ? ' && hasFirstShares(index) && hasLastShares(index)' : ''}) {
    difference = getFiniteDifference(firstValues[firstValuesOffset + index], lastValues[lastValuesOffset + index]);
  }
  let valid = isFiniteValue(difference);
  distribution[distributionOffset + REPLICATE * INVOCATION_COUNT + index] =
    select(getNaN(), difference, valid);
  let observed = getObservedChange(index);
  let extreme = valid && isFiniteValue(observed) && abs(difference) >= abs(observed);
  let destination = countsOffset + 2u * index;
  counts[destination] += u32(valid);
  counts[destination + 1u] += u32(extreme);`
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-inference`,
        operation: OPERATION,
        variant: 'publish-inference',
        bindings: [
          getWGSLKernelBinding('indices', output.indices),
          getWGSLKernelBinding('counts', counts),
          writeBinding('pValue', inference.pValue),
          writeBinding('validCount', inference.validCount),
          writeBinding('extremeCount', inference.extremeCount),
          writeBinding('completeRows', complete)
        ],
        invocationCount: valueCount,
        constants: {REPLICATES: replicates},
        declarations:
          FINITE_OR_MISSING_WGSL +
          FINITE_DIFFERENCE_WGSL +
          OBSERVED_CHANGE_WGSL +
          '\noverride REPLICATES: u32;',
        body: `let observed = getObservedChange(index);
  let valid = counts[countsOffset + 2u * index];
  let extreme = counts[countsOffset + 2u * index + 1u];
  let defined = isFiniteValue(observed) && valid == REPLICATES;
  pValue[pValueOffset + index] = select(getNaN(), f32(1u + extreme) / f32(1u + REPLICATES), defined);
  validCount[validCountOffset + index] = valid;
  extremeCount[extremeCountOffset + index] = extreme;
  completeRows[completeRowsOffset + index] &= u32(defined);`
      })
    );
  }
  nodes.push(
    ...new GPUReduction({
      id: `${id}-complete`,
      input: complete,
      output: output.status.complete,
      operation: 'min'
    }).getCommandNodes(graph)
  );
  if (output.status.approximation) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-approximation`,
        operation: OPERATION,
        view: output.status.approximation,
        type: 'u32',
        value: randomization ? '1u' : '0u'
      })
    );
  }
  return nodes;
}
