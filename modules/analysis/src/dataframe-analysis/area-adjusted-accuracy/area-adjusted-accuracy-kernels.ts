// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_ROW_COUNT} from '../classification-agreement/index';
import {
  AREA_ACCURACY_EVIDENCE_COMPONENT_COUNT,
  AREA_ACCURACY_STRATUM_STATE_COMPONENT_COUNT,
  AREA_ACCURACY_SURVEY_STATE_COMPONENT_COUNT,
  AREA_ACCURACY_WORKGROUP_SIZE,
  GPU_AREA_ADJUSTED_ACCURACY_MAXIMUM_AREA,
  GPU_AREA_ADJUSTED_ACCURACY_MINIMUM_POSITIVE_AREA,
  GPU_AREA_ADJUSTED_ACCURACY_VALIDITY
} from './area-adjusted-accuracy-parameters';
import type {
  GPUAreaAdjustedAccuracyOutput,
  GPUAreaAdjustedAccuracyStratum
} from './gpu-area-adjusted-accuracy';

const OPERATION = 'GPUAreaAdjustedAccuracy';

export function createAreaAdjustedAccuracyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  classCount: number,
  strata: readonly GPUAreaAdjustedAccuracyStratum[],
  mappedAreas: GraphDataView<'float32'>,
  output: Readonly<GPUAreaAdjustedAccuracyOutput>
): GPUCommandNode<Parameters>[] {
  const stratumCount = strata.length;
  const matrixSize = classCount ** 2;
  const createScratch = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  const stratumCells = createScratch('stratum-cells', 'uint32', stratumCount * matrixSize);
  // Rows reference classes 0..K-1, then the diagonal count at K, for each stratum.
  const rowTotals = createScratch('row-totals', 'uint32', stratumCount * (classCount + 1));
  // Words per stratum: upstream loss flag, upstream valid count (0xffffffff if omitted).
  const inputEvidence = createScratch(
    'input-evidence',
    'uint32',
    stratumCount * AREA_ACCURACY_EVIDENCE_COMPONENT_COUNT
  );
  // Words per stratum: checked count, local unusable flag, upstream loss flag.
  const stratumState = createScratch(
    'stratum-state',
    'uint32',
    stratumCount * AREA_ACCURACY_STRATUM_STATE_COMPONENT_COUNT
  );
  // Total area, unusable stratum count, upstream loss flag, validity bits.
  const surveyState = createScratch(
    'survey-state',
    'float32',
    AREA_ACCURACY_SURVEY_STATE_COMPONENT_COUNT
  );
  const shape = /* wgsl */ `
const CLASS_COUNT: u32 = ${classCount}u;
const MATRIX_SIZE: u32 = ${matrixSize}u;
const ROW_STRIDE: u32 = ${classCount + 1}u;
const STRATUM_COUNT: u32 = ${stratumCount}u;
const EVIDENCE_STRIDE: u32 = ${AREA_ACCURACY_EVIDENCE_COMPONENT_COUNT}u;
const STRATUM_STATE_STRIDE: u32 = ${AREA_ACCURACY_STRATUM_STATE_COMPONENT_COUNT}u;
const MAXIMUM_SAMPLE_COUNT: u32 = ${GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_ROW_COUNT}u;
const INVALID_COUNT: u32 = ${GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_ROW_COUNT + 1}u;
const UNSUPPLIED_COUNT: u32 = 0xffffffffu;
const POINT_ESTIMATES: u32 = ${GPU_AREA_ADJUSTED_ACCURACY_VALIDITY.pointEstimates}u;
const UNCERTAINTY: u32 = ${GPU_AREA_ADJUSTED_ACCURACY_VALIDITY.uncertainty}u;
`;
  const workgroupSize = AREA_ACCURACY_WORKGROUP_SIZE;
  const nodes = strata.map((stratum, stratumIndex) => {
    const {confusionMatrix, status} = stratum;
    const complete = status?.complete;
    const invalidCount = status?.invalidCount;
    const validCount = status?.validCount;
    const floatCounts = confusionMatrix.format === 'float32';
    const countReader = floatCounts
      ? /* wgsl */ `
  let word = bitcast<u32>(inputCounts[inputCountsOffset + position]);
  if ((word & 0x7fffffffu) == 0u) { return 0u; }
  // This rejects negatives, fractions below one (including subnormals), infinity and NaN.
  if (word < bitcast<u32>(1.0f) || word > bitcast<u32>(f32(MAXIMUM_SAMPLE_COUNT))) {
    return INVALID_COUNT;
  }
  let countValue = bitcast<f32>(word);
  if (countValue != floor(countValue)) { return INVALID_COUNT; }
  return u32(countValue);
`
      : /* wgsl */ `
  return min(inputCounts[inputCountsOffset + position], INVALID_COUNT);
`;
    return createWGSLKernelNode(graph, {
      id: `${id}-ingest-${stratumIndex}`,
      operation: OPERATION,
      workgroupSize,
      invocationCount: classCount + 1,
      constants: {STRATUM_INDEX: stratumIndex},
      bindings: [
        getWGSLKernelBinding('inputCounts', confusionMatrix),
        getWGSLKernelBinding('stratumCells', stratumCells, 'read_write'),
        getWGSLKernelBinding('rowTotals', rowTotals, 'read_write'),
        getWGSLKernelBinding('inputEvidence', inputEvidence, 'read_write'),
        ...(complete ? [getWGSLKernelBinding('inputComplete', complete)] : []),
        ...(invalidCount ? [getWGSLKernelBinding('inputInvalidCount', invalidCount)] : []),
        ...(validCount ? [getWGSLKernelBinding('inputValidCount', validCount)] : [])
      ],
      declarations: /* wgsl */ `${shape}
override STRATUM_INDEX: u32;
fn readCount(position: u32) -> u32 {
  ${countReader}
}
`,
      body: /* wgsl */ `
  let diagonal = index == CLASS_COUNT;
  let matrixBase = stratumCellsOffset + STRATUM_INDEX * MATRIX_SIZE;
  var total = 0u;
  for (var mappedClass = 0u; mappedClass < CLASS_COUNT; mappedClass++) {
    let referenceClass = select(index, mappedClass, diagonal);
    let position = referenceClass * CLASS_COUNT + mappedClass;
    let countValue = readCount(position);
    if (!diagonal) { stratumCells[matrixBase + position] = countValue; }
    // Each cell is already capped at INVALID_COUNT. Saturate before the total is reused.
    total = min(total + countValue, INVALID_COUNT);
  }
  rowTotals[rowTotalsOffset + STRATUM_INDEX * ROW_STRIDE + index] = total;
  if (index == 0u) {
    let evidenceBase = inputEvidenceOffset + STRATUM_INDEX * EVIDENCE_STRIDE;
    let sourceIncomplete = ${complete ? 'inputComplete[inputCompleteOffset] != 1u' : 'false'} ||
      ${invalidCount ? 'inputInvalidCount[inputInvalidCountOffset] != 0u' : 'false'};
    inputEvidence[evidenceBase] = u32(sourceIncomplete);
    inputEvidence[evidenceBase + 1u] = ${
      validCount ? 'min(inputValidCount[inputValidCountOffset], INVALID_COUNT)' : 'UNSUPPLIED_COUNT'
    };
  }
`
    });
  });

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-check-strata`,
      operation: OPERATION,
      workgroupSize,
      invocationCount: stratumCount,
      bindings: [
        getWGSLKernelBinding('rowTotals', rowTotals),
        getWGSLKernelBinding('inputEvidence', inputEvidence),
        getWGSLKernelBinding('mappedAreas', mappedAreas),
        getWGSLKernelBinding('stratumState', stratumState, 'read_write')
      ],
      declarations: /* wgsl */ `${shape}
const MINIMUM_POSITIVE_AREA: f32 = ${getWGSLFloatLiteral(GPU_AREA_ADJUSTED_ACCURACY_MINIMUM_POSITIVE_AREA)};
const MAXIMUM_AREA: f32 = ${getWGSLFloatLiteral(GPU_AREA_ADJUSTED_ACCURACY_MAXIMUM_AREA)};
`,
      body: /* wgsl */ `
  let rowBase = rowTotalsOffset + index * ROW_STRIDE;
  var sampleCount = 0u;
  for (var referenceClass = 0u; referenceClass < CLASS_COUNT; referenceClass++) {
    sampleCount = min(sampleCount + rowTotals[rowBase + referenceClass], INVALID_COUNT);
  }
  let areaWord = bitcast<u32>(mappedAreas[mappedAreasOffset + index]);
  let zeroArea = (areaWord & 0x7fffffffu) == 0u;
  let admissibleArea = zeroArea ||
    (areaWord >= bitcast<u32>(MINIMUM_POSITIVE_AREA) && areaWord <= bitcast<u32>(MAXIMUM_AREA));
  let evidenceBase = inputEvidenceOffset + index * EVIDENCE_STRIDE;
  let sourceIncomplete = inputEvidence[evidenceBase];
  let declaredCount = inputEvidence[evidenceBase + 1u];
  let usable = sampleCount <= MAXIMUM_SAMPLE_COUNT && admissibleArea &&
    (zeroArea == (sampleCount == 0u)) && sourceIncomplete == 0u &&
    (declaredCount == UNSUPPLIED_COUNT || declaredCount == sampleCount);
  let stateBase = stratumStateOffset + index * STRATUM_STATE_STRIDE;
  stratumState[stateBase] = sampleCount;
  stratumState[stateBase + 1u] = u32(!usable);
  stratumState[stateBase + 2u] = sourceIncomplete;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-summarize-design`,
      operation: OPERATION,
      workgroupSize,
      // contract-allow: single-invocation — at most 64 checked stratum records (GPU_AREA_ADJUSTED_ACCURACY_MAXIMUM_STRATUM_COUNT).
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('stratumState', stratumState),
        getWGSLKernelBinding('mappedAreas', mappedAreas),
        getWGSLKernelBinding('surveyState', surveyState, 'read_write')
      ],
      declarations: shape + COMPENSATED_SUM_WGSL,
      body: /* wgsl */ `
  var areaSum = vec2<f32>(0.0);
  var invalidCount = 0u;
  var anySourceIncomplete = 0u;
  var hasSingleton = false;
  for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
    let stateBase = stratumStateOffset + stratum * STRATUM_STATE_STRIDE;
    let sampleCount = stratumState[stateBase];
    let unusable = stratumState[stateBase + 1u];
    invalidCount += unusable;
    anySourceIncomplete |= stratumState[stateBase + 2u];
    if (unusable == 0u && sampleCount > 0u) {
      addCompensated(&areaSum, mappedAreas[mappedAreasOffset + stratum]);
      hasSingleton = hasSingleton || sampleCount == 1u;
    }
  }
  let totalArea = getCompensated(areaSum);
  let usable = invalidCount == 0u && totalArea > 0.0;
  let validityBits = select(0u, POINT_ESTIMATES, usable) |
    select(0u, UNCERTAINTY, usable && !hasSingleton);
  surveyState[surveyStateOffset] = totalArea;
  surveyState[surveyStateOffset + 1u] = f32(invalidCount);
  surveyState[surveyStateOffset + 2u] = f32(anySourceIncomplete);
  surveyState[surveyStateOffset + 3u] = f32(validityBits);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-area-proportions`,
      operation: OPERATION,
      workgroupSize,
      invocationCount: matrixSize,
      bindings: [
        getWGSLKernelBinding('stratumCells', stratumCells),
        getWGSLKernelBinding('stratumState', stratumState),
        getWGSLKernelBinding('surveyState', surveyState),
        getWGSLKernelBinding('mappedAreas', mappedAreas),
        getWGSLKernelBinding('areaProportions', output.areaProportions, 'read_write')
      ],
      declarations: shape + GET_NAN_WGSL + COMPENSATED_SUM_WGSL,
      body: /* wgsl */ `
  let destination = areaProportionsOffset + index;
  if ((u32(surveyState[surveyStateOffset + 3u]) & POINT_ESTIMATES) == 0u) {
    areaProportions[destination] = getNaN();
    return;
  }
  var cellArea = vec2<f32>(0.0);
  for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
    let sampleCount = stratumState[stratumStateOffset + stratum * STRATUM_STATE_STRIDE];
    if (sampleCount > 0u) {
      let cell = stratumCells[stratumCellsOffset + stratum * MATRIX_SIZE + index];
      let area = mappedAreas[mappedAreasOffset + stratum];
      addCompensated(&cellArea, area * (f32(cell) / f32(sampleCount)));
    }
  }
  areaProportions[destination] = getCompensated(cellArea) / surveyState[surveyStateOffset];
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-estimates`,
      operation: OPERATION,
      workgroupSize,
      invocationCount: classCount + 1,
      bindings: [
        getWGSLKernelBinding('rowTotals', rowTotals),
        getWGSLKernelBinding('stratumState', stratumState),
        getWGSLKernelBinding('surveyState', surveyState),
        getWGSLKernelBinding('mappedAreas', mappedAreas),
        getWGSLKernelBinding('classProportions', output.classProportions, 'read_write'),
        getWGSLKernelBinding('classAreas', output.classAreas, 'read_write'),
        getWGSLKernelBinding('overallAccuracy', output.overallAccuracy, 'read_write')
      ],
      declarations: /* wgsl */ `${shape}${GET_NAN_WGSL}${COMPENSATED_SUM_WGSL}
fn makeEstimate(estimate: f32, standardError: f32, uncertainty: bool) -> vec4<f32> {
  if (!uncertainty) { return vec4<f32>(estimate, getNaN(), getNaN(), getNaN()); }
  let halfWidth = 1.96f * standardError;
  return vec4<f32>(estimate, standardError, estimate - halfWidth, estimate + halfWidth);
}
`,
      body: /* wgsl */ `
  let validityBits = u32(surveyState[surveyStateOffset + 3u]);
  let pointsAvailable = (validityBits & POINT_ESTIMATES) != 0u;
  let uncertainty = (validityBits & UNCERTAINTY) != 0u;
  let totalArea = surveyState[surveyStateOffset];
  var estimatedArea = getNaN();
  var areaStandardError = 0.0f;
  var proportion = getNaN();
  var proportionStandardError = 0.0f;
  if (pointsAvailable) {
    var areaSum = vec2<f32>(0.0);
    for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
      let sampleCount = stratumState[stratumStateOffset + stratum * STRATUM_STATE_STRIDE];
      if (sampleCount == 0u) { continue; }
      let countValue = rowTotals[rowTotalsOffset + stratum * ROW_STRIDE + index];
      let area = mappedAreas[mappedAreasOffset + stratum];
      let fraction = f32(countValue) / f32(sampleCount);
      addCompensated(&areaSum, area * fraction);
      if (uncertainty) {
        // Complement in integer space, preserving a small disagreement near the count cap.
        let complement = f32(sampleCount - countValue) / f32(sampleCount);
        let contribution = area * sqrt(fraction * complement / f32(sampleCount - 1u));
        // Combine independent stratum standard errors in quadrature without squaring raw areas.
        let larger = max(areaStandardError, contribution);
        if (larger > 0.0) {
          let ratio = min(areaStandardError, contribution) / larger;
          areaStandardError = larger * sqrt(1.0 + ratio * ratio);
        }
      }
    }
    estimatedArea = getCompensated(areaSum);
    proportion = estimatedArea / totalArea;
    proportionStandardError = areaStandardError / totalArea;
  }
  let proportionResult = makeEstimate(proportion, proportionStandardError, uncertainty);
  if (index == CLASS_COUNT) {
    ${writeEstimate('overallAccuracy', 'overallAccuracyOffset', 'proportionResult')}
  } else {
    let areaResult = makeEstimate(estimatedArea, areaStandardError, uncertainty);
    ${writeEstimate('classProportions', 'classProportionsOffset + 4u * index', 'proportionResult')}
    ${writeEstimate('classAreas', 'classAreasOffset + 4u * index', 'areaResult')}
  }
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      workgroupSize,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('surveyState', surveyState),
        getWGSLKernelBinding('validity', output.validity, 'read_write'),
        getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
        getWGSLKernelBinding('invalidCount', output.status.invalidCount, 'read_write'),
        getWGSLKernelBinding('inputIncomplete', output.status.inputIncomplete, 'read_write'),
        getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
      ],
      declarations: shape,
      body: /* wgsl */ `
  let validityBits = u32(surveyState[surveyStateOffset + 3u]);
  let uncertaintyAvailable = u32((validityBits & UNCERTAINTY) != 0u);
  validity[validityOffset] = validityBits;
  complete[completeOffset] = uncertaintyAvailable;
  invalidCount[invalidCountOffset] = u32(surveyState[surveyStateOffset + 1u]);
  inputIncomplete[inputIncompleteOffset] = u32(surveyState[surveyStateOffset + 2u]);
  approximation[approximationOffset] = uncertaintyAvailable;
`
    })
  );
  return nodes;
}

/** The shared binding helper exposes vector views as arrays of scalar words. */
function writeEstimate(binding: string, offset: string, value: string): string {
  return ['x', 'y', 'z', 'w']
    .map((component, index) => `${binding}[${offset} + ${index}u] = ${value}.${component};`)
    .join('\n    ');
}
