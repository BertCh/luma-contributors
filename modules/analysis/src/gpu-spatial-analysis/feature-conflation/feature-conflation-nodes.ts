// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getConflationCandidateNodes} from './feature-conflation-candidates';
import {
  CONFLATION_GROUP_MEMBERSHIP_WGSL,
  getConflationComponentNodes
} from './feature-conflation-components';
import {
  CONFLATION_PARAMETER_CHECK_WGSL,
  CONFLATION_PARAMETERS_WGSL,
  FEATURE_CONFLATION_ID
} from './feature-conflation-parameters';
import {
  CONFLATION_PREPARE_WGSL,
  CONFLATION_SCORE_WGSL,
  EDGE_WORDS,
  FEATURE_HEADER_WORDS
} from './feature-conflation-kernels';
import {
  GPU_FEATURE_CONFLATION_CHANGE,
  type GPUFeatureConflationStatus
} from './feature-conflation-types';
import type {GPUFeatureConflation} from './gpu-feature-conflation';

const WORK_STATE_WGSL = /* wgsl */ `
const PARAMETERS_VALID: u32 = 0u;
const INVALID_COUNT: u32 = 1u;
const UNRESOLVED_COUNT: u32 = 2u;
const LABELS_UNRESOLVED: u32 = 3u;
`;
const WORK_STATE_LENGTH = 4;

const CHANGE_CODES_WGSL = Object.entries(GPU_FEATURE_CONFLATION_CHANGE)
  .map(([name, value]) => `const ${name.toUpperCase()}: u32 = ${value}u;`)
  .join('\n');

function read(name: string, view: GraphDataView, type: 'u32' | 'f32' = 'u32'): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}
function write(
  name: string,
  view: GraphDataView,
  type: 'u32' | 'f32' | 'atomic<u32>' = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

export function getFeatureConflationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUFeatureConflation,
  leafCapacity: number,
  featureStride: number,
  componentActivity?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const {
    id,
    props,
    leftCount,
    rightCount,
    maximumVerticesPerFeature,
    maximumIterations,
    candidateCapacity
  } = contributor;
  const {output} = props;
  const featureCount = leftCount + rightCount;
  const scratchRows = Math.max(1, featureCount);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const add = (
    variant: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) =>
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${variant}`,
        operation: FEATURE_CONFLATION_ID,
        variant,
        ...options
      })
    );
  const workState = words('work-state', WORK_STATE_LENGTH);
  const requiredCount = words('required-count', 1);
  const candidatePairs = createTransientView(graph, `${id}-pairs`, 'uint32x2', candidateCapacity);
  const parameters = read('parameters', props.parameters, 'f32');
  const hasCandidates = leftCount > 0 && rightCount > 0;
  const leftOffsets = words('left-pair-offsets', Math.max(leftCount, 1));
  const iterationCount = words('iteration-count', 1);

  add('initialize', {
    bindings: [
      parameters,
      write('workState', workState),
      write('requiredCount', requiredCount),
      write('iterationCount', iterationCount)
    ],
    invocationCount: 1,
    declarations: CONFLATION_PARAMETERS_WGSL + '\n' + WORK_STATE_WGSL + IS_FINITE_BITS_WGSL,
    body: `let valid = ${CONFLATION_PARAMETER_CHECK_WGSL};
  workState[workStateOffset + PARAMETERS_VALID] = u32(valid);
  workState[workStateOffset + INVALID_COUNT] = 0u;
  workState[workStateOffset + UNRESOLVED_COUNT] = 0u;
  workState[workStateOffset + LABELS_UNRESOLVED] = 0u;
  requiredCount[requiredCountOffset] = 0u;
  iterationCount[iterationCountOffset] = 0u;`
  });

  const featureConstants = `const FEATURE_HEADER: u32 = ${FEATURE_HEADER_WORDS}u;
const FEATURE_STRIDE: u32 = ${featureStride}u;
const EDGE_WORDS: u32 = ${EDGE_WORDS}u;`;
  const prepare = (side: 'left' | 'right', count: number) => {
    const {positions, featureOffsets, polygonOffsets, ringOffsets} = props[side];
    const prepared = createTransientView(
      graph,
      `${id}-${side}-prepared`,
      'float32',
      Math.max(1, count) * featureStride
    );
    const minima = createTransientView(
      graph,
      `${id}-${side}-minima`,
      'float32x2',
      Math.max(1, count)
    );
    const maxima = createTransientView(
      graph,
      `${id}-${side}-maxima`,
      'float32x2',
      Math.max(1, count)
    );
    if (count > 0) {
      add(`prepare-${side}`, {
        invocationCount: count,
        bindings: [
          read('positions', positions, 'f32'),
          read('featureOffsets', featureOffsets),
          read('polygonOffsets', polygonOffsets),
          read('ringOffsets', ringOffsets),
          write('prepared', prepared, 'f32'),
          write('minima', minima, 'f32'),
          write('maxima', maxima, 'f32'),
          write('workState', workState, 'atomic<u32>')
        ],
        declarations: `${featureConstants}
const POSITION_COUNT: u32 = ${positions.length}u;
const POLYGON_OFFSET_COUNT: u32 = ${polygonOffsets.length}u;
const RING_OFFSET_COUNT: u32 = ${ringOffsets.length}u;
const MAXIMUM_VERTICES: u32 = ${maximumVerticesPerFeature}u;
const MAXIMUM_RINGS: u32 = ${Math.floor(maximumVerticesPerFeature / 3)}u;
${WORK_STATE_WGSL}
${CONFLATION_PREPARE_WGSL}`,
        body: `if (!prepareFeature(index)) { atomicAdd(&workState[workStateOffset + INVALID_COUNT], 1u); }`
      });
    }
    return {prepared, minima, maxima};
  };
  const left = prepare('left', leftCount);
  const right = prepare('right', rightCount);

  if (hasCandidates) {
    nodes.push(
      ...getConflationCandidateNodes(graph, {
        id,
        left,
        right,
        leafCapacity,
        searchDistance: graph.createDataView(props.parameters.buffer, {
          format: 'float32',
          byteOffset: props.parameters.byteOffset,
          length: 1
        }),
        leftOffsets,
        candidatePairs,
        requiredCount
      })
    );
  }

  const candidates = [read('candidatePairs', candidatePairs), read('requiredCount', requiredCount)];
  const pairBase = `const LEFT_COUNT: u32 = ${leftCount}u;
const PAIR_CAPACITY: u32 = ${candidateCapacity}u;
const NO_ROW: u32 = 0xffffffffu;`;
  const guardPair = 'if (index >= requiredCount[requiredCountOffset]) { return; }';
  const readRows = `let leftRow = candidatePairs[candidatePairsOffset + index * 2u];
  let rightRow = candidatePairs[candidatePairsOffset + index * 2u + 1u];`;
  const readEndpoints = `${guardPair}
  ${readRows}
  let rightNode = LEFT_COUNT + rightRow;`;
  add('pair-rows', {
    bindings: [
      ...candidates,
      write('leftRows', output.leftRows),
      write('rightRows', output.rightRows)
    ],
    invocationCount: candidateCapacity,
    body: `${guardPair}
  ${readRows}
  leftRows[leftRowsOffset + index] = leftRow;
  rightRows[rightRowsOffset + index] = rightRow;`
  });

  add('score', {
    bindings: [
      ...candidates,
      read('leftPrepared', left.prepared, 'f32'),
      read('rightPrepared', right.prepared, 'f32'),
      parameters,
      write('scores', output.scores, 'f32'),
      write('distances', output.distances, 'f32'),
      write('workState', workState, 'atomic<u32>')
    ],
    invocationCount: candidateCapacity,
    declarations: `${featureConstants}
${WORK_STATE_WGSL}
${CONFLATION_PARAMETERS_WGSL}
${CONFLATION_SCORE_WGSL}
fn publishPair(row: u32, similarity: vec3f, separation: vec4f) {
  let scoreAddress = scoresOffset + row * 3u;
  let distanceAddress = distancesOffset + row * 4u;
  scores[scoreAddress] = similarity.x;
  scores[scoreAddress + 1u] = similarity.y;
  scores[scoreAddress + 2u] = similarity.z;
  distances[distanceAddress] = separation.x;
  distances[distanceAddress + 1u] = separation.y;
  distances[distanceAddress + 2u] = separation.z;
  distances[distanceAddress + 3u] = separation.w;
}
fn publishUnresolved(row: u32) {
  let nan = bitcast<f32>(0x7fc00000u | (row & 0u));
  publishPair(row, vec3f(nan), vec4f(nan));
  atomicAdd(&workState[workStateOffset + UNRESOLVED_COUNT], 1u);
}`,
    body: `${guardPair}
  ${readRows}
  if (atomicLoad(&workState[workStateOffset + PARAMETERS_VALID]) == 0u) {
    publishUnresolved(index);
    return;
  }
  let leftRecord = leftPreparedOffset + leftRow * FEATURE_STRIDE;
  let rightRecord = rightPreparedOffset + rightRow * FEATURE_STRIDE;
  let leftCenter = leftCentroid(leftRecord);
  let rightCenter = rightCentroid(rightRecord);
  let commonArea = intersectionArea(leftRecord, rightRecord);
  if (commonArea < 0.0) { publishUnresolved(index); return; }
  let leftArea = leftPrepared[leftRecord + 1u];
  let rightArea = rightPrepared[rightRecord + 1u];
  let intersectionOverUnion = commonArea / (max(leftArea, rightArea) + (min(leftArea, rightArea) - commonArea));
  let areaRatio = min(leftArea, rightArea) / max(leftArea, rightArea);
  let centroidDelta = centroidDifference(rightCenter, leftCenter);
  let centroidDistance = convertPlanarDistanceValue(getPlanarDistanceVectorLength(
    getPlanarDistanceVector(centroidDelta, vec2f(0.0))));
  let boundary = boundaryDistance(leftRecord, rightRecord, leftCenter, rightCenter);
  let angleDelta = abs(leftPrepared[leftRecord + 6u] - rightPrepared[rightRecord + 6u]);
  let angle = select(0.0, 0.5 * clamp(min(angleDelta, 6.283185307179586 - angleDelta), 0.0, 3.141592653589793),
    leftPrepared[leftRecord + 7u] > 0.0 && rightPrepared[rightRecord + 7u] > 0.0);
  if (!isFiniteFloat(intersectionOverUnion) || !isFiniteFloat(areaRatio) || !isFiniteFloat(boundary.x) ||
      !isFiniteFloat(boundary.y) || !isFiniteFloat(centroidDistance) || !isFiniteFloat(angle)) {
    publishUnresolved(index);
    return;
  }
  let scale = distanceScale();
  let score = clamp(0.35 * intersectionOverUnion + 0.20 * (1.0 - min(boundary.x, scale) / scale) +
    0.20 * (1.0 - min(centroidDistance, scale) / scale) +
    0.10 * (1.0 - angle / 1.5707963267948966) + 0.15 * areaRatio, 0.0, 1.0);
  publishPair(index, vec3f(intersectionOverUnion, areaRatio, score), vec4f(boundary.x, centroidDistance, angle, boundary.y));`
  });

  const bestScore = words('best-score', scratchRows);
  const bestPair = words('best-pair', scratchRows);
  const labels = words('labels', scratchRows);
  const sizes = words('component-sizes', scratchRows * 2);
  const matches = words('matches', scratchRows * 2);
  add('initialize-features', {
    bindings: [
      write('bestScore', bestScore),
      write('bestPair', bestPair),
      write('labels', labels),
      write('sizes', sizes),
      write('matches', matches)
    ],
    invocationCount: scratchRows,
    declarations: pairBase,
    body: `bestScore[bestScoreOffset + index] = 0u;
  bestPair[bestPairOffset + index] = NO_ROW;
  labels[labelsOffset + index] = index;
  sizes[sizesOffset + index * 2u] = 0u;
  sizes[sizesOffset + index * 2u + 1u] = 0u;
  matches[matchesOffset + index * 2u] = NO_ROW;
  matches[matchesOffset + index * 2u + 1u] = NO_ROW;`
  });

  const readScores = read('scores', output.scores, 'f32');
  const decisions = pairBase + '\n' + CONFLATION_PARAMETERS_WGSL + IS_FINITE_BITS_WGSL;
  const matchEligibility = `let score = scores[scoresOffset + index * 3u + 2u];
  let scoreKey = bitcast<u32>(score);
  if (!isFiniteBits(score) || score < minimumMatchScore()) { return; }`;
  add('maximum-score', {
    bindings: [...candidates, parameters, readScores, write('bestScore', bestScore, 'atomic<u32>')],
    invocationCount: candidateCapacity,
    declarations: decisions,
    body: `${readEndpoints}
  ${matchEligibility}
  atomicMax(&bestScore[bestScoreOffset + leftRow], scoreKey);
  atomicMax(&bestScore[bestScoreOffset + rightNode], scoreKey);`
  });
  add('best-pair', {
    bindings: [
      ...candidates,
      parameters,
      readScores,
      read('bestScore', bestScore),
      write('bestPair', bestPair, 'atomic<u32>')
    ],
    invocationCount: candidateCapacity,
    declarations: decisions,
    body: `${readEndpoints}
  ${matchEligibility}
  // A lower pair index implies a lower opposite row at either endpoint.
  if (scoreKey == bestScore[bestScoreOffset + leftRow]) {
    atomicMin(&bestPair[bestPairOffset + leftRow], index);
  }
  if (scoreKey == bestScore[bestScoreOffset + rightNode]) {
    atomicMin(&bestPair[bestPairOffset + rightNode], index);
  }`
  });
  add('mutual-best', {
    bindings: [
      ...candidates,
      parameters,
      readScores,
      read('distances', output.distances, 'f32'),
      read('bestPair', bestPair),
      write('matches', matches)
    ],
    invocationCount: candidateCapacity,
    declarations: decisions + '\n' + CHANGE_CODES_WGSL,
    body: `${readEndpoints}
  if (bestPair[bestPairOffset + leftRow] != index || bestPair[bestPairOffset + rightNode] != index) { return; }
  let scoreAddress = scoresOffset + index * 3u;
  let distanceAddress = distancesOffset + index * 4u;
  var changeClass = RESHAPED;
  if (scores[scoreAddress] >= minimumUnchangedIoU() && distances[distanceAddress] <= unchangedDistance()) {
    changeClass = UNCHANGED;
  } else if (distances[distanceAddress + 1u] > unchangedDistance() &&
      distances[distanceAddress + 3u] <= maximumMovedShapeDistance() &&
      scores[scoreAddress + 1u] >= minimumMovedAreaRatio() &&
      distances[distanceAddress + 2u] <= maximumMovedOrientationDifference()) {
    changeClass = MOVED;
  }
  matches[matchesOffset + leftRow * 2u] = rightRow;
  matches[matchesOffset + leftRow * 2u + 1u] = changeClass;
  matches[matchesOffset + rightNode * 2u] = leftRow;
  matches[matchesOffset + rightNode * 2u + 1u] = changeClass;`
  });

  if (hasCandidates && maximumIterations > 0) {
    nodes.push(
      ...getConflationComponentNodes(graph, {
        id,
        leftOffsets,
        candidatePairs,
        requiredCount,
        parameters: props.parameters,
        scores: output.scores,
        labels,
        iterationCount,
        maximumIterations,
        componentActivity
      })
    );
  }
  const labelBindings = [...candidates, parameters, readScores, read('labels', labels)];
  add('check-components', {
    bindings: [...labelBindings, write('workState', workState, 'atomic<u32>')],
    invocationCount: candidateCapacity,
    declarations: pairBase + '\n' + CONFLATION_GROUP_MEMBERSHIP_WGSL + WORK_STATE_WGSL,
    body: `${readEndpoints}
  let intersectionOverUnion = scores[scoresOffset + index * 3u];
  if (isConflationGroupEdge(intersectionOverUnion) && labels[labelsOffset + leftRow] != labels[labelsOffset + rightNode]) {
    atomicOr(&workState[workStateOffset + LABELS_UNRESOLVED], 1u);
  }`
  });

  if (featureCount > 0) {
    add('component-sizes', {
      bindings: [read('labels', labels), write('sizes', sizes, 'atomic<u32>')],
      invocationCount: featureCount,
      declarations: pairBase,
      body: `let label = labels[labelsOffset + index];
  let side = u32(index >= LEFT_COUNT);
  atomicAdd(&sizes[sizesOffset + label * 2u + side], 1u);`
    });
  }

  for (const side of ['left', 'right'] as const) {
    const count = side === 'left' ? leftCount : rightCount;
    if (count === 0) continue;
    const rowBase = side === 'left' ? 0 : leftCount;
    const featureOutput = output[side];
    const rows = words(`${side}-feature-results`, count * 4);
    add(`classify-${side}`, {
      bindings: [
        read('workState', workState),
        read('requiredCount', requiredCount),
        read('prepared', (side === 'left' ? left : right).prepared, 'f32'),
        read('labels', labels),
        read('sizes', sizes),
        read('matches', matches),
        write('rows', rows)
      ],
      invocationCount: count,
      declarations: `${pairBase}
${featureConstants}
${WORK_STATE_WGSL}
${CHANGE_CODES_WGSL}`,
      body: `let row = ${rowBase}u + index;
  let rowAddress = rowsOffset + index * 4u;
  let usable = requiredCount[requiredCountOffset] <= PAIR_CAPACITY &&
    workState[workStateOffset + PARAMETERS_VALID] == 1u &&
    workState[workStateOffset + UNRESOLVED_COUNT] == 0u &&
    prepared[preparedOffset + index * FEATURE_STRIDE] > 0.0;
  var matchRow = NO_ROW;
  var component = NO_ROW;
  var changeClass = NO_ROW;
  if (usable) {
    matchRow = matches[matchesOffset + row * 2u];
    let label = labels[labelsOffset + row];
    let leftMembers = sizes[sizesOffset + label * 2u];
    let rightMembers = sizes[sizesOffset + label * 2u + 1u];
    changeClass = select(${side === 'left' ? 'REMOVED' : 'ADDED'}, matches[matchesOffset + row * 2u + 1u], matchRow != NO_ROW);
    if (leftMembers > 0u && rightMembers > 0u) {
      component = label;
      if (leftMembers == 1u && rightMembers > 1u) { changeClass = SPLIT; }
      if (leftMembers > 1u && rightMembers == 1u) { changeClass = MERGED; }
      if (leftMembers > 1u && rightMembers > 1u) { changeClass = RESHAPED; }
    }
  }
  rows[rowAddress] = matchRow;
  rows[rowAddress + 1u] = component;
  rows[rowAddress + 2u] = changeClass;
  rows[rowAddress + 3u] = u32(usable);`
    });
    add(`publish-${side}`, {
      bindings: [
        read('rows', rows),
        write('matchRows', featureOutput.matchRows),
        write('componentRows', featureOutput.componentRows),
        write('changeClasses', featureOutput.changeClasses),
        write('validity', featureOutput.validity)
      ],
      invocationCount: count,
      body: `let rowAddress = rowsOffset + index * 4u;
  matchRows[matchRowsOffset + index] = rows[rowAddress];
  componentRows[componentRowsOffset + index] = rows[rowAddress + 1u];
  changeClasses[changeClassesOffset + index] = rows[rowAddress + 2u];
  validity[validityOffset + index] = rows[rowAddress + 3u];`
    });
  }

  const statusGroups = [
    {
      count: 'min(required, PAIR_CAPACITY)',
      requiredCount: 'required',
      overflow: 'u32(required > PAIR_CAPACITY)',
      invalidCount: 'workState[workStateOffset + INVALID_COUNT]',
      unresolvedCount: 'workState[workStateOffset + UNRESOLVED_COUNT]'
    },
    {
      complete: `u32(required <= PAIR_CAPACITY && convergedValue &&
        workState[workStateOffset + PARAMETERS_VALID] == 1u &&
        workState[workStateOffset + INVALID_COUNT] == 0u &&
        workState[workStateOffset + UNRESOLVED_COUNT] == 0u)`,
      approximation: '1u',
      iterationCount: 'iterationCount[iterationCountOffset]',
      converged: 'u32(convergedValue)',
      iterationLimitReached: 'u32(!convergedValue)'
    }
  ] satisfies ReadonlyArray<Partial<Record<keyof GPUFeatureConflationStatus, string>>>;
  for (const [group, expressions] of statusGroups.entries()) {
    const entries = Object.entries(expressions) as [keyof GPUFeatureConflationStatus, string][];
    add(`status-${group}`, {
      bindings: [
        read('requiredIn', requiredCount),
        read('workState', workState),
        read('iterationCount', iterationCount),
        ...entries.map(([key]) => write(`out_${key}`, output.status[key]))
      ],
      invocationCount: 1,
      declarations: pairBase + '\n' + WORK_STATE_WGSL,
      body: `let required = requiredIn[requiredInOffset];
  let convergedValue = workState[workStateOffset + LABELS_UNRESOLVED] == 0u;
  ${entries.map(([key, expression]) => `out_${key}[out_${key}Offset] = ${expression};`).join('\n  ')}`
    });
  }
  return nodes;
}
