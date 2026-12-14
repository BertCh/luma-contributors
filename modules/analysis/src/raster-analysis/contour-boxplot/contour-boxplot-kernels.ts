// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUMatMul} from '@luma.gl/graph/gpu-primitives';
import {fp64arithmetic} from '@luma.gl/shaders';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  GET_NAN_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  CONTOUR_BOXPLOT_EPSILON_WORD,
  CONTOUR_BOXPLOT_ISOVALUE_WORD,
  CONTOUR_BOXPLOT_MISSING_MEMBER,
  CONTOUR_BOXPLOT_UNOBSERVED_WGSL
} from './contour-boxplot-parameters';
import {getContourBoxplotTopologyNodes} from './contour-boxplot-topology';
import type {GPUContourBoxplotProps} from './gpu-contour-boxplot';

const OPERATION = 'GPUContourBoxplot';
const MEMBER_THRESHOLD_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_ORDERED_KEY_WGSL}
${CONTOUR_BOXPLOT_UNOBSERVED_WGSL}

fn contourSampleKey(value: f32) -> u32 {
  let key = getOrderedKey(value);
  // Canonicalize negative zero to the key of positive zero.
  return select(key, 0x80000000u, key == 0x7fffffffu);
}
`;
const WITHIN_EPSILON_WGSL = /* wgsl */ `
${UINT64_WGSL}

fn withinEpsilon(mismatch: u32, area: u32, epsilonBits: u32) -> bool {
  if (mismatch == 0u) {
    return true;
  }
  if (epsilonBits > 0x3f800000u) {
    return false;
  }
  let shift = 150u - (epsilonBits >> 23u);
  // At the 65,536-cell cap, the smallest positive fraction is 2^-16.
  // Shift >= 40 covers zero, subnormals and normals strictly below that fraction.
  if (shift >= 40u) {
    return false;
  }
  let significand = (epsilonBits & 0x7fffffu) | 0x800000u;
  // The left side needs at most 56 bits and the right side at most 40.
  let scaledMismatch = shiftLeftUint64(vec2u(0u, mismatch), shift);
  let scaledArea = multiplyUint32Wide(area, significand);
  return isLessUint64(scaledMismatch, scaledArea);
}
`;

export function getContourBoxplotShape(memberCount: number, cellCount: number) {
  const pairCount = (memberCount * (memberCount - 1)) / 2;
  const pairRows = 1 + 2 * pairCount;
  const memberColumns = 1 + memberCount;
  return {
    pairCount,
    pairRows,
    memberColumns,
    pairIndicatorLength: pairRows * cellCount,
    memberIndicatorLength: cellCount * memberColumns
  };
}

export function getContourBoxplotNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUContourBoxplotProps,
  cellCount: number,
  shape: ReturnType<typeof getContourBoxplotShape>
): GPUCommandNode<Parameters>[] {
  const {members, parameters, output} = props;
  const memberCount = members.length;
  const {pairCount, pairRows, memberColumns} = shape;
  const membership = createTransientView(graph, `${id}-membership`, 'uint32', cellCount);
  const pairIndicators = createTransientView(
    graph,
    `${id}-pair-indicators`,
    'float32',
    shape.pairIndicatorLength
  );
  const memberIndicators = createTransientView(
    graph,
    `${id}-member-indicators`,
    'float32',
    shape.memberIndicatorLength
  );
  const overlaps = createTransientView(
    graph,
    `${id}-overlaps`,
    'float32',
    pairRows * memberColumns
  );
  const acceptedPairs = createTransientView(
    graph,
    `${id}-accepted-pairs`,
    'float32',
    memberCount * pairCount
  );
  const ones = createTransientView(graph, `${id}-pair-ones`, 'float32', pairCount);
  const depthCounts = createTransientView(graph, `${id}-depth-counts`, 'float32', memberCount);
  const rankedMembers = createTransientView(graph, `${id}-ranked-members`, 'uint32', memberCount);
  const selections = createTransientView(graph, `${id}-selections`, 'uint32', 3);
  const pairMembers: string[] = [];
  for (let second = 1; second < memberCount; second++) {
    for (let first = 0; first < second; first++) {
      pairMembers.push(`vec2u(${first}u, ${second}u)`);
    }
  }
  const pairDeclarations = `
const PAIR_MEMBERS = array<vec2u, ${pairCount}>(${pairMembers.join(', ')});
`;

  const nodes: GPUCommandNode<Parameters>[] = members.map((member, memberIndex) => {
    const {validity, noDataValue} = member;
    const scale = Math.fround(member.scale ?? 1);
    const offset = Math.fround(member.offset ?? 0);
    const identityCalibration = scale === 1 && offset === 0;
    const noDataCheck =
      noDataValue === undefined || Number.isNaN(noDataValue)
        ? ''
        : ` && contourSampleKey(rawValue) != contourSampleKey(${getWGSLFloatLiteral(noDataValue)})`;
    const calibration = identityCalibration
      ? 'let calibrated = rawValue;'
      : `let product = twoProd(rawValue, ${getWGSLFloatLiteral(scale)});
    let calibrated = sum_fp64(product, vec2f(${getWGSLFloatLiteral(offset)}, 0.0)).x;`;
    return createWGSLKernelNode(graph, {
      id: `${id}-threshold-${memberIndex}`,
      operation: OPERATION,
      variant: 'member-threshold',
      bindings: [
        getWGSLKernelBinding('values', member.storage.values),
        getWGSLKernelBinding('settings', parameters),
        getWGSLKernelBinding('membership', membership, 'read_write'),
        ...(validity ? [getWGSLKernelBinding('inputValidity', validity)] : [])
      ],
      invocationCount: cellCount,
      declarations: MEMBER_THRESHOLD_WGSL,
      modules: identityCalibration ? undefined : [fp64arithmetic],
      body: `let isovalue = settings[settingsOffset + ${CONTOUR_BOXPLOT_ISOVALUE_WORD}u];
  let epsilonBits = bitcast<u32>(settings[settingsOffset + ${CONTOUR_BOXPLOT_EPSILON_WORD}u]);
  let rawValue = values[valuesOffset + index];
  let epsilonValid = epsilonBits <= 0x3f800000u || epsilonBits == 0x80000000u;
  var bits = UNOBSERVED;
  if (isFiniteValue(isovalue) && epsilonValid &&
      isFiniteValue(rawValue)${noDataCheck}${validity ? ' && inputValidity[inputValidityOffset + index] != 0u' : ''}) {
    ${calibration}
    if (${identityCalibration ? 'true' : 'isFiniteValue(product.x) && isFiniteValue(calibrated)'}) {
      bits = select(0u, 1u << ${memberIndex}u, contourSampleKey(calibrated) > contourSampleKey(isovalue));
    }
  }
  membership[membershipOffset + index] = ${memberIndex === 0 ? 'bits' : 'membership[membershipOffset + index] | bits'};`
    });
  });

  // Left rows are [common domain, intersection(pair 0), outside(pair 0), ...].
  // Right columns are [common domain, region(member 0), region(member 1), ...].
  // The product's entries are exact binary dot products under the grid cell cap.
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-pair-indicators`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('membership', membership),
        getWGSLKernelBinding('pairIndicators', pairIndicators, 'read_write')
      ],
      invocationCount: shape.pairIndicatorLength,
      declarations: `${CONTOUR_BOXPLOT_UNOBSERVED_WGSL}${pairDeclarations}`,
      body: `let rasterCell = index % ${cellCount}u;
  let bandRow = index / ${cellCount}u;
  let bits = membership[membershipOffset + rasterCell];
  var present = (bits & UNOBSERVED) == 0u;
  if (present && bandRow > 0u) {
    let pair = PAIR_MEMBERS[(bandRow - 1u) / 2u];
    let pairMask = (1u << pair.x) | (1u << pair.y);
    let observedBits = bits & pairMask;
    present = select(observedBits == 0u, observedBits == pairMask, bandRow % 2u == 1u);
  }
  pairIndicators[pairIndicatorsOffset + index] = select(0.0, 1.0, present);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-member-indicators`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('membership', membership),
        getWGSLKernelBinding('memberIndicators', memberIndicators, 'read_write')
      ],
      invocationCount: shape.memberIndicatorLength,
      declarations: CONTOUR_BOXPLOT_UNOBSERVED_WGSL,
      body: `let bits = membership[membershipOffset + index / ${memberColumns}u];
  let column = index % ${memberColumns}u;
  // Column zero is common support, so no member bit is needed for it.
  let memberBit = 1u << (max(column, 1u) - 1u);
  let present = (bits & UNOBSERVED) == 0u && (column == 0u || (bits & memberBit) != 0u);
  memberIndicators[memberIndicatorsOffset + index] = select(0.0, 1.0, present);`
    }),
    ...new GPUMatMul({
      id: `${id}-count-overlaps`,
      left: pairIndicators,
      right: memberIndicators,
      output: overlaps,
      m: pairRows,
      k: cellCount,
      n: memberColumns
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-compare-with-pairs`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('overlaps', overlaps),
        getWGSLKernelBinding('settings', parameters),
        getWGSLKernelBinding('acceptedPairs', acceptedPairs, 'read_write')
      ],
      invocationCount: memberCount * pairCount,
      declarations: `${pairDeclarations}${WITHIN_EPSILON_WGSL}`,
      body: `let member = index / ${pairCount}u;
  let pairIndex = index % ${pairCount}u;
  let pair = PAIR_MEMBERS[pairIndex];
  var included = false;
  if (member != pair.x && member != pair.y) {
    let epsilonBits = bitcast<u32>(settings[settingsOffset + ${CONTOUR_BOXPLOT_EPSILON_WORD}u]);
    let memberColumn = member + 1u;
    let intersectionRow = overlapsOffset + (1u + 2u * pairIndex) * ${memberColumns}u;
    let outsideRow = intersectionRow + ${memberColumns}u;
    let intersectionArea = overlaps[intersectionRow];
    let memberArea = overlaps[overlapsOffset + memberColumn];
    let missedIntersection = intersectionArea - overlaps[intersectionRow + memberColumn];
    let outsideUnion = overlaps[outsideRow + memberColumn];
    included = withinEpsilon(u32(missedIntersection), u32(intersectionArea), epsilonBits) &&
      withinEpsilon(u32(outsideUnion), u32(memberArea), epsilonBits);
  }
  acceptedPairs[acceptedPairsOffset + index] = select(0.0, 1.0, included);`
    }),
    createFillNode(graph, {
      id: `${id}-fill-pair-ones`,
      operation: OPERATION,
      view: ones,
      type: 'f32',
      value: '1.0'
    }),
    ...new GPUMatMul({
      id: `${id}-count-accepted-pairs`,
      left: acceptedPairs,
      right: ones,
      output: depthCounts,
      m: memberCount,
      k: pairCount,
      n: 1
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-rank-members`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('overlaps', overlaps),
        getWGSLKernelBinding('depthCounts', depthCounts),
        getWGSLKernelBinding('depth', output.depth, 'read_write'),
        getWGSLKernelBinding('rank', output.rank, 'read_write'),
        getWGSLKernelBinding('outliers', output.outliers, 'read_write'),
        getWGSLKernelBinding('rankedMembers', rankedMembers, 'read_write')
      ],
      invocationCount: memberCount,
      declarations: GET_NAN_WGSL,
      body: `let hasDomain = overlaps[overlapsOffset] > 0.0;
  let score = depthCounts[depthCountsOffset + index];
  var memberRank = 0u;
  // A bounded dense ranking over at most 16 members, using integer-exact scores.
  for (var other = 0u; other < ${memberCount}u; other++) {
    let otherScore = depthCounts[depthCountsOffset + other];
    memberRank += u32(otherScore > score || (otherScore == score && other < index));
  }
  rankedMembers[rankedMembersOffset + memberRank] = index;
  depth[depthOffset + index] = select(getNaN(),
    score / ${((memberCount - 1) * (memberCount - 2)) / 2}.0, hasDomain);
  rank[rankOffset + index] = select(${CONTOUR_BOXPLOT_MISSING_MEMBER}u, memberRank, hasDomain);
  outliers[outliersOffset + index] = u32(hasDomain && score == 0.0);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-select-members`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('overlaps', overlaps),
        getWGSLKernelBinding('depthCounts', depthCounts),
        getWGSLKernelBinding('rankedMembers', rankedMembers),
        getWGSLKernelBinding('selections', selections, 'read_write'),
        getWGSLKernelBinding('medianMember', output.medianMember, 'read_write')
      ],
      // contract-allow: single-invocation selection visits the ranked members, bounded by MAXIMUM_CONTOUR_BOXPLOT_MEMBERS = 16.
      invocationCount: 1,
      body: `let deepest = rankedMembers[rankedMembersOffset];
  let hasDomain = overlaps[overlapsOffset] > 0.0;
  var retained = 0u;
  for (var memberRank = 0u; memberRank < ${memberCount}u; memberRank++) {
    let member = rankedMembers[rankedMembersOffset + memberRank];
    if (hasDomain && depthCounts[depthCountsOffset + member] > 0.0) {
      retained |= 1u << member;
    }
  }
  let centralCount = (countOneBits(retained) + 1u) / 2u;
  var central = 0u;
  for (var memberRank = 0u; memberRank < centralCount; memberRank++) {
    central |= 1u << rankedMembers[rankedMembersOffset + memberRank];
  }
  selections[selectionsOffset] = select(0u, 1u << deepest, hasDomain);
  selections[selectionsOffset + 1u] = central;
  selections[selectionsOffset + 2u] = retained;
  medianMember[medianMemberOffset] = select(${CONTOUR_BOXPLOT_MISSING_MEMBER}u, deepest, hasDomain);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-rasters`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('membership', membership),
        getWGSLKernelBinding('selections', selections),
        getWGSLKernelBinding('median', output.median, 'read_write'),
        getWGSLKernelBinding('centralLower', output.centralLower, 'read_write'),
        getWGSLKernelBinding('centralUpper', output.centralUpper, 'read_write'),
        getWGSLKernelBinding('nonOutlierLower', output.nonOutlierLower, 'read_write'),
        getWGSLKernelBinding('nonOutlierUpper', output.nonOutlierUpper, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      invocationCount: cellCount,
      declarations: CONTOUR_BOXPLOT_UNOBSERVED_WGSL,
      body: `let bits = membership[membershipOffset + index];
  let observed = (bits & UNOBSERVED) == 0u;
  let central = selections[selectionsOffset + 1u];
  let retained = selections[selectionsOffset + 2u];
  median[medianOffset + index] = u32(observed && (bits & selections[selectionsOffset]) != 0u);
  centralLower[centralLowerOffset + index] = u32(observed && central != 0u && (bits & central) == central);
  centralUpper[centralUpperOffset + index] = u32(observed && (bits & central) != 0u);
  nonOutlierLower[nonOutlierLowerOffset + index] = u32(observed && retained != 0u && (bits & retained) == retained);
  nonOutlierUpper[nonOutlierUpperOffset + index] = u32(observed && (bits & retained) != 0u);
  validity[validityOffset + index] = u32(observed);`
    }),
    ...getContourBoxplotTopologyNodes(graph, id, OPERATION, props, cellCount, membership, overlaps)
  );
  return nodes;
}
