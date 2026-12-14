// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as bindView
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {FIND_LINE_WGSL} from '../../gpu-spatial-analysis/line-segmentize/line-segmentize-kernels';
import {TOBLER_TRANSITION_ENERGY_WGSL} from '../../raster-analysis/cost-distance/walking-model-wgsl';
import type {GPUTerrainEdgeCostsProps} from './gpu-terrain-edge-costs';
import {getTerrainProfileLegDeclarations, TERRAIN_HYPOT_WGSL} from './terrain-profile-nodes';

const OPERATION = 'GPUTerrainEdgeCosts';
const FINITE_OR_MISSING_WGSL = `${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}`;
const GUARDED_WALKING_TIME_WGSL = /* wgsl */ `
${TOBLER_TRANSITION_ENERGY_WGSL}
// Leave headroom below log(f32 max) for the log and exp implementations' rounding.
const MAXIMUM_LOG_SECONDS: f32 = 88.7227;
const MAXIMUM_DIRECT_PENALTY: f32 = 40.0;
const MAXIMUM_DIRECT_RUN: f32 = 1152921504606846976.0; // 2^60 metres

fn getGuardedWalkingSeconds(run: f32, grade: f32, limit: f32) -> f32 {
  // Even the smallest positive f32 run cannot yield a finite time above this grade.
  if (abs(grade) > 64.0) { return -1.0; }
  let penalty = getExponentialGradePenalty(grade, 3.5, -0.05);
  if (penalty <= MAXIMUM_DIRECT_PENALTY && run <= MAXIMUM_DIRECT_RUN) {
    // Up to 2^60 metres, the ordinary evaluation cannot overflow in this branch.
    let seconds = getToblerTransitionEnergy(run, grade);
    return select(-1.0, seconds, seconds <= limit);
  }
  // Use the existing Tobler log-space fallback before attempting a large exponential.
  if (bitcast<u32>(run) < 0x00800000u) { return -1.0; }
  let logSeconds = log(run) + (log(0.6) + penalty);
  if (logSeconds >= MAXIMUM_LOG_SECONDS) { return -1.0; }
  let seconds = exp(logSeconds);
  return select(-1.0, seconds, isFiniteValue(seconds) && seconds <= limit);
}

fn getWalkingLegLimit(legCount: u32) -> f32 {
  if (legCount <= 1u) { return 3.402823466e38; }
  // Pad the leg count to a power of two and allocate 2^127 seconds across those terms.
  // Even the reduction of all terms at the limit is representable, in any lane grouping.
  let power = 32u - countLeadingZeros(legCount - 1u);
  return ldexp(1.0, 127i - i32(power));
}`;

/** Derives the profile statistics from the emitted vertex prefix without a per-line shader loop. */
export function createTerrainEdgeCostNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTerrainEdgeCostsProps
): readonly GPUCommandNode<Parameters>[] {
  const {output} = props;
  const {status} = output;
  const vertexCapacity = output.positions.length;
  const partCount = output.lineOffsets.length - 1;
  // All scratch columns are scalar and no longer than a preflighted caller-owned column.
  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length = vertexCapacity
  ) => createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  const legRun = scratch('leg-run', 'float32');
  const legRise = scratch('leg-rise', 'float32');
  const legLength = scratch('leg-length', 'float32');
  const legAscent = scratch('leg-ascent', 'float32');
  const legDescent = scratch('leg-descent', 'float32');
  const legForwardCost = scratch('leg-forward-cost', 'float32');
  const legReverseCost = scratch('leg-reverse-cost', 'float32');
  const legGeometryFailure = scratch('leg-geometry-failure', 'uint32');
  const legForwardFailure = scratch('leg-forward-failure', 'uint32');
  const legReverseFailure = scratch('leg-reverse-failure', 'uint32');
  const geometryFailures = scratch('geometry-failures', 'uint32', partCount);
  const forwardFailures = scratch('forward-failures', 'uint32', partCount);
  const reverseFailures = scratch('reverse-failures', 'uint32', partCount);
  const unresolved = scratch('part-unresolved', 'uint32', partCount);
  const sumByPart = <Format extends 'float32' | 'uint32'>(
    name: string,
    input: GraphDataView<Format>,
    destination: GraphDataView<Format>
  ) =>
    new GPUSegmentedReduction<Format>({
      id: `${id}-sum-${name}`,
      input,
      segmentOffsets: output.lineOffsets,
      output: destination,
      operation: 'sum'
    }).getCommandNodes(graph);

  return [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-normalize-elevations`,
      operation: OPERATION,
      variant: 'normalize-elevations',
      bindings: [
        bindView('elevations', output.elevations, 'read_write'),
        bindView('validity', output.validity, 'read_write')
      ],
      invocationCount: vertexCapacity,
      declarations: FINITE_OR_MISSING_WGSL,
      // Interpolation of finite cells can still overflow; normalize that case like other gaps.
      body: `if (!isFiniteValue(elevations[elevationsOffset + index])) {
    elevations[elevationsOffset + index] = getNaN();
    validity[validityOffset + index] = 0u;
  }`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-measure-legs`,
      operation: OPERATION,
      variant: 'measure-legs',
      bindings: [
        bindView('positions', output.positions),
        bindView('elevations', output.elevations),
        bindView('validity', output.validity),
        bindView('lineOffsets', output.lineOffsets),
        bindView('overflow', status.overflow),
        bindView('legRun', legRun, 'read_write'),
        bindView('legRise', legRise, 'read_write'),
        bindView('segmentGrades', output.segmentGrades, 'read_write')
      ],
      invocationCount: vertexCapacity,
      declarations: `${getTerrainProfileLegDeclarations(props)}
${FINITE_OR_MISSING_WGSL}`,
      // A negative run marks a missing or unrepresentable leg. Publication gates the full sum
      // on the corresponding integer failure count so a readable prefix cannot mask a gap.
      body: `var run = -1.0;
  var rise = 0.0;
  var grade = getNaN();
  let part = findLine(index);
  if (part != NO_LINE && validity[validityOffset + index] != 0u) {
    let nextVertex = getNextProfileVertex(index, part);
    if (nextVertex == NO_LINE) {
      run = 0.0;
    } else if (validity[validityOffset + nextVertex] != 0u) {
      let delta = loadPosition(nextVertex) - loadPosition(index);
      let elevationChange = elevations[elevationsOffset + nextVertex] - elevations[elevationsOffset + index];
      if (isFiniteValue(delta.x) && isFiniteValue(delta.y) && isFiniteValue(elevationChange)) {
        let groundLength = getTerrainLegLength(delta.x, delta.y);
        if (isFiniteValue(groundLength)) {
          if (groundLength > 0.0) {
            let legGrade = elevationChange / groundLength;
            if (isFiniteValue(legGrade)) {
              run = groundLength;
              rise = elevationChange;
              grade = legGrade;
            }
          } else if (elevationChange == 0.0) {
            run = 0.0;
            grade = 0.0;
          }
        }
      }
    }
  }
  legRun[legRunOffset + index] = run;
  legRise[legRiseOffset + index] = rise;
  segmentGrades[segmentGradesOffset + index] = grade;`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-geometry-columns`,
      operation: OPERATION,
      variant: 'geometry-columns',
      bindings: [
        bindView('legRun', legRun),
        bindView('legRise', legRise),
        bindView('legLength', legLength, 'read_write'),
        bindView('legAscent', legAscent, 'read_write'),
        bindView('legDescent', legDescent, 'read_write'),
        bindView('legGeometryFailure', legGeometryFailure, 'read_write')
      ],
      invocationCount: vertexCapacity,
      declarations: `${IS_FINITE_VALUE_WGSL}
${TERRAIN_HYPOT_WGSL}`,
      body: `let run = legRun[legRunOffset + index];
  let rise = legRise[legRiseOffset + index];
  let chord = getTerrainLegLength(max(run, 0.0), rise);
  let valid = run >= 0.0 && isFiniteValue(chord);
  legLength[legLengthOffset + index] = select(0.0, chord, valid);
  legAscent[legAscentOffset + index] = max(rise, 0.0);
  legDescent[legDescentOffset + index] = max(-rise, 0.0);
  legGeometryFailure[legGeometryFailureOffset + index] = select(1u, 0u, valid);`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-walking-columns`,
      operation: OPERATION,
      variant: 'walking-columns',
      bindings: [
        bindView('legRun', legRun),
        bindView('segmentGrades', output.segmentGrades),
        bindView('lineOffsets', output.lineOffsets),
        bindView('legForwardCost', legForwardCost, 'read_write'),
        bindView('legReverseCost', legReverseCost, 'read_write'),
        bindView('legForwardFailure', legForwardFailure, 'read_write'),
        bindView('legReverseFailure', legReverseFailure, 'read_write')
      ],
      invocationCount: vertexCapacity,
      declarations: `const LINE_COUNT: u32 = ${partCount}u;
const CLOSED_LINES: bool = ${props.closedLines === true};
${FIND_LINE_WGSL}
${IS_FINITE_VALUE_WGSL}
${GUARDED_WALKING_TIME_WGSL}`,
      body: `let run = legRun[legRunOffset + index];
  var forwardSeconds = 0.0;
  var reverseSeconds = 0.0;
  if (run > 0.0) {
    let part = findLine(index);
    let vertexCount = lineOffsets[lineOffsetsOffset + part + 1u] - lineOffsets[lineOffsetsOffset + part];
    let legCount = select(vertexCount - 1u, vertexCount, CLOSED_LINES);
    let limit = getWalkingLegLimit(legCount);
    let grade = segmentGrades[segmentGradesOffset + index];
    forwardSeconds = getGuardedWalkingSeconds(run, grade, limit);
    reverseSeconds = getGuardedWalkingSeconds(run, -grade, limit);
  }
  legForwardCost[legForwardCostOffset + index] = max(0.0, forwardSeconds);
  legReverseCost[legReverseCostOffset + index] = max(0.0, reverseSeconds);
  legForwardFailure[legForwardFailureOffset + index] = select(0u, 1u, forwardSeconds < 0.0);
  legReverseFailure[legReverseFailureOffset + index] = select(0u, 1u, reverseSeconds < 0.0);`
    }),
    ...sumByPart('run', legRun, output.horizontalLength),
    ...sumByPart('length', legLength, output.length3D),
    ...sumByPart('ascent', legAscent, output.ascent),
    ...sumByPart('descent', legDescent, output.descent),
    ...sumByPart('forward-cost', legForwardCost, output.forwardCosts),
    ...sumByPart('reverse-cost', legReverseCost, output.reverseCosts),
    ...sumByPart('geometry-failures', legGeometryFailure, geometryFailures),
    ...sumByPart('forward-failures', legForwardFailure, forwardFailures),
    ...sumByPart('reverse-failures', legReverseFailure, reverseFailures),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-geometry`,
      operation: OPERATION,
      variant: 'publish-geometry',
      bindings: [
        bindView('lineOffsets', output.lineOffsets),
        bindView('overflow', status.overflow),
        bindView('geometryFailures', geometryFailures),
        bindView('horizontalLength', output.horizontalLength, 'read_write'),
        bindView('length3D', output.length3D, 'read_write'),
        bindView('ascent', output.ascent, 'read_write'),
        bindView('descent', output.descent, 'read_write'),
        bindView('lineValidity', output.lineValidity, 'read_write')
      ],
      invocationCount: partCount,
      declarations: `const VERTEX_CAPACITY: u32 = ${vertexCapacity}u;
${FINITE_OR_MISSING_WGSL}`,
      body: `let first = lineOffsets[lineOffsetsOffset + index];
  let end = lineOffsets[lineOffsetsOffset + index + 1u];
  let valid = first < end && (end < VERTEX_CAPACITY || overflow[overflowOffset] == 0u) &&
    geometryFailures[geometryFailuresOffset + index] == 0u &&
    isFiniteValue(horizontalLength[horizontalLengthOffset + index]) &&
    isFiniteValue(length3D[length3DOffset + index]) &&
    isFiniteValue(ascent[ascentOffset + index]) && isFiniteValue(descent[descentOffset + index]);
  lineValidity[lineValidityOffset + index] = select(0u, 1u, valid);
  if (!valid) {
    horizontalLength[horizontalLengthOffset + index] = getNaN();
    length3D[length3DOffset + index] = getNaN();
    ascent[ascentOffset + index] = getNaN();
    descent[descentOffset + index] = getNaN();
  }`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-grade`,
      operation: OPERATION,
      variant: 'publish-grade',
      bindings: [
        bindView('lineOffsets', output.lineOffsets),
        bindView('lineValidity', output.lineValidity),
        bindView('elevations', output.elevations),
        bindView('horizontalLength', output.horizontalLength),
        bindView('lineGrade', output.grade, 'read_write')
      ],
      invocationCount: partCount,
      declarations: `const CLOSED_LINES: bool = ${props.closedLines === true};
${FINITE_OR_MISSING_WGSL}`,
      body: `let valid = lineValidity[lineValidityOffset + index] != 0u;
  var grade = getNaN();
  if (valid) {
    grade = 0.0;
    let run = horizontalLength[horizontalLengthOffset + index];
    if (!CLOSED_LINES && run > 0.0) {
      let first = lineOffsets[lineOffsetsOffset + index];
      let last = lineOffsets[lineOffsetsOffset + index + 1u] - 1u;
      let startElevation = elevations[elevationsOffset + first];
      let endElevation = elevations[elevationsOffset + last];
      let rise = endElevation - startElevation;
      if (isFiniteValue(rise)) {
        grade = rise / run;
      } else {
        grade = endElevation / run - startElevation / run;
      }
    }
  }
  lineGrade[lineGradeOffset + index] = select(getNaN(), grade, isFiniteValue(grade));`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-costs`,
      operation: OPERATION,
      variant: 'publish-costs',
      bindings: [
        bindView('lineGrade', output.grade),
        bindView('forwardFailures', forwardFailures),
        bindView('reverseFailures', reverseFailures),
        {...bindView('forwardCosts', output.forwardCosts, 'read_write'), type: 'u32'},
        {...bindView('reverseCosts', output.reverseCosts, 'read_write'), type: 'u32'}
      ],
      invocationCount: partCount,
      declarations: IS_FINITE_VALUE_WGSL,
      body: `let hasGrade = isFiniteValue(lineGrade[lineGradeOffset + index]);
  let forwardBits = forwardCosts[forwardCostsOffset + index];
  let reverseBits = reverseCosts[reverseCostsOffset + index];
  let hasForwardCost = hasGrade && forwardFailures[forwardFailuresOffset + index] == 0u &&
    isFiniteValueBits(forwardBits);
  let hasReverseCost = hasGrade && reverseFailures[reverseFailuresOffset + index] == 0u &&
    isFiniteValueBits(reverseBits);
  forwardCosts[forwardCostsOffset + index] = select(0x7f800000u, forwardBits, hasForwardCost);
  reverseCosts[reverseCostsOffset + index] = select(0x7f800000u, reverseBits, hasReverseCost);`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-feature-rows-and-part-status`,
      operation: OPERATION,
      variant: 'publish-feature-rows-and-part-status',
      bindings: [
        ...(props.sourceFeatureRows ? [bindView('featureRows', props.sourceFeatureRows)] : []),
        bindView('sourceFeatureRows', output.sourceFeatureRows, 'read_write'),
        bindView('forwardCosts', output.forwardCosts),
        bindView('reverseCosts', output.reverseCosts),
        bindView('unresolved', unresolved, 'read_write')
      ],
      invocationCount: partCount,
      declarations: IS_FINITE_VALUE_WGSL,
      body: `sourceFeatureRows[sourceFeatureRowsOffset + index] =
    ${props.sourceFeatureRows ? 'featureRows[featureRowsOffset + index]' : 'index'};
  let hasBothCosts = isFiniteValue(forwardCosts[forwardCostsOffset + index]) &&
    isFiniteValue(reverseCosts[reverseCostsOffset + index]);
  unresolved[unresolvedOffset + index] = select(1u, 0u, hasBothCosts);`
    }),
    ...new GPUReduction({
      id: `${id}-internal-sum-unresolved`,
      input: unresolved,
      output: status.unresolvedCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-complete`,
      operation: OPERATION,
      variant: 'publish-complete',
      bindings: [
        bindView('overflow', status.overflow),
        bindView('approximation', status.approximation),
        bindView('unresolvedCount', status.unresolvedCount),
        bindView('segmentizeParameters', props.segmentizeParameters),
        bindView('complete', status.complete, 'read_write')
      ],
      invocationCount: 1,
      declarations: IS_FINITE_VALUE_WGSL,
      body: `let spacing = segmentizeParameters[segmentizeParametersOffset];
  let profilesComplete = overflow[overflowOffset] == 0u && approximation[approximationOffset] == 0u &&
    unresolvedCount[unresolvedCountOffset] == 0u && isFiniteValue(spacing) && spacing >= 0.0;
  complete[completeOffset] = select(0u, 1u, profilesComplete);`
    })
  ];
}
