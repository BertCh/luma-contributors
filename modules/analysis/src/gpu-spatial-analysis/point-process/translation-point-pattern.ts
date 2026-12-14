// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_STUDY_WINDOW_FLAG_ORIENTATION_UNCERTAIN,
  GPU_STUDY_WINDOW_SUMMARY,
  type GPUPolygonStudyWindowViews
} from '../../analysis-core/contracts/study-window';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {EXACT_GEOMETRY_WGSL} from '../../analysis-core/kernels/exact-geometry-wgsl';
import {
  getStudyWindowBinding,
  getStudyWindowWGSL,
  getStudyWindowWGSLOptions
} from '../../analysis-core/kernels/study-window-wgsl';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUInhomogeneousPointPatternProps} from './gpu-inhomogeneous-point-pattern';
import {INHOMOGENEOUS_ISOTROPIC_PAIR_WGSL} from './isotropic-point-pattern-wgsl';
import {getPolygonTranslationOverlapWGSL} from './polygon-translation-overlap';
import {createAnnularPairCorrelationNode} from './point-pattern-curve';

/** Resident translation/isotropic pair weights followed by parallel event/radius reductions. */
export function createWeightedPointPatternNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUInhomogeneousPointPatternProps,
  id: string,
  boundary: GraphDataView<'float32'>,
  window: GPUPolygonStudyWindowViews,
  radiusValidity: GraphDataView<'uint32'>
) {
  const rows = props.positions.length;
  const pairCount = (rows * (rows - 1)) / 2;
  const radiusCount = props.radii.length;
  const isotropic = props.edgeCorrection === 'isotropic';
  const correction = isotropic ? 'isotropic' : 'translation';
  const windowOptions = getStudyWindowWGSLOptions(window);
  const pairs = createTransientView(
    graph,
    `${id}-${correction}-pairs`,
    'float32',
    Math.max(2, 2 * pairCount)
  );
  const partials = createTransientView(
    graph,
    `${id}-${correction}-partials`,
    'float32',
    rows * radiusCount * 3
  );
  const correlation = props.pairCorrelation;
  const bandwidth = Math.fround(correlation?.bandwidth ?? 1);
  const pointDeclaration = `fn point(row: u32) -> vec2f {
    return vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
  }`;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-${isotropic ? 'isotropic-weights' : 'translation-overlaps'}`,
      operation: 'GPUInhomogeneousPointPattern',
      variant: isotropic ? 'isotropic-weights' : 'translation-overlaps',
      invocationCount: Math.max(1, pairCount),
      bindings: [
        {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
        {name: 'boundary', view: boundary, type: 'f32', access: 'read'},
        {name: 'intensity', view: props.output.intensity, type: 'f32', access: 'read'},
        {name: 'radii', view: props.radii, type: 'f32', access: 'read'},
        getStudyWindowBinding(window),
        ...(isotropic
          ? [{name: 'radiusValidity', view: radiusValidity, type: 'u32', access: 'read'} as const]
          : []),
        {name: 'pairs', view: pairs, type: 'f32', access: 'read_write'}
      ],
      declarations: `${IS_FINITE_FLOAT_WGSL}\n${EXACT_ORIENTATION_WGSL}\n${EXACT_GEOMETRY_WGSL}\n${getStudyWindowWGSL(windowOptions)}\n${pointDeclaration}\n${isotropic ? INHOMOGENEOUS_ISOTROPIC_PAIR_WGSL : getPolygonTranslationOverlapWGSL(window.edges.length / 4, props.maximumOverlapEdgePairs ?? 65536)}`,
      body: `if (index >= ${pairCount}u) { return; }
  var second = u32(floor((1.0 + sqrt(1.0 + 8.0 * f32(index))) * 0.5));
  if (second * (second - 1u) / 2u > index) { second--; }
  if ((second + 1u) * second / 2u <= index) { second++; }
  let first = index - second * (second - 1u) / 2u;
  pairs[pairsOffset + 2u * index] = -1.0;
  pairs[pairsOffset + 2u * index + 1u] = 0.0;
  ${isotropic ? 'if (radiusValidity[radiusValidityOffset] == 0u) { return; }\n  ' : ''}if (boundary[boundaryOffset + first] < 0.0 || boundary[boundaryOffset + second] < 0.0) { return; }
  ${
    isotropic
      ? `let firstPoint = point(first);
  let secondPoint = point(second);
  let separation = getIsotropicPairDistance(secondPoint - firstPoint);
  // Store the first eligible radius index. The rounded separation is only used for arc geometry.
  var lowerRadius = 0u;
  var upperRadius = ${radiusCount}u;
  while (lowerRadius < upperRadius) {
    let middleRadius = lowerRadius + (upperRadius - lowerRadius) / 2u;
    if (isIsotropicPairWithinRadius(firstPoint, secondPoint, separation, radii[radiiOffset + middleRadius])) {
      upperRadius = middleRadius;
    } else {
      lowerRadius = middleRadius + 1u;
    }
  }
  if (lowerRadius == ${radiusCount}u) { return; }
  pairs[pairsOffset + 2u * index] = f32(lowerRadius);`
      : `let displacement = point(second) - point(first);
  let separation = length(displacement);
  pairs[pairsOffset + 2u * index] = separation;
  if (separation > radii[radiiOffset + ${radiusCount - 1}u] + ${correlation ? bandwidth : 0}f) { return; }`
  }
  let firstIntensity = intensity[intensityOffset + first];
  let secondIntensity = intensity[intensityOffset + second];
  if (!(firstIntensity > 0.0 && secondIntensity > 0.0) || !isFiniteFloat(firstIntensity) || !isFiniteFloat(secondIntensity)) { return; }
  ${
    isotropic
      ? `pairs[pairsOffset + 2u * index + 1u] =
    getIsotropicPairWeight(firstPoint, secondPoint, separation, firstIntensity, secondIntensity);`
      : `let overlap = polygonTranslationOverlap(displacement);
  var weight = -4.0;
  if (overlap == -1.0) { weight = -3.0; }
  if (overlap > 0.0) {
    weight = (1.0 / firstIntensity) / secondIntensity / overlap;
    if (!isFiniteFloat(weight)) { weight = -4.0; }
  }
  pairs[pairsOffset + 2u * index + 1u] = weight;`
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-${correction}-partials`,
      operation: 'GPUInhomogeneousPointPattern',
      variant: correlation ? 'kernel-pcf-partials' : `${correction}-k-partials`,
      invocationCount: rows * radiusCount,
      bindings: [
        {name: 'boundary', view: boundary, type: 'f32', access: 'read'},
        {name: 'intensity', view: props.output.intensity, type: 'f32', access: 'read'},
        ...(isotropic
          ? []
          : [{name: 'radii', view: props.radii, type: 'f32', access: 'read'} as const]),
        {name: 'pairs', view: pairs, type: 'f32', access: 'read'},
        {name: 'partials', view: partials, type: 'f32', access: 'read_write'}
      ],
      declarations: `${IS_FINITE_FLOAT_WGSL}
fn correlationKernel(offset: f32) -> f32 {
  let standardized = offset / ${bandwidth}f;
  return 0.75 / ${bandwidth}f * max(0.0, 1.0 - standardized * standardized);
}`,
      body: `let focus = index % ${rows}u;
  ${
    isotropic
      ? `let radiusIndex = f32(index / ${rows}u);`
      : `let radius = radii[radiiOffset + index / ${rows}u];`
  }
  var code = 0.0; var count = 0.0; var correlation = 0.0;
  let lambda = intensity[intensityOffset + focus];
  if (boundary[boundaryOffset + focus] < 0.0) { code = 5.0; }
  else if (!(lambda > 0.0) || !isFiniteFloat(lambda)) { code = 2.0; }
  else {
    for (var other = 0u; other < ${rows}u; other++) {
      ${isotropic ? '// Combine both directions once, in the partial for the higher row.\n      ' : ''}if (other ${isotropic ? '>=' : '=='} focus) { continue; }
      let second = max(focus, other); let first = min(focus, other);
      let pair = second * (second - 1u) / 2u + first;
      ${
        isotropic
          ? `let firstRadius = pairs[pairsOffset + 2u * pair];
      if (firstRadius < 0.0 || firstRadius > radiusIndex) { continue; }`
          : `let separation = pairs[pairsOffset + 2u * pair];
      if (separation < 0.0 || separation > radius + ${correlation ? bandwidth : 0}f) { continue; }`
      }
      let weight = pairs[pairsOffset + 2u * pair + 1u];
      if (weight < 0.0) { code = max(code, -weight); continue; }
      ${isotropic ? 'count += weight;' : 'if (separation <= radius) { count += weight; }'}
      ${
        correlation
          ? `
      let divisor = ${correlation.divisor === 'distance' ? 'separation' : 'radius'};
      if (!(divisor > 0.0)) { code = max(code, 2.0); continue; }
      var kernel = correlationKernel(radius - separation);
      ${correlation.zeroCorrection === 'reflection' ? 'kernel += correlationKernel(radius + separation);' : ''}
      correlation += weight * kernel / (6.283185307179586 * divisor);`
          : ''
      }
    }
  }
  partials[partialsOffset + index * 3u] = count;
  partials[partialsOffset + index * 3u + 1u] = correlation;
  partials[partialsOffset + index * 3u + 2u] = code;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-${correction}-reduce`,
      operation: 'GPUInhomogeneousPointPattern',
      variant: correlation ? 'kernel-pcf-reduce' : `${correction}-k-reduce`,
      invocationCount: radiusCount * 256,
      workgroupSize: 256,
      guardIndex: false,
      bindings: [
        {name: 'partials', view: partials, type: 'f32', access: 'read'},
        {name: 'radiusValidity', view: radiusValidity, type: 'u32', access: 'read'},
        ...(isotropic ? [getStudyWindowBinding(window)] : []),
        {name: 'values', view: props.output.k, type: 'f32', access: 'read_write'},
        ...(isotropic
          ? []
          : [
              {
                name: 'correlation',
                view: props.output.pairCorrelation,
                type: 'f32',
                access: 'read_write'
              } as const
            ]),
        {name: 'status', view: props.output.status, type: 'u32', access: 'read_write'}
      ],
      declarations: `${IS_FINITE_FLOAT_WGSL}
var<workgroup> partialCounts: array<f32, 256>;
var<workgroup> partialCorrelations: array<f32, 256>;
var<workgroup> partialCodes: array<u32, 256>;
var<workgroup> partialIncluded: array<u32, 256>;`,
      body: `if (workgroupIndex >= ${radiusCount}u) { return; }
  let radiusIndex = workgroupIndex;
  var count = 0.0; var pairCorrelation = 0.0; var code = 0u; var included = 0u;
  for (var focus = localInvocationIndex; focus < ${rows}u; focus += 256u) {
    let base = partialsOffset + (radiusIndex * ${rows}u + focus) * 3u;
    let partialCode = u32(partials[base + 2u]);
    if (partialCode == 5u) { continue; }
    included++;
    code = max(code, partialCode);
    count += partials[base]; pairCorrelation += partials[base + 1u];
  }
  partialCounts[localInvocationIndex] = count;
  partialCorrelations[localInvocationIndex] = pairCorrelation;
  partialCodes[localInvocationIndex] = code;
  partialIncluded[localInvocationIndex] = included;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (localInvocationIndex < stride) {
      partialCounts[localInvocationIndex] += partialCounts[localInvocationIndex + stride];
      partialCorrelations[localInvocationIndex] += partialCorrelations[localInvocationIndex + stride];
      partialCodes[localInvocationIndex] = max(partialCodes[localInvocationIndex], partialCodes[localInvocationIndex + stride]);
      partialIncluded[localInvocationIndex] += partialIncluded[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex != 0u) { return; }
  count = partialCounts[0]; pairCorrelation = partialCorrelations[0];
  code = partialCodes[0]; included = partialIncluded[0];
  ${
    isotropic
      ? `let windowFlags = bitcast<f32>(studyWindow[studyWindowOffset + ${windowOptions.layout.summary + GPU_STUDY_WINDOW_SUMMARY.flags}u]);
  if (isFiniteFloat(windowFlags) && (u32(windowFlags) & ${GPU_STUDY_WINDOW_FLAG_ORIENTATION_UNCERTAIN}u) != 0u) { code = 4u; }`
      : ''
  }
  if (radiusValidity[radiusValidityOffset] == 0u || included == 0u || !isFiniteFloat(count) || !isFiniteFloat(pairCorrelation)) {
    code = 2u;
  }
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  values[valuesOffset + radiusIndex] = select(invalid, count, code == 0u);
  ${isotropic ? '' : 'correlation[correlationOffset + radiusIndex] = select(invalid, pairCorrelation, code == 0u);\n  '}status[statusOffset + radiusIndex] = code;`
    }),
    ...(correlation ? [] : [createAnnularPairCorrelationNode(graph, id, props)])
  ];
}
