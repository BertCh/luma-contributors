// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatNormalsProps} from './gpu-splat-normals';
import {SPLAT_SHAPE_FACING_WGSL} from './gpu-splat-shape-statistics-numerics';
import {SPLAT_CAMERA_LAYOUT} from './splat-camera-layout';
import {getSplatCompositeNodes, prepareSplatComposite} from './splat-composite-nodes';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {SPLAT_FRAME_CAMERA_WGSL} from './splat-frame-projection-wgsl';

/** Normalized input shape after validating a depth producer port or raw raster. @internal */
export type ResolvedDepthNormalProps = Omit<
  Extract<GPUSplatNormalsProps, {method: 'depth'; depthRaster?: never}>,
  'depthKind' | 'depthRaster' | 'depthStatus'
> & {
  depthLoss: readonly {path: string; view: GraphDataView<'uint32'>; lossWhenZero: boolean}[];
  depthStatusViews: Readonly<Record<string, GraphDataView | undefined>>;
};

const OPERATION = 'GPUSplatNormals';
const CAMERA_NORMAL_WGSL = /* wgsl */ `
const MINIMUM_NORMAL_FLOAT: f32 = 0x1p-126f;
fn readViewRotation() -> mat3x3f {
  return mat3x3f(
    vec3f(camera[cameraOffset], camera[cameraOffset + 1u], camera[cameraOffset + 2u]),
    vec3f(camera[cameraOffset + 4u], camera[cameraOffset + 5u], camera[cameraOffset + 6u]),
    vec3f(camera[cameraOffset + 8u], camera[cameraOffset + 9u], camera[cameraOffset + 10u])
  );
}
fn isFiniteVector(value: vec3f) -> bool {
  return isSplatFinite(value.x) && isSplatFinite(value.y) && isSplatFinite(value.z);
}
fn getLargestMagnitude(value: vec3f) -> f32 {
  let magnitude = abs(value);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}
fn getScaledDirection(direction: vec3f) -> vec3f {
  return direction / max(getLargestMagnitude(direction), MINIMUM_NORMAL_FLOAT);
}
fn faceCamera(normal: vec3f, direction: vec3f) -> vec3f {
  return select(normal, -normal, dot(normal, getScaledDirection(direction)) > 0.0);
}
`;

const SPHERICITY_WGSL = /* wgsl */ `
fn getScaledLength(word: u32, commonExponent: i32) -> f32 {
  let exponent = word >> 23u;
  let significand = (word & 0x007fffffu) | select(0u, 0x00800000u, exponent != 0u);
  return ldexp(f32(significand), i32(max(exponent, 1u)) - commonExponent - 23);
}
fn isNormalEligible(scale: vec3f, maximumSphericity: f32) -> bool {
  let words = bitcast<vec3u>(scale);
  let shortest = min(words.x, min(words.y, words.z));
  let longest = max(words.x, max(words.y, words.z));
  if (shortest == 0u || longest >= 0x7f800000u || maximumSphericity <= 0.0) { return false; }
  if (maximumSphericity >= 1.0) { return true; }
  // Compare lengths at a common exponent so a subnormal longest scale keeps its ratio.
  let commonExponent = i32(max(longest >> 23u, 1u));
  return getScaledLength(shortest, commonExponent) <= maximumSphericity * getScaledLength(longest, commonExponent);
}
`;

function createRowNormalNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Extract<GPUSplatNormalsProps, {method: 'covariance'}>,
  rowNormals: GraphDataView<'float32x3'>,
  parameters: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  const {frame, scene, space} = props;
  const perspective = frame.cameraKind === 'perspective';
  return createWGSLKernelNode(graph, {
    id: `${id}-orient-rows`,
    operation: OPERATION,
    invocationCount: frame.rowCount,
    bindings: [
      getWGSLKernelBinding('scales', scene.scales),
      getWGSLKernelBinding('rotations', scene.rotations),
      ...(perspective ? [getWGSLKernelBinding('positions', scene.positions)] : []),
      getWGSLKernelBinding('camera', frame.cameraParameters),
      getWGSLKernelBinding('parameters', parameters),
      getWGSLKernelBinding('rowNormals', rowNormals, 'read_write')
    ],
    declarations: [
      SPLAT_COVARIANCE_WGSL,
      CAMERA_NORMAL_WGSL,
      SPHERICITY_WGSL,
      ...(perspective
        ? // Frame's camera block already includes the same integer declarations as Shape.
          [SPLAT_FRAME_CAMERA_WGSL, SPLAT_SHAPE_FACING_WGSL.replace(UINT64_WGSL, '')]
        : [SPLAT_SHAPE_FACING_WGSL])
    ].join('\n'),
    body: /* wgsl */ `
      let scaleAddress = scalesOffset + 3u * index;
      let scale = vec3f(scales[scaleAddress], scales[scaleAddress + 1u], scales[scaleAddress + 2u]);
      var normal = vec3f(0.0);
      if (isNormalEligible(scale, parameters[parametersOffset + 2u])) {
        let rotationAddress = rotationsOffset + 4u * index;
        let rotation = vec4f(rotations[rotationAddress], rotations[rotationAddress + 1u],
          rotations[rotationAddress + 2u], rotations[rotationAddress + 3u]);
        let viewRotation = readViewRotation();
        let cameraNormal = viewRotation * getSplatShortestAxis(scale, rotation);
        ${
          perspective
            ? /* wgsl */ `
        let positionAddress = positionsOffset + 3u * index;
        let centre = vec3f(positions[positionAddress], positions[positionAddress + 1u],
          positions[positionAddress + 2u]);
        let translation = vec3f(camera[cameraOffset + 12u], camera[cameraOffset + 13u],
          camera[cameraOffset + 14u]);
        let direction = getSplatCameraSpacePoint(centre, viewRotation, translation);`
            : 'let direction = vec3f(0.0, 0.0, 1.0);'
        }
        if (isFiniteVector(direction) && isFiniteVector(cameraNormal)) {
          let scaledDirection = getScaledDirection(direction);
          let facing = dot(cameraNormal, scaledDirection);
          var flip = facing > 0.0;
          // Give the exact predicate the two original points, before their difference rounds.
          if (abs(facing) <= 1e-6) {
            ${
              perspective
                ? /* wgsl */ `
            let eye = getSplatCameraSpacePoint(-translation, transpose(viewRotation), vec3f(0.0));
            if (isFiniteVector(eye)) {
              flip = isSplatShapeExactlyFacingAway(scale, rotation, centre, eye);
            }`
                : /* wgsl */ `
            let forward = transpose(viewRotation) * direction;
            flip = isSplatShapeExactlyFacingAway(scale, rotation, forward, vec3f(0.0));`
            }
          }
          let oriented = select(cameraNormal, -cameraNormal, flip);
          normal = ${space === 'scene' ? 'transpose(viewRotation) * oriented' : 'oriented'};
        }
      }
      let address = rowNormalsOffset + 3u * index;
      rowNormals[address] = normal.x;
      rowNormals[address + 1u] = normal.y;
      rowNormals[address + 2u] = normal.z;
    `
  });
}

/** Declares oriented row normals and one shared compositing walk. @internal */
export function getCovarianceNormalNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Extract<GPUSplatNormalsProps, {method: 'covariance'}>,
  literals: Float32Array
): GPUCommandNode<Parameters>[] {
  const {scene, frame, maximumTileSplats, output} = props;
  const {
    normals,
    validity,
    status: {candidateOverflow}
  } = output;
  const hasCandidates = frame.rowCount > 0 && frame.sceneRows.length > 0;
  validateGraphViewsBelongToGraph(id, graph, Object.values(scene));
  validateGraphChunkBindingRanges(graph, id, {
    'output.normals': normals,
    'output.validity': validity,
    'output.status.candidateOverflow': candidateOverflow,
    'frame.status.overflow': frame.status.overflow,
    'frame.status.precisionCullCount': frame.status.precisionCullCount,
    parameters: props.parameters,
    ...(hasCandidates
      ? {
          'frame.records': frame.records,
          'frame.tileOffsets': frame.tileOffsets,
          'frame.sceneRows': frame.sceneRows,
          'frame.cameraParameters': frame.cameraParameters,
          'scene.positions': frame.cameraKind === 'perspective' ? scene.positions : undefined,
          'scene.scales': scene.scales,
          'scene.rotations': scene.rotations
        }
      : {})
  });
  if (hasCandidates) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'oriented row normals',
      frame.rowCount * 12,
      'use a smaller frame'
    );
  }
  const {parameters, nodes: settingsNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-settings`,
    props.parameters ?? literals
  );
  const rowNormals = hasCandidates
    ? createTransientView(graph, `${id}-row-normals`, 'float32x3', frame.rowCount)
    : undefined;
  const plan = prepareSplatComposite({
    id,
    operation: OPERATION,
    frame,
    parameters,
    maximumTileSplats,
    includePreciseCompositing: true,
    inputs: rowNormals ? {rowNormals} : undefined,
    outputs: {normals, validity},
    candidateOverflow,
    declarations: COMPENSATED_SUM_WGSL,
    initialize: `var blendX = vec2f(0.0);
      var blendY = vec2f(0.0);
      var blendZ = vec2f(0.0);`,
    visit: `let weightedNormal = weight * readRowNormals(row);
      addCompensated(&blendX, weightedNormal.x);
      addCompensated(&blendY, weightedNormal.y);
      addCompensated(&blendZ, weightedNormal.z);`,
    finish: /* wgsl */ `
      let blendedNormal = vec3f(getCompensated(blendX), getCompensated(blendY), getCompensated(blendZ));
      let squaredLength = dot(blendedNormal, blendedNormal);
      var normal = vec3f(0.0);
      var valid = 0u;
      if (hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask)
          && squaredLength > 1e-12 && isSplatFinite(squaredLength)) {
        normal = blendedNormal * inverseSqrt(squaredLength);
        valid = 1u;
      }
      writeNormals(index, normal);
      writeValidity(index, valid);
    `
  });
  return [
    ...settingsNodes,
    ...(rowNormals ? [createRowNormalNode(graph, id, props, rowNormals, parameters)] : []),
    ...getSplatCompositeNodes(graph, plan)
  ];
}

function getDepthSamplingSource(width: number, height: number, perspective: boolean): string {
  return /* wgsl */ `
struct DepthSample {
  point: vec3f,
  usable: bool,
}
const MAXIMUM_DEPTH_FLOAT: f32 = 0x1.fffffep127f;

fn isWithinDepthCutoff(depth: f32, centreDepth: f32, threshold: f32) -> bool {
  if (threshold < 0.0) { return true; }
  // Compare in depth units. When the difference could overflow, halve both depths
  // with a common binary scale to preserve inclusive cutoff ties.
  let largestDepth = max(abs(centreDepth), abs(depth));
  let multiplier = select(1.0, 0.5, largestDepth > MAXIMUM_DEPTH_FLOAT * 0.5);
  let scaledCentre = centreDepth * multiplier;
  let change = abs(depth * multiplier - scaledCentre);
  if (threshold > 1.0 &&
      abs(scaledCentre) > getScaledQuotient(MAXIMUM_DEPTH_FLOAT, threshold, 1.0, 0)) {
    return true;
  }
  return change <= threshold * abs(scaledCentre);
}

fn unprojectAxis(displacement: f32, depth: f32, scale: f32) -> f32 {
  let scaleWord = bitcast<u32>(scale);
  if (scaleWord < 0x00800000u) {
    // A positive subnormal camera scale is an integer multiple of 2^-149.
    let depthParts = frexp(depth);
    return getScaledQuotient(displacement * depthParts.fract, f32(scaleWord), 1.0, depthParts.exp + 149);
  }
  return ${perspective ? 'getSplatPerspectivePixelCoordinate(displacement, depth, scale)' : 'getScaledQuotient(displacement, scale, 1.0, 0)'};
}
fn sampleDepth(pixel: vec2i, centreDepth: f32, threshold: f32, scale: vec2f) -> DepthSample {
  let missing = DepthSample(vec3f(0.0), false);
  if (any(pixel < vec2i(0)) || any(pixel >= vec2i(${width}, ${height}))) { return missing; }
  let pixelIndex = u32(pixel.y) * ${width}u + u32(pixel.x);
  let depth = depths[depthsOffset + pixelIndex];
  if (inputValidity[inputValidityOffset + pixelIndex] == 0u || !isSplatFinite(depth)
      ${perspective ? '|| !(depth > 0.0)' : ''}) { return missing; }
  if (!isWithinDepthCutoff(depth, centreDepth, threshold)) { return missing; }
  ${
    perspective
      ? /* wgsl */ `
  let principalPoint = vec2f(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.principalPointX}u], camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.principalPointY}u]);
  let displacement = vec2f(pixel) + vec2f(0.5) - principalPoint;
  if (!isSplatFinite(displacement.x) || !isSplatFinite(displacement.y)) { return missing; }
  let point = vec3f(
    unprojectAxis(displacement.x, depth, scale.x),
    unprojectAxis(displacement.y, depth, scale.y),
    depth
  );
  return DepthSample(point, isFiniteVector(point));`
      : 'return DepthSample(vec3f(0.0, 0.0, depth), true);'
  }
}

fn getDepthNormal(pixel: vec2i, threshold: f32) -> vec3f {
  let scale = vec2f(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleX}u], camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleY}u]);
  let words = bitcast<vec2u>(scale);
  if (any(words == vec2u(0u)) || any(words >= vec2u(0x7f800000u))) { return vec3f(0.0); }
  let centre = sampleDepth(pixel, 0.0, -1.0, scale);
  if (!centre.usable) { return vec3f(0.0); }
  let left = sampleDepth(pixel + vec2i(-1, 0), centre.point.z, threshold, scale);
  let right = sampleDepth(pixel + vec2i(1, 0), centre.point.z, threshold, scale);
  let up = sampleDepth(pixel + vec2i(0, -1), centre.point.z, threshold, scale);
  let down = sampleDepth(pixel + vec2i(0, 1), centre.point.z, threshold, scale);
  if (!(left.usable || right.usable) || !(up.usable || down.usable)) { return vec3f(0.0); }
  ${
    perspective
      ? /* wgsl */ `
  let across = select(centre.point, right.point, right.usable) - select(centre.point, left.point, left.usable);
  let downward = select(centre.point, down.point, down.usable) - select(centre.point, up.point, up.usable);`
      : /* wgsl */ `
  // Orthographic tangents depend on the pixel spans only. The principal point
  // cancels before unprojection, even when two absolute positions round alike.
  let acrossSpan = select(1.0, 2.0, left.usable && right.usable);
  let downSpan = select(1.0, 2.0, up.usable && down.usable);
  let across = vec3f(unprojectAxis(acrossSpan, 1.0, scale.x), 0.0,
    select(centre.point.z, right.point.z, right.usable) - select(centre.point.z, left.point.z, left.usable));
  let downward = vec3f(0.0, unprojectAxis(downSpan, 1.0, scale.y),
    select(centre.point.z, down.point.z, down.usable) - select(centre.point.z, up.point.z, up.usable));`
  }
  let acrossScale = getLargestMagnitude(across);
  let downScale = getLargestMagnitude(downward);
  if (!isFiniteVector(across) || !isFiniteVector(downward)
      || acrossScale < MINIMUM_NORMAL_FLOAT || downScale < MINIMUM_NORMAL_FLOAT) { return vec3f(0.0); }
  let product = cross(across / acrossScale, downward / downScale);
  let squaredLength = dot(product, product);
  if (!(squaredLength >= MINIMUM_NORMAL_FLOAT)) { return vec3f(0.0); }
  let direction = ${perspective ? 'centre.point' : 'vec3f(0.0, 0.0, 1.0)'};
  return faceCamera(product * inverseSqrt(squaredLength), direction);
}
`;
}

/** Declares the independent finite-difference pass and optional depth candidate status. @internal */
export function getDepthNormalNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: ResolvedDepthNormalProps,
  literals: Float32Array
): GPUCommandNode<Parameters>[] {
  const {
    width,
    height,
    cameraKind,
    cameraParameters,
    depth,
    validity: inputValidity,
    parameters: inputParameters,
    depthLoss,
    depthStatusViews,
    output: {normals, validity, status}
  } = props;
  const candidateOverflow = status?.candidateOverflow;
  // With more than one loss input, publish the scalar separately to keep the raster
  // kernel within the eight core storage bindings.
  const separateStatus = depthLoss.length > 1;
  validateGraphViewsBelongToGraph(id, graph, Object.values(depthStatusViews));
  validateGraphChunkBindingRanges(graph, id, {
    cameraParameters,
    depth,
    validity: inputValidity,
    parameters: inputParameters,
    ...Object.fromEntries(depthLoss.map(({path, view}) => [path, view])),
    'output.normals': normals,
    'output.validity': validity,
    'output.status.candidateOverflow': candidateOverflow
  });
  const {parameters, nodes: settingsNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-settings`,
    inputParameters ?? literals
  );
  const lossBindings = depthLoss.map(({view}, index) =>
    getWGSLKernelBinding(`depthStatus${index}`, view)
  );
  const statusBindings = candidateOverflow
    ? [...lossBindings, getWGSLKernelBinding('candidateOverflow', candidateOverflow, 'read_write')]
    : [];
  const lossTerms = lossBindings.map(
    ({name}, index) => `${name}[${name}Offset] ${depthLoss[index].lossWhenZero ? '==' : '!='} 0u`
  );
  const writeStatus = candidateOverflow
    ? `candidateOverflow[candidateOverflowOffset] = ${lossTerms.length ? `select(0u, 1u, ${lossTerms.join(' || ')})` : '0u'};`
    : '';
  const statusNodes = separateStatus
    ? [
        createWGSLKernelNode(graph, {
          id: `${id}-depth-status`,
          operation: OPERATION,
          invocationCount: 1,
          bindings: statusBindings,
          body: writeStatus
        })
      ]
    : [];
  const node = createWGSLKernelNode(graph, {
    id: `${id}-depth`,
    operation: OPERATION,
    invocationCount: width * height,
    bindings: [
      getWGSLKernelBinding('camera', cameraParameters),
      getWGSLKernelBinding('depths', depth),
      getWGSLKernelBinding('inputValidity', inputValidity),
      getWGSLKernelBinding('parameters', parameters),
      getWGSLKernelBinding('normals', normals, 'read_write'),
      getWGSLKernelBinding('validity', validity, 'read_write'),
      ...(separateStatus ? [] : statusBindings)
    ],
    declarations: [
      SPLAT_COVARIANCE_WGSL,
      CAMERA_NORMAL_WGSL,
      SPLAT_FRAME_CAMERA_WGSL,
      getDepthSamplingSource(width, height, cameraKind === 'perspective')
    ].join('\n'),
    body: /* wgsl */ `
      ${!separateStatus && writeStatus ? `if (index == 0u) { ${writeStatus} }` : ''}
      let pixel = vec2i(i32(index % ${width}u), i32(index / ${width}u));
      let cameraNormal = getDepthNormal(pixel, parameters[parametersOffset + 3u]);
      var normal = vec3f(0.0);
      var valid = 0u;
      if (any(cameraNormal != vec3f(0.0))) {
        let rotated = ${props.space === 'scene' ? 'transpose(readViewRotation()) * cameraNormal' : 'cameraNormal'};
        let squaredLength = dot(rotated, rotated);
        if (isSplatFinite(squaredLength) && squaredLength >= MINIMUM_NORMAL_FLOAT) {
          normal = rotated * inverseSqrt(squaredLength);
          valid = 1u;
        }
      }
      let address = normalsOffset + 3u * index;
      normals[address] = normal.x;
      normals[address + 1u] = normal.y;
      normals[address + 2u] = normal.z;
      validity[validityOffset + index] = valid;
    `
  });
  return [...settingsNodes, ...statusNodes, node];
}
