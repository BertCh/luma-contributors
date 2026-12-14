// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUSplatDepthToPointCloudOutput,
  GPUSplatDepthToPointCloudProps
} from './gpu-splat-depth-to-point-cloud';
import {SPLAT_CAMERA_LAYOUT} from './splat-camera-layout';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {SPLAT_FRAME_CAMERA_WGSL} from './splat-frame-projection-wgsl';

/** Eight core storage bindings, including the output status word. @internal */
export const MAXIMUM_LOSS_VIEWS_PER_PASS = 7;

/** Validated bindings and compile-time settings for the unprojection passes. @internal */
export type DepthToPointCloudInputs = Pick<
  GPUSplatDepthToPointCloudProps,
  'normals' | 'normalValidity' | 'colors' | 'colorValidity'
> & {
  width: number;
  height: number;
  stride: number;
  cameraKind: 'perspective' | 'orthographic';
  cameraParameters: GraphDataView<'float32'>;
  depth: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  normalSpace: 'camera' | 'scene';
  output: GPUSplatDepthToPointCloudOutput;
  lossEvidence: readonly {path: string; view: GraphDataView<'uint32'>; lossWhenZero: boolean}[];
  namedViews: Readonly<Record<string, GraphDataView | undefined>>;
  boundViews: Readonly<Record<string, GraphDataView | undefined>>;
};

type NodeProps = DepthToPointCloudInputs & {
  id: string;
  sampledWidth: number;
  sampledCount: number;
};

const POINT_WRITER_WGSL = /* wgsl */ `
fn missingPoint(index: u32) -> vec3f {
  return vec3f(bitcast<f32>(0x7fc00000u | (index & 0u)));
}`;

const CAMERA_ROTATION_WGSL = /* wgsl */ `
fn readSceneRotation() -> mat3x3f {
  let column0 = vec3f(camera[cameraOffset], camera[cameraOffset + 1u], camera[cameraOffset + 2u]);
  let column1 = vec3f(camera[cameraOffset + 4u], camera[cameraOffset + 5u], camera[cameraOffset + 6u]);
  let column2 = vec3f(camera[cameraOffset + 8u], camera[cameraOffset + 9u], camera[cameraOffset + 10u]);
  return transpose(mat3x3f(column0, column1, column2));
}`;

const UNPROJECT_WGSL = /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
${SPLAT_FRAME_CAMERA_WGSL}
${CAMERA_ROTATION_WGSL}
${POINT_WRITER_WGSL}
struct FloatParts {
  mantissa: f32,
  exponent: i32,
}
struct CameraAxis {
  coordinate: f32,
  usable: bool,
}
struct ProjectedPoint {
  position: vec3f,
  usable: bool,
}
fn getPositiveFloatParts(value: f32, word: u32) -> FloatParts {
  // Decode a positive subnormal before arithmetic can flush it to zero.
  if (word < 0x00800000u) {
    let parts = frexp(f32(word));
    return FloatParts(parts.fract, parts.exp - 149);
  }
  let parts = frexp(value);
  return FloatParts(parts.fract, parts.exp);
}
fn getCameraAxis(pixelDelta: f32, depthWeight: f32, scale: f32, scaleWord: u32) -> CameraAxis {
  if (pixelDelta == 0.0) { return CameraAxis(pixelDelta, true); }
  let depthWord = bitcast<u32>(depthWeight);
  let offsetExponent = i32((bitcast<u32>(pixelDelta) >> 23u) & 255u);
  let depthExponent = i32(depthWord >> 23u);
  let scaleExponent = i32(scaleWord >> 23u);
  // For normal operands with biased exponents A, B and C, the quotient's magnitude
  // is below 2^(A+B-C-125). Leave one exponent of headroom for final rounding.
  if (depthExponent > 0 && scaleExponent > 0 && offsetExponent + depthExponent - scaleExponent <= 252) {
    return CameraAxis(getSplatPerspectivePixelCoordinate(pixelDelta, depthWeight, scale), true);
  }
  // Decode subnormal divisors and weights and guard ldexp at the upper float32 boundary.
  let offsetParts = frexp(pixelDelta);
  let depthParts = getPositiveFloatParts(depthWeight, depthWord);
  let scaleParts = getPositiveFloatParts(scale, scaleWord);
  let quotient = frexp(offsetParts.fract * depthParts.mantissa / scaleParts.mantissa);
  let exponent = offsetParts.exp + depthParts.exponent - scaleParts.exponent + quotient.exp;
  if (exponent > 128) { return CameraAxis(0.0, false); }
  return CameraAxis(ldexp(quotient.fract, exponent), true);
}
fn unprojectDepth(pixelCentre: vec2f, depth: f32, depthWeight: f32) -> ProjectedPoint {
  let scale = vec2f(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleX}u], camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleY}u]);
  let scaleWords = bitcast<vec2u>(scale);
  let principalPoint = vec2f(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.principalPointX}u], camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.principalPointY}u]);
  let delta = pixelCentre - principalPoint;
  if (any(scaleWords == vec2u(0u)) || any(scaleWords >= vec2u(0x7f800000u)) ||
      !isSplatFinite(delta.x) || !isSplatFinite(delta.y)) {
    return ProjectedPoint(vec3f(0.0), false);
  }
  let horizontal = getCameraAxis(delta.x, depthWeight, scale.x, scaleWords.x);
  let vertical = getCameraAxis(delta.y, depthWeight, scale.y, scaleWords.y);
  if (!horizontal.usable || !vertical.usable) { return ProjectedPoint(vec3f(0.0), false); }
  let cameraPoint = vec3f(horizontal.coordinate, vertical.coordinate, depth);
  let translation = vec3f(camera[cameraOffset + 12u], camera[cameraOffset + 13u], camera[cameraOffset + 14u]);
  let shifted = cameraPoint - translation;
  if (!isSplatFinite(shifted.x) || !isSplatFinite(shifted.y) || !isSplatFinite(shifted.z)) {
    return ProjectedPoint(vec3f(0.0), false);
  }
  let point = getSplatCameraSpacePoint(shifted, readSceneRotation(), vec3f(0.0));
  let usable = isSplatFinite(point.x) && isSplatFinite(point.y) && isSplatFinite(point.z);
  return ProjectedPoint(select(vec3f(0.0), point, usable), usable);
}`;

function getSourcePixel(sampledWidth: number, width: number, stride: number): string {
  return /* wgsl */ `
    let column = (index % ${sampledWidth}u) * ${stride}u;
    let row = (index / ${sampledWidth}u) * ${stride}u;
    let sourcePixel = row * ${width}u + column;`;
}

function createAttributeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: NodeProps,
  name: 'normals' | 'colors',
  input: GraphDataView,
  destination: GraphDataView,
  inputValidity: GraphDataView<'uint32'> | undefined,
  outputValidity: GraphDataView<'uint32'> | undefined
): GPUCommandNode<Parameters> {
  const {id, output, cameraParameters, normalSpace, sampledWidth, width, stride} = props;
  const rotateNormals = name === 'normals' && normalSpace === 'camera';
  const componentCount = name === 'normals' ? 3 : 4;
  const components = ['x', 'y', 'z', 'w'].slice(0, componentCount);
  const sourceBindings =
    output.ids !== undefined
      ? [
          getWGSLKernelBinding('ids', output.ids),
          getWGSLKernelBinding('pointCount', output.status.count)
        ]
      : [getWGSLKernelBinding('pointValidity', output.validity)];
  const storeComponents = components
    .map((component, index) => `attributeOutput[destination + ${index}u] = value.${component};`)
    .join('\n');
  const loadComponents = components
    .map((_, index) => `attributeInput[source + ${index}u]`)
    .join(', ');
  return createWGSLKernelNode(graph, {
    id: `${id}-gather-${name}`,
    operation: id,
    invocationCount: output.positions.length,
    bindings: [
      ...sourceBindings,
      getWGSLKernelBinding('attributeInput', input),
      getWGSLKernelBinding('attributeOutput', destination, 'read_write'),
      ...(inputValidity ? [getWGSLKernelBinding('attributeValidity', inputValidity)] : []),
      ...(outputValidity
        ? [getWGSLKernelBinding('gatheredValidity', outputValidity, 'read_write')]
        : []),
      ...(rotateNormals ? [getWGSLKernelBinding('camera', cameraParameters)] : [])
    ],
    declarations: rotateNormals ? CAMERA_ROTATION_WGSL : '',
    body: /* wgsl */ `
      ${
        output.ids !== undefined
          ? `let usable = index < pointCount[pointCountOffset];
             var sourcePixel = 0u;
             if (usable) { sourcePixel = ids[idsOffset + index]; }`
          : `${getSourcePixel(sampledWidth, width, stride)}
             let usable = pointValidity[pointValidityOffset + index] != 0u;`
      }
      var hasAttribute = usable;
      ${inputValidity ? `if (usable) { hasAttribute = attributeValidity[attributeValidityOffset + sourcePixel] != 0u; }` : ''}
      var value = vec${componentCount}f(0.0);
      if (hasAttribute) {
        let source = attributeInputOffset + sourcePixel * ${componentCount}u;
        let rasterValue = vec${componentCount}f(${loadComponents});
        value = ${rotateNormals ? 'readSceneRotation() * rasterValue' : 'rasterValue'};
      }
      let destination = attributeOutputOffset + index * ${componentCount}u;
      ${storeComponents}
      ${outputValidity ? 'gatheredValidity[gatheredValidityOffset + index] = u32(hasAttribute);' : ''}
    `
  });
}

/** Declares unprojection, a depth-error reduction, and optional stable scan and gather. @internal */
export function getDepthToPointCloudNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: NodeProps
): GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    height,
    stride,
    sampledWidth,
    sampledCount,
    output,
    cameraKind,
    cameraParameters,
    depth,
    validity,
    normals,
    normalValidity,
    colors,
    colorValidity,
    lossEvidence,
    namedViews,
    boundViews
  } = props;
  const pixelCount = width * height;
  const capacity = output.positions.length;
  const compact = output.ids !== undefined;
  validateGraphViewsBelongToGraph(id, graph, Object.values(namedViews));
  validateGraphChunkBindingRanges(graph, id, boundViews);
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'invalid depth flags scratch',
    pixelCount * 4,
    'reduce width or height'
  );
  if (compact && capacity > 0) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'projected position scratch',
      sampledCount * 12,
      'reduce width or height or increase stride'
    );
  }
  const invalid = createTransientView(graph, `${id}-invalid-depth-flags`, 'uint32', pixelCount);
  const kept = output.validity ?? createTransientView(graph, `${id}-kept`, 'uint32', sampledCount);
  const projectedPositions = compact
    ? capacity > 0
      ? createTransientView(graph, `${id}-projected`, 'float32x3', sampledCount)
      : undefined
    : output.positions;
  const perspective = cameraKind === 'perspective';
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-unproject`,
      operation: id,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('depth', depth),
        getWGSLKernelBinding('inputValidity', validity),
        getWGSLKernelBinding('camera', cameraParameters),
        getWGSLKernelBinding('invalidDepth', invalid, 'read_write'),
        getWGSLKernelBinding('pointValidity', kept, 'read_write'),
        ...(projectedPositions
          ? [getWGSLKernelBinding('projectedPositions', projectedPositions, 'read_write')]
          : [])
      ],
      declarations: UNPROJECT_WGSL,
      body: /* wgsl */ `
        let hasDepth = inputValidity[inputValidityOffset + index] != 0u;
        let cameraDepth = depth[depthOffset + index];
        let validDepth = isSplatFinite(cameraDepth)${
          perspective
            ? ' && bitcast<u32>(cameraDepth) > 0u && bitcast<u32>(cameraDepth) < 0x80000000u'
            : ''
        };
        invalidDepth[invalidDepthOffset + index] = u32(hasDepth && !validDepth);

        let column = index % ${width}u;
        let row = index / ${width}u;
        ${stride === 1 ? '' : `if (column % ${stride}u != 0u || row % ${stride}u != 0u) { return; }`}
        let sampleIndex = (row / ${stride}u) * ${sampledWidth}u + column / ${stride}u;
        var point = ProjectedPoint(vec3f(0.0), false);
        if (hasDepth && validDepth) {
          let pixelCentre = vec2f(f32(column) + 0.5, f32(row) + 0.5);
          point = unprojectDepth(pixelCentre, cameraDepth, ${perspective ? 'cameraDepth' : '1.0'});
        }
        pointValidity[pointValidityOffset + sampleIndex] = u32(point.usable);
        ${
          projectedPositions
            ? `
          let destination = projectedPositionsOffset + sampleIndex * 3u;
          let position = ${compact ? 'point.position' : 'select(missingPoint(index), point.position, point.usable)'};
          projectedPositions[destination] = position.x;
          projectedPositions[destination + 1u] = position.y;
          projectedPositions[destination + 2u] = position.z;`
            : ''
        }
      `
    }),
    ...new GPUReduction({
      id: `${id}-invalid-depth-count`,
      operation: 'sum',
      input: invalid,
      output: output.status.invalidDepthCount
    }).getCommandNodes(graph)
  ];
  if (output.ids !== undefined) {
    const offsets = createTransientView(graph, `${id}-offsets`, 'uint32', sampledCount);
    const selectBindings = [
      getWGSLKernelBinding('kept', kept),
      getWGSLKernelBinding('offsets', offsets)
    ];
    nodes.push(
      ...new GPUScan({
        id: `${id}-scan`,
        mode: 'exclusive',
        input: kept,
        output: offsets
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-counts`,
        operation: id,
        invocationCount: 1,
        bindings: [
          ...selectBindings,
          getWGSLKernelBinding('pointCount', output.status.count, 'read_write'),
          getWGSLKernelBinding('requiredCount', output.status.requiredCount, 'read_write'),
          getWGSLKernelBinding('overflow', output.status.overflow, 'read_write')
        ],
        body: /* wgsl */ `
          let lastSample = ${sampledCount - 1}u;
          let required = offsets[offsetsOffset + lastSample] + kept[keptOffset + lastSample];
          pointCount[pointCountOffset] = min(required, ${capacity}u);
          requiredCount[requiredCountOffset] = required;
          overflow[overflowOffset] = u32(required > ${capacity}u);`
      })
    );
    if (projectedPositions) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-scatter-points`,
          operation: id,
          invocationCount: sampledCount,
          bindings: [
            ...selectBindings,
            getWGSLKernelBinding('projectedPositions', projectedPositions),
            getWGSLKernelBinding('positions', output.positions, 'read_write'),
            getWGSLKernelBinding('ids', output.ids, 'read_write')
          ],
          declarations: POINT_WRITER_WGSL,
          body: /* wgsl */ `
          if (index < ${capacity}u) {
            let lastSample = ${sampledCount - 1}u;
            let liveCount = offsets[offsetsOffset + lastSample] + kept[keptOffset + lastSample];
            if (index >= liveCount) {
              let tail = positionsOffset + index * 3u;
              let missing = missingPoint(index);
              positions[tail] = missing.x;
              positions[tail + 1u] = missing.y;
              positions[tail + 2u] = missing.z;
            }
          }
          if (kept[keptOffset + index] == 0u) { return; }
          let destinationRow = offsets[offsetsOffset + index];
          if (destinationRow >= ${capacity}u) { return; }
          ${getSourcePixel(sampledWidth, width, stride)}
          ids[idsOffset + destinationRow] = sourcePixel;
          let source = projectedPositionsOffset + index * 3u;
          let destination = positionsOffset + destinationRow * 3u;
          positions[destination] = projectedPositions[source];
          positions[destination + 1u] = projectedPositions[source + 1u];
          positions[destination + 2u] = projectedPositions[source + 2u];`
        })
      );
    }
  }
  if (capacity > 0 && normals && output.normals) {
    nodes.push(
      createAttributeNode(
        graph,
        props,
        'normals',
        normals,
        output.normals,
        normalValidity,
        output.normalValidity
      )
    );
  }
  if (capacity > 0 && colors && output.colors) {
    nodes.push(
      createAttributeNode(
        graph,
        props,
        'colors',
        colors,
        output.colors,
        colorValidity,
        output.colorValidity
      )
    );
  }
  if (output.status.candidateOverflow) {
    const candidateOverflow = output.status.candidateOverflow;
    const partialLoss =
      lossEvidence.length > MAXIMUM_LOSS_VIEWS_PER_PASS
        ? createTransientView(graph, `${id}-partial-candidate-loss`, 'uint32', 1)
        : undefined;
    const passes = partialLoss
      ? [
          {
            inputs: lossEvidence.slice(0, MAXIMUM_LOSS_VIEWS_PER_PASS),
            destination: partialLoss
          },
          {
            inputs: lossEvidence.slice(MAXIMUM_LOSS_VIEWS_PER_PASS),
            destination: candidateOverflow
          }
        ]
      : [{inputs: lossEvidence, destination: candidateOverflow}];
    for (const {inputs, destination} of passes) {
      const bindings = inputs.map(({view}, index) =>
        getWGSLKernelBinding(`upstreamStatus${index}`, view)
      );
      const predicates = inputs.map(
        ({lossWhenZero}, index) =>
          `upstreamStatus${index}[upstreamStatus${index}Offset] ${lossWhenZero ? '==' : '!='} 0u`
      );
      if (partialLoss && destination === candidateOverflow) {
        bindings.push(getWGSLKernelBinding('partialLoss', partialLoss));
        predicates.push('partialLoss[partialLossOffset] != 0u');
      }
      nodes.push(
        createWGSLKernelNode(graph, {
          id:
            destination === partialLoss
              ? `${id}-reduce-candidate-overflow`
              : `${id}-publish-candidate-overflow`,
          operation: id,
          invocationCount: 1,
          bindings: [
            ...bindings,
            getWGSLKernelBinding('candidateOverflow', destination, 'read_write')
          ],
          body: /* wgsl */ `
            candidateOverflow[candidateOverflowOffset] = u32(${predicates.join(' || ') || 'false'});`
        })
      );
    }
  }
  return nodes;
}
