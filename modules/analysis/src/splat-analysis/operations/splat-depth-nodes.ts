// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandNode, GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUSplatDepthOutput} from './gpu-splat-depth';
import {SPLAT_CAMERA_LAYOUT} from './splat-camera-layout';

const OPERATION = 'GPUSplatDepth';

// A private scratch word that cannot be the bit representation of any finite depth.
const MISSING_DEPTH_WORD = '0x7fc00000u';

/** Fixed order of the selectable products, also used to assign the private scratch lanes. */
export const SPLAT_DEPTH_PRODUCTS = [
  'expected',
  'median',
  'firstSurface',
  'maximumWeight'
] as const;

type DepthProduct = (typeof SPLAT_DEPTH_PRODUCTS)[number];

/** A selected product and its caller-owned raster pair. */
export type SplatDepthDestination = {
  name: DepthProduct;
  raster: NonNullable<GPUSplatDepthOutput[DepthProduct]>;
};

/** Builds the depth product hooks for the shared front-to-back compositing pass. */
export function getSplatDepthHooks(
  products: readonly SplatDepthDestination[],
  options: {
    rayMaximum: boolean;
    range: boolean;
    perspective: boolean;
    hasCandidates: boolean;
    cameraParameterOffset?: number;
  }
) {
  const {rayMaximum, range, perspective, hasCandidates} = options;
  const hasProduct = (name: DepthProduct) => products.some(product => product.name === name);
  const expected = hasProduct('expected');
  const median = hasProduct('median');
  const firstSurface = hasProduct('firstSurface');
  const maximumWeight = hasProduct('maximumWeight');
  return {
    initialize: [
      rayMaximum || range ? getRayInitialization(perspective, rayMaximum, range) : '',
      expected
        ? /* wgsl */ `
var depthWeightSum = vec2f(0.0);
var halfResidualSum = vec2f(0.0);
var depthOrigin = 0.0;
var minimumSampleDepth = 0.0;
var maximumSampleDepth = 0.0;
var hasDepthOrigin = false;
var hasNonfiniteSample = false;`
        : '',
      median ? 'var medianDepth = 0.0; var hasMedian = false;' : '',
      firstSurface ? 'var firstSurfaceDepth = 0.0; var hasFirstSurface = false;' : '',
      firstSurface && hasCandidates ? 'let firstSurfaceOpacity = readParameters(2u);' : '',
      maximumWeight ? 'var maximumWeightDepth = 0.0; var largestWeight = vec2f(0.0);' : ''
    ].join('\n'),
    declarations: /* wgsl */ `
fn getDepthWord(value: f32, valid: bool) -> u32 {
  return select(${MISSING_DEPTH_WORD}, bitcast<u32>(value), valid && isSplatFinite(value));
}
${
  rayMaximum || range
    ? `
fn readDepthCamera(word: u32) -> f32 {
  return ${
    options.cameraParameterOffset === undefined
      ? 'readCamera(word)'
      : `readParameters(word + ${options.cameraParameterOffset}u)`
  };
}
`
    : ''
}
${rayMaximum ? SPLAT_RAY_MAXIMUM_DEPTH_WGSL : ''}
`,
    visit: /* wgsl */ `
if (isSplatWeightGreater(visitWeight, vec2f(0.0))${range ? ' && rayUsable && isSplatFinite(rangeFactor)' : ''}) {
  ${rayMaximum ? 'var sampleDepth = getRayMaximumDepth(row, depth, rayOffset, pixelOriginOffset, rayDirection, rayUsable);' : 'var sampleDepth = depth;'}
  ${range ? 'sampleDepth *= rangeFactor;' : ''}
  ${
    expected
      ? /* wgsl */ `
    // Keep the existing rounded-weight accumulation for the mean; crossings and winners use both words.
    addSplatCompensated(&depthWeightSum, weight);
    hasNonfiniteSample = hasNonfiniteSample || !isSplatFinite(sampleDepth);
    if (!hasDepthOrigin) {
      depthOrigin = sampleDepth;
      minimumSampleDepth = sampleDepth;
      maximumSampleDepth = sampleDepth;
      hasDepthOrigin = true;
    }
    minimumSampleDepth = min(minimumSampleDepth, sampleDepth);
    maximumSampleDepth = max(maximumSampleDepth, sampleDepth);
    // Half-scale the difference to keep opposite-signed finite depths in range.
    let halfResidual = sampleDepth * 0.5 - depthOrigin * 0.5;
    addSplatCompensated(&halfResidualSum, weight * halfResidual);`
      : ''
  }
  ${median ? 'if (!hasMedian && splatReachesOpacity(transparencyAfterVisit, 0.5, roundingMask)) { medianDepth = sampleDepth; hasMedian = true; }' : ''}
  ${firstSurface ? 'if (!hasFirstSurface && splatReachesOpacity(transparencyAfterVisit, firstSurfaceOpacity, roundingMask)) { firstSurfaceDepth = sampleDepth; hasFirstSurface = true; }' : ''}
  ${maximumWeight ? 'if (isSplatWeightGreater(visitWeight, largestWeight)) { maximumWeightDepth = sampleDepth; largestWeight = visitWeight; }' : ''}
}`,
    finish: /* wgsl */ `
let meetsDepthOpacity = ${hasCandidates ? 'hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask)' : 'false'};
${
  expected && hasCandidates
    ? `
let weightSum = getSplatCompensated(depthWeightSum);
let hasExpected: bool = hasDepthOrigin && !hasNonfiniteSample && weightSum >= 0x1p-126f;
var expectedDepth = 0.0;
if (meetsDepthOpacity && hasExpected) {
  let halfDepth = depthOrigin * 0.5 + getSplatCompensated(halfResidualSum) / weightSum;
  expectedDepth = clamp(halfDepth, minimumSampleDepth * 0.5, maximumSampleDepth * 0.5) * 2.0;
  expectedDepth = clamp(expectedDepth, minimumSampleDepth, maximumSampleDepth);
}
`
    : expected
      ? 'let hasExpected = false; let expectedDepth = 0.0;'
      : ''
}
${products
  .map(({name}, lane) => {
    const valid = {
      expected: 'hasExpected',
      median: 'hasMedian',
      firstSurface: 'hasFirstSurface',
      maximumWeight: 'isSplatWeightGreater(largestWeight, vec2f(0.0))'
    }[name];
    return `writeDepthSamples(index * ${products.length}u + ${lane}u, getDepthWord(${name}Depth, meetsDepthOpacity && ${valid}));`;
  })
  .join('\n')}
`
  };
}

function getRayInitialization(perspective: boolean, rayMaximum: boolean, range: boolean): string {
  return /* wgsl */ `
let pixelsPerUnit = vec2f(readDepthCamera(${SPLAT_CAMERA_LAYOUT.scaleX}u), readDepthCamera(${SPLAT_CAMERA_LAYOUT.scaleY}u));
let principalPoint = vec2f(readDepthCamera(${SPLAT_CAMERA_LAYOUT.principalPointX}u), readDepthCamera(${SPLAT_CAMERA_LAYOUT.principalPointY}u));
var rayUsable: bool = all(pixelsPerUnit >= vec2f(0x1p-126f))
  && isSplatFinite(pixelsPerUnit.x) && isSplatFinite(pixelsPerUnit.y);
var pixelRay = vec2f(0.0);
if (rayUsable) {
  pixelRay = (position - principalPoint) / pixelsPerUnit;
  rayUsable = isSplatFinite(pixelRay.x) && isSplatFinite(pixelRay.y);
}
${
  range
    ? `
var rangeFactor = 0.0;
if (rayUsable) { rangeFactor = length(vec3f(pixelRay, 1.0)); }
`
    : ''
}
${
  rayMaximum
    ? `
let cameraToScene = transpose(mat3x3f(
  vec3f(readDepthCamera(0u), readDepthCamera(1u), readDepthCamera(2u)),
  vec3f(readDepthCamera(4u), readDepthCamera(5u), readDepthCamera(6u)),
  vec3f(readDepthCamera(8u), readDepthCamera(9u), readDepthCamera(10u))
));
let translation = vec3f(readDepthCamera(12u), readDepthCamera(13u), readDepthCamera(14u));
let rayOffset = cameraToScene * translation;
let pixelOriginOffset = ${perspective ? 'vec3f(0.0)' : 'cameraToScene * vec3f(pixelRay, 0.0)'};
let rayDirection = cameraToScene * ${perspective ? 'vec3f(pixelRay, 1.0)' : 'vec3f(0.0, 0.0, 1.0)'};
`
    : ''
}
`;
}

// With camera ray z equal to one and camera origin z equal to zero, the ray parameter is camera z.
// Apply the shared rotation, then divide by the scales to factor P without forming its matrix.
// Variance can pass getSplatUnresolvedRayDepth() as fallbackDepth to detect an unresolved sample.
const SPLAT_RAY_MAXIMUM_DEPTH_WGSL = /* wgsl */ `
${GET_NAN_WGSL.replace('getNaN', 'getSplatUnresolvedRayDepth')}
fn getRayMaximumDepth(
  row: u32, fallbackDepth: f32, rayOffset: vec3f, pixelOriginOffset: vec3f,
  rayDirection: vec3f, rayUsable: bool
) -> f32 {
  if (!rayUsable) { return fallbackDepth; }
  let sceneToLocal = transpose(getSplatRotationMatrix(readRotations(row)));
  let localDirection = sceneToLocal * rayDirection;
  let participates = localDirection != vec3f(0.0);
  // An orthogonal axis contributes zero, even when its reciprocal variance is too large.
  let scales = select(vec3f(1.0), readScales(row), participates);
  if (!all(scales >= vec3f(0x1p-126f)) ||
      !isSplatFinite(scales.x) || !isSplatFinite(scales.y) || !isSplatFinite(scales.z)) {
    return fallbackDepth;
  }
  let localRay = localDirection / scales;
  let denominator = dot(localRay, localRay);
  if (!(denominator >= 0x1p-126f) || !isSplatFinite(denominator)) { return fallbackDepth; }
  let cameraRelativeCenter = readPositions(row) + rayOffset;
  if (!isSplatFinite(cameraRelativeCenter.x) || !isSplatFinite(cameraRelativeCenter.y)
      || !isSplatFinite(cameraRelativeCenter.z)) { return fallbackDepth; }
  let localDisplacement = sceneToLocal * (cameraRelativeCenter - pixelOriginOffset);
  let localOffset = select(vec3f(0.0), localDisplacement, participates) / scales;
  let numerator = dot(localRay, localOffset);
  if (!isSplatFinite(numerator)) { return fallbackDepth; }
  let maximum = numerator / denominator;
  if (!isSplatFinite(maximum)) { return fallbackDepth; }
  return maximum;
}
`;

/** Combines the live settings and camera in one binding for the ray-maximum walk. */
export function getSplatDepthParameterNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  settings: GraphDataView<'float32'>,
  camera: GraphDataView<'float32'>,
  packed: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-pack-parameters`,
    operation: OPERATION,
    invocationCount: packed.length,
    bindings: [
      {name: 'settings', view: settings, type: 'f32', access: 'read'},
      {name: 'camera', view: camera, type: 'f32', access: 'read'},
      {name: 'packed', view: packed, type: 'f32', access: 'read_write'}
    ],
    body: /* wgsl */ `
if (index < ${settings.length}u) {
  packed[packedOffset + index] = settings[settingsOffset + index];
} else {
  packed[packedOffset + index] = camera[cameraOffset + index - ${settings.length}u];
}`
  });
}

/** Publishes raster pairs from one interleaved scratch, using at most seven storage bindings. */
export function getSplatDepthPublishNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  pixelCount: number,
  depthSamples: GraphDataView<'uint32'>,
  products: readonly SplatDepthDestination[]
): GPUCommandNode<Parameters>[] {
  const getPublishNode = (group: readonly SplatDepthDestination[], firstLane: number) => {
    const bindings: WGSLKernelBinding[] = [
      {name: 'depthSamples', view: depthSamples, type: 'u32', access: 'read'}
    ];
    const assignments = group.map(({name, raster}, lane) => {
      const depth = `${name}Depth`;
      const validity = `${name}Validity`;
      bindings.push(
        {name: depth, view: raster.depth, type: 'f32', access: 'read_write'},
        {name: validity, view: raster.validity, type: 'u32', access: 'read_write'}
      );
      return /* wgsl */ `
let ${name}Word = depthSamples[depthSamplesOffset + index * ${products.length}u + ${firstLane + lane}u];
let ${name}Valid = ${name}Word != ${MISSING_DEPTH_WORD};
${depth}[${depth}Offset + index] = bitcast<f32>(select(0u, ${name}Word, ${name}Valid));
${validity}[${validity}Offset + index] = select(0u, 1u, ${name}Valid);`;
    });
    return createWGSLKernelNode(graph, {
      id: `${id}-publish-depth-${firstLane}`,
      operation: OPERATION,
      bindings,
      invocationCount: pixelCount,
      body: assignments.join('\n')
    });
  };

  const nodes = [getPublishNode(products.slice(0, 3), 0)];
  if (products.length > 3) nodes.push(getPublishNode(products.slice(3), 3));
  return nodes;
}

/** Forwards the frame's optional invalid-row count to a caller-owned depth status scalar. */
export function getSplatDepthInvalidCountNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  frameInvalidCount: GraphDataView<'uint32'>,
  invalidCount: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-invalid-count`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      {name: 'frameInvalidCount', view: frameInvalidCount, type: 'u32', access: 'read'},
      {name: 'invalidCount', view: invalidCount, type: 'u32', access: 'read_write'}
    ],
    body: 'invalidCount[invalidCountOffset] = frameInvalidCount[frameInvalidCountOffset];'
  });
}
