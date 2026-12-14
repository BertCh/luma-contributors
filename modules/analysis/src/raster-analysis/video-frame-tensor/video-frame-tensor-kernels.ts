// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphRenderNode} from '@luma.gl/graph/api';
import type {Shader} from '@luma.gl/core/api';
import {
  type GPUGraphExternalTextureHandle,
  type GPUGraphTextureView as GraphTextureView,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPU_FRAME_STAMP_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getModelHalfPackingBody} from '../model-tensor/model-tensor-kernels';
import {MAXIMUM_FLOAT16} from '../model-tensor/model-tensor-parameters';
import {COMPOSITE_RGB_BYTE_ON_WHITE_WGSL} from './byte-image-resize';
import {PREMULTIPLY_RGBA_WGSL, UNPREMULTIPLY_RGBA_WGSL} from './smolvlm-frame-kernels';
import {getVideoFrameFilterBody, getVideoFrameFilterWGSL} from './video-frame-filters';
import {
  MAXIMUM_VIDEO_FRAME_ABSOLUTE_MEAN,
  MAXIMUM_VIDEO_FRAME_FLOAT32,
  MINIMUM_VIDEO_FRAME_STANDARD_DEVIATION,
  VIDEO_FRAME_FILTERED_COLOR_LIMIT,
  type GPUVideoFrameTensorPlan
} from './video-frame-tensor-parameters';

export const VIDEO_FRAME_RENDER_FORMAT = 'rgba16float';
// WebGPU's fragment-stage visibility bit. Keep this descriptor usable in Node graph audits.
const VIDEO_FRAME_FRAGMENT_VISIBILITY = 0x2;

const VIDEO_FRAME_VERTEX_WGSL = /* wgsl */ `
@vertex
fn vertexMain(@builtin(vertex_index) vertexIndex: u32) -> @builtin(position) vec4f {
  let vertices = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(vertices[vertexIndex], 0.0, 1.0);
}
`;

function getVideoFrameFragmentWGSL(premultipliedAlpha: boolean): string {
  return /* wgsl */ `
@group(0) @binding(0) var videoImage: texture_external;

@fragment
fn fragmentMain(@builtin(position) coordinate: vec4f) -> @location(0) vec4f {
  let pixel: vec4f = textureLoad(videoImage, vec2i(coordinate.xy));
  ${
    premultipliedAlpha
      ? `if (pixel.a <= 0.0) { return vec4f(0.0); }
  return clamp(vec4f(pixel.rgb / pixel.a, pixel.a), vec4f(0.0), vec4f(1.0));`
      : 'return clamp(pixel, vec4f(0.0), vec4f(1.0));'
  }
}
`;
}

/** luma.gl command graphs expose opaque external-image bindings on render nodes only. */
export function createExternalVideoFrameRenderNode<Parameters>(
  id: string,
  source: GPUGraphExternalTextureHandle,
  destination: GraphTextureView,
  premultipliedAlpha = false
): GPUCommandNode<Parameters> {
  return {
    type: 'render',
    id: `${id}-sample-external`,
    resources: [{externalTexture: source, usage: 'sampled'}],
    attachments: {colorAttachments: [destination]},
    compile: ({device}) => {
      const vertexShader = device.createShader({
        id: `${id}-external-vertex`,
        stage: 'vertex',
        source: VIDEO_FRAME_VERTEX_WGSL
      });
      let fragmentShader: Shader | undefined;
      try {
        const fragment = device.createShader({
          id: `${id}-external-fragment`,
          stage: 'fragment',
          source: getVideoFrameFragmentWGSL(premultipliedAlpha)
        });
        fragmentShader = fragment;
        const pipeline = device.createRenderPipeline({
          id: `${id}-external-render`,
          vs: vertexShader,
          vertexEntryPoint: 'vertexMain',
          fs: fragment,
          fragmentEntryPoint: 'fragmentMain',
          topology: 'triangle-list',
          colorAttachmentFormats: [VIDEO_FRAME_RENDER_FORMAT],
          shaderLayout: {
            attributes: [],
            bindings: [
              {
                name: 'videoImage',
                type: 'external-texture',
                group: 0,
                location: 0,
                visibility: VIDEO_FRAME_FRAGMENT_VISIBILITY
              }
            ]
          }
        });
        return {
          encode: ({renderPass, getExternalTexture}) => {
            renderPass.setPipeline(pipeline);
            renderPass.setBindings({videoImage: getExternalTexture(source)});
            renderPass.draw({vertexCount: 3});
          },
          destroy: () => {
            pipeline.destroy();
            fragment.destroy();
            vertexShader.destroy();
          }
        };
      } catch (error) {
        fragmentShader?.destroy();
        vertexShader.destroy();
        throw error;
      }
    }
  } satisfies GPUCommandGraphRenderNode<Parameters>;
}

/** Pillow uses a fourth, premultiplied byte lane whenever either axis is resized. */
export function getVideoFrameResizeChannelCount(plan: GPUVideoFrameTensorPlan): 3 | 4 {
  const {sourceCrop} = plan.cropTransform;
  return plan.preset === 'smolvlm-single-view' &&
    (sourceCrop.width !== plan.resizedSize[0] || sourceCrop.height !== plan.resizedSize[1])
    ? 4
    : 3;
}

export function getVideoFrameHorizontalKernel(
  plan: GPUVideoFrameTensorPlan,
  stride: number,
  packedSourceWidth?: number
) {
  const {tensorContent} = plan.cropTransform;
  const {byteResize} = plan;
  const byteChannels = getVideoFrameResizeChannelCount(plan);
  const compositeWhite = plan.preset === 'smolvlm-single-view';
  return {
    declarations: /* wgsl */ `
${getVideoFrameCropWGSL(plan)}
${getVideoFrameFilterWGSL(byteResize, byteChannels)}
${getVideoFrameTextureReadWGSL(compositeWhite, byteChannels, packedSourceWidth)}
`,
    body: /* wgsl */ `
  let base = intermediateOffset + ${byteChannels}u * index;
  let origin = readCropOrigin();
  if (!validCropOrigin(origin)) {
    intermediate[base] = 0.0;
    intermediate[base + 1u] = 0.0;
    intermediate[base + 2u] = 0.0;
    ${byteChannels === 4 ? 'intermediate[base + 3u] = 0.0;' : ''}
    return;
  }
  let column = index % ${tensorContent.width}u;
  let row = index / ${tensorContent.width}u;
  ${getVideoFrameFilterBody({
    byteResize,
    byteChannels,
    stride,
    coordinate: 'column',
    coefficientStart: 0,
    readColor: 'readVideoColor(origin + vec2u(sourceTap, row))'
  })}
  intermediate[base] = filtered.r;
  intermediate[base + 1u] = filtered.g;
  intermediate[base + 2u] = filtered.b;
  ${byteChannels === 4 ? 'intermediate[base + 3u] = filtered.a;' : ''}
`
  };
}

export function getVideoFrameTextureReadWGSL(
  compositeWhite: boolean,
  channels: 3 | 4 = 3,
  packedSourceWidth?: number
): string {
  const readPixel =
    packedSourceWidth === undefined
      ? 'textureLoad(videoImage, vec2i(texel), 0)'
      : `unpack4x8unorm(sourcePixels[sourcePixelsOffset + texel.y * ${packedSourceWidth}u + texel.x])`;
  if (channels === 4) {
    return /* wgsl */ `
${PREMULTIPLY_RGBA_WGSL}
fn readVideoColor(texel: vec2u) -> vec4f {
  return premultiplyVideoRGBA(${readPixel});
}
`;
  }
  return /* wgsl */ `
${compositeWhite ? COMPOSITE_RGB_BYTE_ON_WHITE_WGSL : ''}
fn readVideoColor(texel: vec2u) -> vec3f {
  let pixel = ${readPixel};
  ${
    compositeWhite
      ? `let bytes = vec3i(compositeRGBByteOnWhite(pixel, 0u), compositeRGBByteOnWhite(pixel, 1u),
    compositeRGBByteOnWhite(pixel, 2u));
  return vec3f(bytes) / 255.0;`
      : 'return pixel.rgb;'
  }
}
`;
}

const COMPOSITE_RESIZED_RGBA_ON_WHITE_WGSL = /* wgsl */ `
${UNPREMULTIPLY_RGBA_WGSL}
${COMPOSITE_RGB_BYTE_ON_WHITE_WGSL}
fn compositeResizedRGBAOnWhite(pixel: vec4f) -> vec3f {
  let straight = unpremultiplyVideoRGBA(pixel);
  let bytes = vec3i(compositeRGBByteOnWhite(straight, 0u),
    compositeRGBByteOnWhite(straight, 1u), compositeRGBByteOnWhite(straight, 2u));
  return vec3f(bytes) / 255.0;
}
`;

export function getVideoFrameVerticalKernel(
  plan: GPUVideoFrameTensorPlan,
  coefficientStart: number,
  stride: number
) {
  const [tensorWidth, tensorHeight] = plan.tensorSize;
  const pixelCount = tensorWidth * tensorHeight;
  const {tensorContent} = plan.cropTransform;
  const {byteResize} = plan;
  const byteChannels = getVideoFrameResizeChannelCount(plan);
  // A convex triangle stays in unit RGB, including on float32 accumulation at a white edge.
  const filteredColor =
    byteChannels === 4
      ? 'compositeResizedRGBAOnWhite(filtered)'
      : plan.filter === 'bilinear' && !byteResize
        ? 'clamp(filtered, vec3f(0.0), vec3f(1.0))'
        : 'filtered';
  return {
    declarations: /* wgsl */ `
${getVideoFrameCropWGSL(plan)}
${getVideoFrameNormalizationWGSL(plan)}
${getVideoFrameFilterWGSL(byteResize, byteChannels)}
${byteChannels === 4 ? COMPOSITE_RESIZED_RGBA_ON_WHITE_WGSL : ''}
fn readIntermediate(column: u32, row: u32) -> vec${byteChannels}f {
  let base = intermediateOffset + ${byteChannels}u * (row * ${tensorContent.width}u + column);
  return vec${byteChannels}f(intermediate[base], intermediate[base + 1u], intermediate[base + 2u]${
    byteChannels === 4 ? ', intermediate[base + 3u]' : ''
  });
}
`,
    body: /* wgsl */ `
let column = index % ${tensorWidth}u;
let row = index / ${tensorWidth}u;
let settings = readVideoNormalization();
let parametersValid = validCropOrigin(readCropOrigin()) && videoNormalizationValid(settings);
let inside = column >= ${tensorContent.left}u && column < ${tensorContent.left + tensorContent.width}u &&
  row >= ${tensorContent.top}u && row < ${tensorContent.top + tensorContent.height}u;
var normalized = vec3f(select(0.0, settings.fill, parametersValid));
if (inside && parametersValid) {
  let contentColumn = column - ${tensorContent.left}u;
  let contentRow = row - ${tensorContent.top}u;
  ${getVideoFrameFilterBody({
    byteResize,
    byteChannels,
    stride,
    coordinate: 'contentRow',
    coefficientStart,
    readColor: 'readIntermediate(contentColumn, sourceTap)'
  })}
  normalized = (${filteredColor} - settings.center) / settings.divisor;
}
${
  plan.layout === 'NCHW'
    ? `let base = tensorValuesOffset + index;
tensorValues[base] = normalized.r;
tensorValues[base + ${pixelCount}u] = normalized.g;
tensorValues[base + ${2 * pixelCount}u] = normalized.b;`
    : `let base = tensorValuesOffset + 3u * index;
tensorValues[base] = normalized.r;
tensorValues[base + 1u] = normalized.g;
tensorValues[base + 2u] = normalized.b;`
}
pixelValidity[pixelValidityOffset + index] = u32(inside && parametersValid);
`
  };
}

export function getVideoFramePublicationKernel(
  plan: GPUVideoFrameTensorPlan,
  affineOffsetsStart?: number
) {
  const {sourceCrop, tensorContent, tensorToSource} = plan.cropTransform;
  const scaleX = getWGSLFloatLiteral(tensorToSource[0]);
  const scaleY = getWGSLFloatLiteral(tensorToSource[1]);
  const yOffsetsStart = (affineOffsetsStart ?? 0) + plan.sourceSize[0] - sourceCrop.width + 1;
  const stampWrites = Array.from(
    {length: GPU_FRAME_STAMP_LAYOUT.wordCount},
    (_, word) =>
      `frameIdentity[frameIdentityOffset + ${word}u] = frameStamp[frameStampOffset + ${word}u];`
  ).join('\n');
  return {
    declarations: getVideoFrameCropWGSL(plan) + getVideoFrameNormalizationWGSL(plan),
    body: /* wgsl */ `
let origin = readCropOrigin();
let cropValid = validCropOrigin(origin);
complete[completeOffset] = u32(cropValid && videoNormalizationValid(readVideoNormalization()));
${
  affineOffsetsStart !== undefined
    ? `
${stampWrites}
frameIdentity[frameIdentityOffset + 4u] = ${plan.sourceSize[0]}u;
frameIdentity[frameIdentityOffset + 5u] = ${plan.sourceSize[1]}u;
frameIdentity[frameIdentityOffset + 6u] = ${plan.tensorSize[0]}u;
frameIdentity[frameIdentityOffset + 7u] = ${plan.tensorSize[1]}u;
frameIdentity[frameIdentityOffset + 8u] = origin.x;
frameIdentity[frameIdentityOffset + 9u] = origin.y;
frameIdentity[frameIdentityOffset + 10u] = ${sourceCrop.width}u;
frameIdentity[frameIdentityOffset + 11u] = ${sourceCrop.height}u;
frameIdentity[frameIdentityOffset + 12u] = ${tensorContent.left}u;
frameIdentity[frameIdentityOffset + 13u] = ${tensorContent.top}u;
frameIdentity[frameIdentityOffset + 14u] = ${tensorContent.width}u;
frameIdentity[frameIdentityOffset + 15u] = ${tensorContent.height}u;
frameIdentity[frameIdentityOffset + 16u] = select(0u, bitcast<u32>(f32(${scaleX})), cropValid);
frameIdentity[frameIdentityOffset + 17u] = select(0u, bitcast<u32>(f32(${scaleY})), cropValid);
frameIdentity[frameIdentityOffset + 18u] = 0u;
frameIdentity[frameIdentityOffset + 19u] = 0u;
if (cropValid) {
  frameIdentity[frameIdentityOffset + 18u] = coefficients[coefficientsOffset + ${affineOffsetsStart}u + origin.x];
  frameIdentity[frameIdentityOffset + 19u] = coefficients[coefficientsOffset + ${yOffsetsStart}u + origin.y];
}
`
    : ''
}
`
  };
}

export function getVideoFrameHalfPackingKernel(plan: GPUVideoFrameTensorPlan) {
  return getModelHalfPackingBody(3 * plan.tensorSize[0] * plan.tensorSize[1]);
}

function getVideoFrameCropWGSL(plan: GPUVideoFrameTensorPlan): string {
  const {width, height} = plan.cropTransform.sourceCrop;
  return /* wgsl */ `
fn readCropOrigin() -> vec2u {
  return vec2u(cropOrigin[cropOriginOffset], cropOrigin[cropOriginOffset + 1u]);
}
fn validCropOrigin(origin: vec2u) -> bool {
  return all(origin <= vec2u(${plan.sourceSize[0] - width}u, ${plan.sourceSize[1] - height}u));
}
`;
}

function getVideoFrameNormalizationWGSL(plan: GPUVideoFrameTensorPlan): string {
  const limit = getWGSLFloatLiteral(
    plan.dtype === 'float16' ? MAXIMUM_FLOAT16 : MAXIMUM_VIDEO_FRAME_FLOAT32
  );
  const minimumDeviation = getWGSLFloatLiteral(MINIMUM_VIDEO_FRAME_STANDARD_DEVIATION);
  const maximumMean = getWGSLFloatLiteral(MAXIMUM_VIDEO_FRAME_ABSOLUTE_MEAN);
  const colorLimit = getWGSLFloatLiteral(VIDEO_FRAME_FILTERED_COLOR_LIMIT);
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
struct VideoNormalization {
  center: vec3f,
  divisor: vec3f,
  fill: f32,
}
fn readVideoNormalization() -> VideoNormalization {
  return VideoNormalization(
    vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
      parameters[parametersOffset + 2u]),
    vec3f(parameters[parametersOffset + 3u], parameters[parametersOffset + 4u],
      parameters[parametersOffset + 5u]),
    parameters[parametersOffset + 6u]
  );
}
fn videoNormalizationValid(settings: VideoNormalization) -> bool {
  let center = settings.center;
  let divisor = settings.divisor;
  if (!(isFiniteValue(center.r) && isFiniteValue(center.g) && isFiniteValue(center.b) &&
      isFiniteValue(divisor.r) && isFiniteValue(divisor.g) && isFiniteValue(divisor.b) &&
      isFiniteValue(settings.fill))) {
    return false;
  }
  if (any(abs(center) > vec3f(${maximumMean})) || any(divisor < vec3f(${minimumDeviation}))) {
    return false;
  }
  return abs(settings.fill) <= ${limit} &&
    all((abs(center) + vec3f(${colorLimit})) / divisor <= vec3f(${limit}));
}
`;
}
