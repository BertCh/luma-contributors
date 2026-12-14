// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView,
  GPUGraphTextureView as GraphTextureView
} from '@luma.gl/graph/api';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {MODEL_TENSOR_WORKGROUP_SIZE} from '../model-tensor/model-tensor-kernels';
import {
  getVideoFrameFilters,
  getVideoFrameFilterBody,
  getVideoFrameFilterWGSL
} from './video-frame-filters';
import {planVideoFrameTensor} from './video-frame-tensor-parameters';

type FrameSize = readonly [width: number, height: number];

export function planSmolVLMByteResize(id: string, source: FrameSize, destination: FrameSize) {
  const plan = planVideoFrameTensor(id, source, {
    preset: 'smolvlm-single-view',
    tensorSize: destination
  });
  const [horizontal, vertical] = getVideoFrameFilters(id, plan);
  const coefficients = new Uint32Array(horizontal.words.length + vertical.words.length);
  coefficients.set(horizontal.words);
  coefficients.set(vertical.words, horizontal.words.length);
  return {
    source,
    destination,
    coefficients,
    horizontalStride: horizontal.stride,
    verticalStride: vertical.stride,
    verticalStart: horizontal.words.length,
    horizontalPixelCount: destination[0] * source[1],
    destinationPixelCount: destination[0] * destination[1]
  };
}

// Pillow converts each non-identity RGBA resize to premultiplied bytes, runs both axes,
// then converts back to straight RGBA. The next resize starts from those straight bytes.
export const PREMULTIPLY_RGBA_WGSL = /* wgsl */ `
fn premultiplyVideoRGBA(color: vec4f) -> vec4f {
  let bytes = videoByteColor(color);
  let rgb = (bytes.rgb * bytes.a + vec3i(127)) / vec3i(255);
  return vec4f(vec3f(rgb), f32(bytes.a)) / 255.0;
}
`;
export const UNPREMULTIPLY_RGBA_WGSL = /* wgsl */ `
fn unpremultiplyVideoRGBA(color: vec4f) -> vec4f {
  let bytes = videoByteColor(color);
  if (bytes.a == 0 || bytes.a == 255) { return color; }
  let rgb = min(vec3i(255), (vec3i(255) * bytes.rgb) / vec3i(bytes.a));
  return vec4f(vec3f(rgb), f32(bytes.a)) / 255.0;
}
`;

/** Each axis writes one packed RGBA byte word per pixel. Alpha uses the same filter as RGB. */
export function declareSmolVLMByteResize<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  name: string,
  plan: ReturnType<typeof planSmolVLMByteResize>,
  source: GraphDataView<'uint32'> | GraphTextureView,
  nodes: GPUCommandNode<Parameters>[]
): GraphDataView<'uint32'> {
  const prefix = `${id}-internal-${name}`;
  const upload = allocateScratchResource(`${prefix}-coefficients`, resourceId =>
    createSpatialStatisticsParameterNodes(graph, resourceId, plan.coefficients)
  );
  const intermediate = createContributorTransientView(
    graph,
    `${prefix}-horizontal`,
    'uint32',
    plan.horizontalPixelCount
  );
  const output = createContributorTransientView(
    graph,
    `${prefix}-output`,
    'uint32',
    plan.destinationPixelCount
  );
  const [sourceWidth] = plan.source;
  const [destinationWidth] = plan.destination;
  const resizes = plan.source.some((dimension, axis) => dimension !== plan.destination[axis]);
  const filterWGSL = getVideoFrameFilterWGSL(true, 4);
  const sourceColor =
    'buffer' in source
      ? `unpack4x8unorm(sourcePixels[sourcePixelsOffset + row * ${sourceWidth}u + sourceTap])`
      : 'textureLoad(videoImage, vec2i(vec2u(sourceTap, row)), 0)';
  nodes.push(
    ...upload.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-${name}-horizontal`,
      operation: id,
      invocationCount: plan.horizontalPixelCount,
      workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
      bindings: [
        getWGSLKernelBinding('coefficients', upload.parameters),
        getWGSLKernelBinding('destination', intermediate, 'read_write'),
        ...('buffer' in source ? [getWGSLKernelBinding('sourcePixels', source)] : [])
      ],
      textures:
        'buffer' in source ? [] : [{name: 'videoImage', texture: source, sampleType: 'float'}],
      declarations: filterWGSL + (resizes ? PREMULTIPLY_RGBA_WGSL : ''),
      body: /* wgsl */ `
let column = index % ${destinationWidth}u;
let row = index / ${destinationWidth}u;
${getVideoFrameFilterBody({
  byteResize: true,
  byteChannels: 4,
  stride: plan.horizontalStride,
  coordinate: 'column',
  coefficientStart: 0,
  readColor: resizes ? `premultiplyVideoRGBA(${sourceColor})` : sourceColor
})}
destination[destinationOffset + index] = pack4x8unorm(filtered);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-${name}-vertical`,
      operation: id,
      invocationCount: plan.destinationPixelCount,
      workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
      bindings: [
        getWGSLKernelBinding('coefficients', upload.parameters),
        getWGSLKernelBinding('sourcePixels', intermediate),
        getWGSLKernelBinding('destination', output, 'read_write')
      ],
      declarations: filterWGSL + (resizes ? UNPREMULTIPLY_RGBA_WGSL : ''),
      body: /* wgsl */ `
let column = index % ${destinationWidth}u;
let row = index / ${destinationWidth}u;
${getVideoFrameFilterBody({
  byteResize: true,
  byteChannels: 4,
  stride: plan.verticalStride,
  coordinate: 'row',
  coefficientStart: plan.verticalStart,
  readColor: `unpack4x8unorm(sourcePixels[sourcePixelsOffset + sourceTap * ${destinationWidth}u + column])`
})}
destination[destinationOffset + index] = pack4x8unorm(${resizes ? 'unpremultiplyVideoRGBA(filtered)' : 'filtered'});
`
    })
  );
  return output;
}
