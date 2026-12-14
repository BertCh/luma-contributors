// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {createTransientView, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUConvolution, type GPUConvolutionProps} from '@luma.gl/graph/gpu-primitives';
import {createFillNode} from '@luma-contributors/analysis/analysis-core';
import type {ImageSkylinePlan} from './gpu-image-skyline';
import type {ImageSkylineNodeBuilder} from './image-skyline-nodes';
import {
  IMAGE_DIMENSIONS,
  SKYLINE_COLOUR,
  SKYLINE_CORRECT_BLUR,
  SKYLINE_EDGE,
  SKYLINE_GRADIENT,
  SKYLINE_LUMINANCE,
  SKYLINE_PRIOR,
  SKYLINE_UNPACK
} from './image-skyline-feature-kernels';

export function addImageSkylineFeatures<Parameters>(
  builder: ImageSkylineNodeBuilder<Parameters>,
  plan: ImageSkylinePlan
) {
  const {graph, nodes, kernel, bindFloat, bindUint} = builder;
  const {id, width, height, pixelCount, image} = plan;
  const dimensions = {WIDTH: width, HEIGHT: height, PIXEL_COUNT: pixelCount};
  const floatView = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const source = floatView('unpacked', 3 * pixelCount);
  const colours = floatView('smooth-colours', 3 * pixelCount);
  const edge = floatView('edge', pixelCount);
  const polarity = floatView('edge-polarity', pixelCount);
  const prior = floatView('prior', pixelCount);
  const ones = floatView('box-taps', 7);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-fill-box-taps`,
      operation: id,
      view: ones,
      type: 'f32',
      value: '1.0'
    })
  );
  kernel('unpack', {
    invocationCount: pixelCount,
    declarations: 'override PIXEL_COUNT: u32;',
    constants: {PIXEL_COUNT: pixelCount},
    bindings: [bindUint('image', image.values), bindFloat('colours', source, true)],
    body: SKYLINE_UNPACK
  });

  function boxBlur(
    name: string,
    input: GraphDataView<'float32'>,
    radius: number,
    vertical: boolean,
    planeCount: number,
    output = floatView(name, planeCount * pixelCount)
  ) {
    const tapCount = 2 * radius + 1;
    const taps = graph.createDataView(ones.buffer, {format: 'float32', length: tapCount});
    const sums = floatView(`${name}-sums`, output.length);
    const convolution: Pick<
      GPUConvolutionProps,
      'kernel' | 'width' | 'kernelWidth' | 'kernelHeight' | 'strategy' | 'boundary'
    > = {
      kernel: taps,
      width,
      kernelWidth: vertical ? 1 : tapCount,
      kernelHeight: vertical ? tapCount : 1,
      strategy: 'direct',
      boundary: 'zero'
    };
    if (vertical && planeCount > 1) {
      // Vertical taps must not cross plane boundaries. Separate borrowed views retain each offset.
      for (let plane = 0; plane < planeCount; plane++) {
        const byteOffset = plane * pixelCount * Float32Array.BYTES_PER_ELEMENT;
        nodes.push(
          ...new GPUConvolution({
            ...convolution,
            id: `${id}-${name}-sum-${plane}`,
            height,
            input: graph.createDataView(input.buffer, {
              format: 'float32',
              length: pixelCount,
              byteOffset
            }),
            output: graph.createDataView(sums.buffer, {
              format: 'float32',
              length: pixelCount,
              byteOffset
            })
          }).getCommandNodes(graph)
        );
      }
    } else {
      nodes.push(
        ...new GPUConvolution({
          ...convolution,
          id: `${id}-${name}-sum`,
          height: height * planeCount,
          input,
          output: sums
        }).getCommandNodes(graph)
      );
    }
    kernel(`${name}-clamp-border`, {
      invocationCount: output.length,
      bindings: [
        bindFloat('source', input),
        bindFloat('sums', sums),
        bindFloat('destination', output, true)
      ],
      declarations: IMAGE_DIMENSIONS + 'override RADIUS: u32; override VERTICAL: bool;',
      constants: {...dimensions, RADIUS: radius, VERTICAL: Number(vertical)},
      body: SKYLINE_CORRECT_BLUR
    });
    return output;
  }

  const horizontalColours = boxBlur('colour-horizontal', source, 1, false, 3);
  boxBlur('colour-vertical', horizontalColours, 1, true, 3, colours);
  const gradient = floatView('gradient', pixelCount);
  const colourDeclarations = IMAGE_DIMENSIONS + SKYLINE_COLOUR + SKYLINE_LUMINANCE;
  kernel('gradient', {
    invocationCount: pixelCount,
    bindings: [bindFloat('colours', colours), bindFloat('gradient', gradient, true)],
    declarations: colourDeclarations,
    constants: dimensions,
    body: SKYLINE_GRADIENT
  });
  const horizontalTexture = boxBlur('texture-horizontal', gradient, 3, false, 1);
  const textureValues = boxBlur('texture-vertical', horizontalTexture, 3, true, 1);
  const wideColours = boxBlur('edge-horizontal', source, 2, false, 3);
  kernel('vertical-edge', {
    invocationCount: pixelCount,
    bindings: [
      bindFloat('colours', wideColours),
      bindFloat('edge', edge, true),
      bindFloat('polarity', polarity, true)
    ],
    declarations: colourDeclarations,
    constants: dimensions,
    body: SKYLINE_EDGE
  });
  kernel('sky-prior', {
    invocationCount: pixelCount,
    bindings: [
      bindFloat('colours', colours),
      bindFloat('textureValues', textureValues),
      bindFloat('prior', prior, true)
    ],
    declarations: 'override PIXEL_COUNT: u32;' + SKYLINE_COLOUR + SKYLINE_LUMINANCE,
    constants: {PIXEL_COUNT: pixelCount},
    body: SKYLINE_PRIOR
  });
  return {colours, textureValues, edge, polarity, prior};
}
