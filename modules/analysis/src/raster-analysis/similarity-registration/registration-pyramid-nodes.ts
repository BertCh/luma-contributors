// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURasterGaussianBlur, type GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  REGISTRATION_PYRAMID_FINITE_WGSL,
  REGISTRATION_PYRAMID_SAMPLE_WGSL
} from './registration-pyramid-kernels';

/** The Lucas–Kanade low-pass filter, in source pixels. */
export const REGISTRATION_PYRAMID_RADIUS = 3;
export const REGISTRATION_PYRAMID_SIGMA = 2 / 3;
/** Two published separable blur passes per band and one joint decimation pass. */
export const REGISTRATION_PYRAMID_PAIR_NODE_COUNT = 5;

type RegistrationPyramidShape = {width: number; height: number; cellCount: number};

export type RegistrationPyramidLevel = RegistrationPyramidShape & {
  reference: GPURasterBufferBand<'float32'>;
  moving: GPURasterBufferBand<'float32'>;
};

/** Blurs calibrated bands and samples the evenly spaced, center-aligned coarse lattice. */
export function createRegistrationPyramidLevel<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  finer: RegistrationPyramidLevel,
  coarse: RegistrationPyramidShape
): {level: RegistrationPyramidLevel; nodes: GPUCommandNode<Parameters>[]} {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const reference = blurAndAllocateBand('reference');
  const moving = blurAndAllocateBand('moving');
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-decimate`,
      operation,
      invocationCount: coarse.cellCount,
      bindings: [
        binding('reference', reference.blurred),
        binding('moving', moving.blurred),
        binding('coarseReference', reference.band.storage.values, 'read_write'),
        binding('coarseMoving', moving.band.storage.values, 'read_write')
      ],
      declarations:
        REGISTRATION_PYRAMID_FINITE_WGSL +
        REGISTRATION_PYRAMID_SAMPLE_WGSL +
        `
override WIDTH: u32;
override HEIGHT: u32;
override FINER_WIDTH: u32;
override FINER_HEIGHT: u32;

fn denseImageValue(index: u32, movingBand: bool) -> f32 {
  if (movingBand) { return moving[movingOffset + index]; }
  return reference[referenceOffset + index];
}
`,
      constants: {
        WIDTH: coarse.width,
        HEIGHT: coarse.height,
        FINER_WIDTH: finer.width,
        FINER_HEIGHT: finer.height
      },
      body: `let fineSize = vec2<u32>(FINER_WIDTH, FINER_HEIGHT);
      let coarsePosition = vec2<f32>(f32(index % WIDTH), f32(index / WIDTH));
      let ratio = vec2<f32>(fineSize) / vec2<f32>(f32(WIDTH), f32(HEIGHT));
      let finePosition = (coarsePosition + vec2<f32>(0.5)) * ratio - vec2<f32>(0.5);
      coarseReference[coarseReferenceOffset + index] = sampleDenseImage(finePosition, fineSize, false);
      coarseMoving[coarseMovingOffset + index] = sampleDenseImage(finePosition, fineSize, true);`
    })
  );
  return {level: {...coarse, reference: reference.band, moving: moving.band}, nodes};

  function blurAndAllocateBand(name: 'reference' | 'moving'): {
    band: GPURasterBufferBand<'float32'>;
    blurred: GraphDataView<'float32'>;
  } {
    const bandId = `${id}-${name}`;
    const blurred = createTransientView(graph, `${bandId}-blurred`, 'float32', finer.cellCount);
    const validity = createTransientView(
      graph,
      `${bandId}-blurred-validity`,
      'uint32',
      finer.cellCount
    );
    const smoothing = new GPURasterGaussianBlur({
      id: `${bandId}-gaussian`,
      width: finer.width,
      height: finer.height,
      input: finer[name],
      output: blurred,
      outputValidity: validity,
      radius: REGISTRATION_PYRAMID_RADIUS,
      sigma: REGISTRATION_PYRAMID_SIGMA,
      borderMode: 'reflect',
      noDataPolicy: 'ignore-renormalize'
    });
    nodes.push(...captureGraphCommandNodes(graph, () => smoothing.addToGraph(graph)));
    const values = createTransientView(graph, `${bandId}-values`, 'float32', coarse.cellCount);
    return {band: {id: bandId, format: 'float32', storage: {kind: 'buffer', values}}, blurred};
  }
}
