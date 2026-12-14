// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  prepareMobileSAMWeights,
  type MobileSAMConfiguration
} from '../../../src/raster-analysis/segment-anything';
import fixture from './synthetic-mobile-sam.json';

const {configuration, layout} = fixture;
export const SYNTHETIC_MOBILE_SAM_CONFIGURATION: MobileSAMConfiguration = {
  ...configuration,
  stages: [
    configuration.stages[0],
    configuration.stages[1],
    configuration.stages[2],
    configuration.stages[3]
  ]
};

export function deterministicMobileSAMValues(name: string, length: number, baseline = 0) {
  let state = 2166136261;
  for (const character of name) state = Math.imul(state ^ character.charCodeAt(0), 16777619);
  return Float32Array.from({length}, () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return baseline + ((state >>> 24) - 128) / 512;
  });
}

export function getSyntheticMobileSAMWeights() {
  const values = new Float32Array(layout.elementCount);
  for (const [name, {offset, shape}] of Object.entries(layout.tensors)) {
    const length = shape.reduce((product, dimension) => product * dimension, 1);
    const baseline = Number(
      name.endsWith('.running_var') ||
        (name.includes('.norm') && name.endsWith('.weight')) ||
        ['neck.1.weight', 'neck.3.weight', 'upscaling.1.weight'].some(suffix =>
          name.endsWith(suffix)
        )
    );
    values.set(deterministicMobileSAMValues(name, length, baseline), offset);
  }
  return {
    values,
    layout,
    groups: prepareMobileSAMWeights(values, layout, SYNTHETIC_MOBILE_SAM_CONFIGURATION)
  };
}

export function getSyntheticImageChannel(channel: number) {
  const {width, height} = fixture.grid;
  return Float32Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    return (17 * column + 11 * row + 53 * channel + column * row) % 251;
  });
}

export function band(
  values: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>
): GPURasterBufferBand<'float32'> {
  return {id: values.buffer.id, format: 'float32', storage: {kind: 'buffer', values}, validity};
}
