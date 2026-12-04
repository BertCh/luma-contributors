// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DEPTH_GELU_WGSL} from '../monocular-depth/monocular-depth-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {projectMobileSAM, type MobileSAMImage} from '../segment-anything/mobile-sam-kernels';
import {
  mobileSAMPort,
  type MobileSAMProgram,
  type MobileSAMTensor
} from '../segment-anything/mobile-sam-program';

// Keep validation scratch proportional to tiles of data, including large model-weight groups.
const VALIDATION_TILE_WORDS = 64;
// Leave room for the destination on devices with eight storage bindings per stage.
const COMPLETION_CHECKS_PER_NODE = 7;

/** Feed Hiera patch embedding, FPN and mask-prompt OIHW tensors to the shared SAM projection. */
export function convolveSAM2Image(
  program: MobileSAMProgram,
  name: string,
  image: MobileSAMImage,
  channels: number,
  kernelSide: 1 | 2 | 4 | 7,
  stride: 1 | 2 | 4 = 1,
  padding: 0 | 3 = 0
): MobileSAMImage {
  const side = Math.floor((image.side + 2 * padding - kernelSide) / stride) + 1;
  const kernelArea = kernelSide ** 2;
  const patchWidth = image.channels * kernelArea;
  let rows = image.data;
  if (kernelSide !== 1) {
    const patches = program.allocate(`${name}-patches`, side ** 2 * patchWidth, 'float32');
    program.kernel(
      patches.name,
      {source: image.data},
      {patches},
      patches.length,
      /* wgsl */ `
      let pixel = index / ${patchWidth}u;
      let tap = index % ${kernelArea}u;
      let channel = index / ${kernelArea}u % ${image.channels}u;
      let column = i32(pixel % ${side}u * ${stride}u + tap % ${kernelSide}u) - ${padding};
      let row = i32(pixel / ${side}u * ${stride}u + tap / ${kernelSide}u) - ${padding};
      var value = 0.0;
      if (column >= 0 && row >= 0 && column < ${image.side} && row < ${image.side}) {
        let sourcePixel = u32(row) * ${image.side}u + u32(column);
        value = source[sourceOffset + sourcePixel * ${image.channels}u + channel];
      }
      patches[patchesOffset + index] = value;
    `
    );
    rows = patches;
  }
  // Register the checkpoint's spatial axes before the affine helper flattens them.
  program.weight(`${name}.weight`, [channels, image.channels, kernelSide, kernelSide], 'transpose');
  const data = projectMobileSAM(program, name, rows, side ** 2, patchWidth, channels);
  return {side, channels, data};
}

export function applySAM2Gelu(program: MobileSAMProgram, name: string, data: MobileSAMTensor) {
  program.kernel(
    name,
    {},
    {destination: data},
    data.length,
    /* wgsl */ `
    destination[destinationOffset + index] = gelu(destination[destinationOffset + index]);
  `,
    {declarations: DEPTH_GELU_WGSL}
  );
}

export function findSAM2InvalidWords(
  program: MobileSAMProgram,
  name: string,
  source: MobileSAMTensor,
  maximumMagnitude?: number
) {
  const flags = program.allocate(
    `${name}-flags`,
    Math.ceil(source.length / VALIDATION_TILE_WORDS),
    'uint32'
  );
  program.kernel(
    flags.name,
    {source},
    {flags},
    flags.length,
    /* wgsl */ `
    let start = index * ${VALIDATION_TILE_WORDS}u;
    let count = min(${VALIDATION_TILE_WORDS}u, ${source.length}u - start);
    var invalidWord = false;
    for (var offset = 0u; offset < count; offset++) {
      let value = source[sourceOffset + start + offset];
      if (!finite(value) ${maximumMagnitude === undefined ? '' : `|| abs(value) > ${maximumMagnitude.toExponential()}`}) {
        invalidWord = true;
        break;
      }
    }
    flags[flagsOffset + index] = u32(invalidWord);
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  return program.reduce(`${name}-invalid`, flags);
}

export function findSAM2InvalidWeights(program: MobileSAMProgram) {
  return [...program.weightGroups].map(
    ([name, group]) =>
      ({
        value: findSAM2InvalidWords(program, `validate-weights-${name}`, group),
        expected: 0
      }) as const
  );
}

export type SAM2CompletionCheck = {value: MobileSAMTensor<'uint32'>; expected: 0 | 1};

/** Fold both failure flags and positive certificates without binding a caller output for reads. */
export function combineSAM2Completion(
  program: MobileSAMProgram,
  name: string,
  checks: readonly SAM2CompletionCheck[]
): MobileSAMTensor<'uint32'> {
  const combine = (group: readonly SAM2CompletionCheck[], suffix: string) => {
    const destination = program.allocate(`${name}${suffix}`, 1, 'uint32');
    const reads = Object.fromEntries(group.map(({value}, index) => [`check${index}`, value]));
    const criteria = group.map(
      ({expected}, index) => `check${index}[check${index}Offset] == ${expected}u`
    );
    program.kernel(
      destination.name,
      reads,
      {destination},
      1,
      /* wgsl */ `
      destination[destinationOffset] = u32(${criteria.join(' && ')});
    `
    );
    return destination;
  };
  let current = checks;
  for (let level = 0; current.length > COMPLETION_CHECKS_PER_NODE; level++) {
    const partials: SAM2CompletionCheck[] = [];
    for (let first = 0; first < current.length; first += COMPLETION_CHECKS_PER_NODE) {
      const group = current.slice(first, first + COMPLETION_CHECKS_PER_NODE);
      partials.push({value: combine(group, `-${level}-${first}`), expected: 1});
    }
    current = partials;
  }
  return combine(current, '');
}

export function publishSAM2Completion(
  program: MobileSAMProgram,
  complete: MobileSAMTensor<'uint32'>
) {
  const destination = mobileSAMPort('output.status.complete', 1, 'uint32');
  program.kernel(
    'publish-complete',
    {complete},
    {destination},
    1,
    /* wgsl */ `
    destination[destinationOffset] = complete[completeOffset];
  `
  );
}

export function publishSAM2Tensor(
  program: MobileSAMProgram,
  name: string,
  source: MobileSAMTensor,
  complete: MobileSAMTensor<'uint32'>
) {
  const destination = mobileSAMPort(name, source.length, 'float32');
  program.kernel(
    `publish-${source.name}`,
    {source, complete},
    {destination},
    source.length,
    /* wgsl */ `
    destination[destinationOffset + index] =
      select(missing(), source[sourceOffset + index], complete[completeOffset] == 1u);
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
}
