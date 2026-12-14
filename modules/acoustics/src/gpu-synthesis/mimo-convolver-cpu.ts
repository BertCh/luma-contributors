// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  type FourierTransformPlan,
  createFourierTransformPlan,
  isPowerOfTwo
} from '../signal-processing/fourier-transform';
import {SYNTHESIS_BLOCK_FRAMES} from './gpu-synthesis-types';
import type {MimoConvolver, MimoConvolverSpec, PreparedMimoConvolver} from './mimo-convolver-types';

const CONVOLVER_ID = 'mimo-convolver';
const PARTITIONS_PER_TILE = 32;
const round = Math.fround;

/** Packs nonempty responses into float32 spectra and builds the sparse, output-major routing table. */
export function prepareMimoConvolver(
  spec: MimoConvolverSpec,
  blockFrames = SYNTHESIS_BLOCK_FRAMES
): PreparedMimoConvolver {
  const {inputCount, outputCount, responses} = spec;
  validateCapacity(CONVOLVER_ID, 'inputCount', inputCount);
  validateCapacity(CONVOLVER_ID, 'outputCount', outputCount);
  validateRequirement(
    CONVOLVER_ID,
    isPowerOfTwo(blockFrames),
    'blockFrames must be a positive power of two'
  );
  const offsets = new Uint32Array(outputCount + 1);
  const tiles: number[] = [];
  const routes: {response: Float32Array; partitionCount: number}[] = [];
  let partitionCount = 1;
  let spectrumPartitionCount = 0;
  for (let outputIndex = 0; outputIndex < outputCount; outputIndex++) {
    offsets[outputIndex] = tiles.length / 4;
    for (let inputIndex = 0; inputIndex < inputCount; inputIndex++) {
      const response = responses[inputIndex]?.[outputIndex];
      if (!response?.length) continue;
      const routePartitions = Math.ceil(response.length / blockFrames);
      routes.push({response, partitionCount: routePartitions});
      for (let delay = 0; delay < routePartitions; delay += PARTITIONS_PER_TILE) {
        tiles.push(
          inputIndex,
          delay,
          spectrumPartitionCount + delay,
          Math.min(PARTITIONS_PER_TILE, routePartitions - delay)
        );
      }
      partitionCount = Math.max(partitionCount, routePartitions);
      spectrumPartitionCount += routePartitions;
    }
  }
  const tileCount = tiles.length / 4;
  offsets[outputCount] = tileCount;
  const routing = new Uint32Array(offsets.length + tiles.length);
  routing.set(offsets);
  routing.set(tiles, offsets.length);

  const binCount = blockFrames + 1;
  validateCapacity(
    CONVOLVER_ID,
    'response spectral float count',
    2 * spectrumPartitionCount * binCount,
    0,
    0xffffffff
  );
  const spectra = new Float32Array(Math.max(2, 2 * spectrumPartitionCount * binCount));
  const transformPlan = createFourierTransformPlan(2 * blockFrames);
  const transform = new Float32Array(2 * transformPlan.size);
  let spectrumOffset = 0;
  for (const route of routes) {
    for (let partition = 0; partition < route.partitionCount; partition++) {
      transform.fill(0);
      const start = partition * blockFrames;
      const frameCount = Math.min(blockFrames, route.response.length - start);
      for (let frame = 0; frame < frameCount; frame++) {
        transform[2 * frame] = route.response[start + frame];
      }
      transformFloat32(transformPlan, transform, false);
      spectra.set(transform.subarray(0, 2 * binCount), spectrumOffset);
      spectrumOffset += 2 * binCount;
    }
  }
  return {
    layout: Object.freeze({
      blockFrames,
      inputCount,
      outputCount,
      partitionCount,
      spectrumPartitionCount,
      tileCount
    }),
    routing,
    spectra
  };
}

/** Checks the channel counts and frame lengths of one producer block before advancing state. @internal */
export function validateMimoConvolverBlock(
  inputs: readonly Float32Array[],
  outputs: Float32Array[],
  inputCount: number,
  outputCount: number,
  blockFrames: number
): void {
  if (inputs.length !== inputCount || outputs.length !== outputCount) {
    throw new RangeError(
      `${CONVOLVER_ID} expected ${inputCount} input and ${outputCount} output channels`
    );
  }
  for (let channel = 0; channel < inputCount; channel++) {
    if (inputs[channel]?.length !== blockFrames) {
      throw new RangeError(
        `${CONVOLVER_ID} input channel ${channel} must contain ${blockFrames} frames`
      );
    }
  }
  for (let channel = 0; channel < outputCount; channel++) {
    if (outputs[channel]?.length !== blockFrames) {
      throw new RangeError(
        `${CONVOLVER_ID} output channel ${channel} must contain ${blockFrames} frames`
      );
    }
  }
}

/** Creates a synchronous float32 CPU twin processing producer blocks of 512 frames. */
export function createCPUMimoConvolver(spec: MimoConvolverSpec): MimoConvolver {
  let state: ReturnType<typeof createMimoConvolverCPUState> | undefined =
    createMimoConvolverCPUState(spec);
  const {layout, transformPlan} = state;
  const {inputCount, outputCount, blockFrames, partitionCount} = layout;
  const binCount = blockFrames + 1;
  const spectrumStride = 2 * binCount;
  let slot = 0;
  let completedBlocks = 0;

  function process(inputs: readonly Float32Array[], outputs: Float32Array[]): void {
    if (!state) throw new Error(`${CONVOLVER_ID} has been destroyed`);
    const {routing, spectra, transform, previousInput, delayLine} = state;
    validateMimoConvolverBlock(inputs, outputs, inputCount, outputCount, blockFrames);
    for (let inputIndex = 0; inputIndex < inputCount; inputIndex++) {
      const input = inputs[inputIndex];
      const inputOffset = inputIndex * blockFrames;
      for (let frame = 0; frame < blockFrames; frame++) {
        transform[2 * frame] = completedBlocks === 0 ? 0 : previousInput[inputOffset + frame];
        transform[2 * (frame + blockFrames)] = input[frame];
        transform[2 * frame + 1] = 0;
        transform[2 * (frame + blockFrames) + 1] = 0;
      }
      previousInput.set(input, inputOffset);
      transformFloat32(transformPlan, transform, false);
      const delayOffset = (inputIndex * partitionCount + slot) * spectrumStride;
      for (let index = 0; index < spectrumStride; index++) {
        delayLine[delayOffset + index] = transform[index];
      }
    }

    for (let outputIndex = 0; outputIndex < outputCount; outputIndex++) {
      for (let bin = 0; bin < binCount; bin++) {
        let real = 0;
        let imaginary = 0;
        for (let tile = routing[outputIndex]; tile < routing[outputIndex + 1]; tile++) {
          const routeOffset = outputCount + 1 + 4 * tile;
          const inputIndex = routing[routeOffset];
          const firstDelay = routing[routeOffset + 1];
          const firstPartition = routing[routeOffset + 2];
          const validCount = Math.min(
            routing[routeOffset + 3],
            Math.max(0, completedBlocks + 1 - firstDelay)
          );
          let delaySlot = (slot + partitionCount - firstDelay) % partitionCount;
          let partialReal = 0;
          let partialImaginary = 0;
          for (let partition = 0; partition < validCount; partition++) {
            const responseIndex = (firstPartition + partition) * spectrumStride + 2 * bin;
            const delayIndex = (inputIndex * partitionCount + delaySlot) * spectrumStride + 2 * bin;
            const responseReal = spectra[responseIndex];
            const responseImaginary = spectra[responseIndex + 1];
            const inputReal = delayLine[delayIndex];
            const inputImaginary = delayLine[delayIndex + 1];
            partialReal = round(
              partialReal +
                round(round(responseReal * inputReal) - round(responseImaginary * inputImaginary))
            );
            partialImaginary = round(
              partialImaginary +
                round(round(responseReal * inputImaginary) + round(responseImaginary * inputReal))
            );
            delaySlot = delaySlot === 0 ? partitionCount - 1 : delaySlot - 1;
          }
          real = round(real + partialReal);
          imaginary = round(imaginary + partialImaginary);
        }
        transform[2 * bin] = real;
        transform[2 * bin + 1] = bin === 0 || bin === blockFrames ? 0 : imaginary;
        if (bin > 0 && bin < blockFrames) {
          const reflected = transformPlan.size - bin;
          transform[2 * reflected] = real;
          transform[2 * reflected + 1] = -imaginary;
        }
      }
      transformFloat32(transformPlan, transform, true);
      const output = outputs[outputIndex];
      for (let frame = 0; frame < blockFrames; frame++) {
        output[frame] = transform[2 * (blockFrames + frame)];
      }
    }
    slot = (slot + 1) % partitionCount;
    completedBlocks = Math.min(completedBlocks + 1, partitionCount);
  }

  return {
    spec,
    process,
    reset() {
      slot = 0;
      completedBlocks = 0;
    },
    destroy() {
      state = undefined;
    }
  };
}

function createMimoConvolverCPUState(spec: MimoConvolverSpec) {
  const prepared = prepareMimoConvolver(spec);
  const {blockFrames, inputCount, partitionCount} = prepared.layout;
  const transformPlan = createFourierTransformPlan(2 * blockFrames);
  return {
    ...prepared,
    transformPlan,
    transform: new Float32Array(2 * transformPlan.size),
    previousInput: new Float32Array(inputCount * blockFrames),
    delayLine: new Float32Array(2 * inputCount * partitionCount * (blockFrames + 1))
  };
}

function transformFloat32(
  plan: FourierTransformPlan,
  values: Float32Array,
  inverse: boolean
): void {
  const {size, bitReversalTable, cosineTable, sineTable} = plan;
  for (let index = 0; index < size; index++) {
    const reversed = bitReversalTable[index];
    if (reversed > index) {
      const real = values[2 * index];
      const imaginary = values[2 * index + 1];
      values[2 * index] = values[2 * reversed];
      values[2 * index + 1] = values[2 * reversed + 1];
      values[2 * reversed] = real;
      values[2 * reversed + 1] = imaginary;
    }
  }
  for (let width = 2; width <= size; width *= 2) {
    const halfWidth = width / 2;
    const tableStep = size / width;
    for (let start = 0; start < size; start += width) {
      for (let offset = 0; offset < halfWidth; offset++) {
        const even = 2 * (start + offset);
        const odd = even + width;
        const cosine = round(cosineTable[offset * tableStep]);
        const sine = round((inverse ? 1 : -1) * sineTable[offset * tableStep]);
        const rotatedReal = round(round(values[odd] * cosine) - round(values[odd + 1] * sine));
        const rotatedImaginary = round(round(values[odd] * sine) + round(values[odd + 1] * cosine));
        const firstReal = values[even];
        const firstImaginary = values[even + 1];
        values[even] = firstReal + rotatedReal;
        values[even + 1] = firstImaginary + rotatedImaginary;
        values[odd] = firstReal - rotatedReal;
        values[odd + 1] = firstImaginary - rotatedImaginary;
      }
    }
  }
  if (inverse) {
    for (let index = 0; index < values.length; index++) values[index] /= size;
  }
}
