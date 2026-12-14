// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MimoConvolverLayout} from './mimo-convolver-types';

/** Generates the kernels around the batched FFT and inverse FFT for one block. @internal */
export function getMimoConvolverShaders(layout: MimoConvolverLayout) {
  const {blockFrames, outputCount, partitionCount, tileCount} = layout;
  const binCount = blockFrames + 1;
  const transformLength = 2 * blockFrames;
  return {
    gather: /* wgsl */ `
let frame = index % ${blockFrames}u;
let inputIndex = index / ${blockFrames}u;
let olderSample = select(previousInput[previousInputOffset + index], 0.0, clock[clockOffset + 1u] == 0u);
let sample = inputs[inputsOffset + index];
let transformIndex = windowedOffset + 2u * (inputIndex * ${transformLength}u + frame);
windowed[transformIndex] = olderSample;
windowed[transformIndex + 1u] = 0.0;
windowed[transformIndex + ${2 * blockFrames}u] = sample;
windowed[transformIndex + ${2 * blockFrames + 1}u] = 0.0;
previousInput[previousInputOffset + index] = sample;
`,
    store: /* wgsl */ `
let inputIndex = index / ${binCount}u;
let bin = index % ${binCount}u;
let transformIndex = transformedOffset + 2u * (inputIndex * ${transformLength}u + bin);
let slot = clock[clockOffset];
let delayIndex = delayLineOffset + 2u * ((inputIndex * ${partitionCount}u + slot) * ${binCount}u + bin);
delayLine[delayIndex] = transformed[transformIndex];
delayLine[delayIndex + 1u] = transformed[transformIndex + 1u];
`,
    multiply: /* wgsl */ `
let tile = index / ${binCount}u;
let bin = index % ${binCount}u;
let routeIndex = routingOffset + ${outputCount + 1}u + 4u * tile;
let inputIndex = routing[routeIndex];
let firstDelay = routing[routeIndex + 1u];
let firstPartition = routing[routeIndex + 2u];
let available = clock[clockOffset + 1u] + 1u;
let validCount = min(routing[routeIndex + 3u], available - min(available, firstDelay));
var delaySlot = (clock[clockOffset] + ${partitionCount}u - firstDelay) % ${partitionCount}u;
var sumReal = 0.0;
var sumImaginary = 0.0;
for (var partitionIndex = 0u; partitionIndex < validCount; partitionIndex++) {
  let responseIndex = spectraOffset + 2u * ((firstPartition + partitionIndex) * ${binCount}u + bin);
  let delayIndex = delayLineOffset + 2u * ((inputIndex * ${partitionCount}u + delaySlot) * ${binCount}u + bin);
  let responseReal = spectra[responseIndex];
  let responseImaginary = spectra[responseIndex + 1u];
  let inputReal = delayLine[delayIndex];
  let inputImaginary = delayLine[delayIndex + 1u];
  sumReal += responseReal * inputReal - responseImaginary * inputImaginary;
  sumImaginary += responseReal * inputImaginary + responseImaginary * inputReal;
  delaySlot = select(delaySlot - 1u, ${partitionCount - 1}u, delaySlot == 0u);
}
partials[partialsOffset + 2u * index] = sumReal;
partials[partialsOffset + 2u * index + 1u] = sumImaginary;
`,
    sum:
      tileCount === 0
        ? /* wgsl */ `
summed[summedOffset + 2u * index] = 0.0;
summed[summedOffset + 2u * index + 1u] = 0.0;
`
        : /* wgsl */ `
let outputIndex = index / ${binCount}u;
let bin = index % ${binCount}u;
let end = routing[routingOffset + outputIndex + 1u];
var sumReal = 0.0;
var sumImaginary = 0.0;
for (var tile = routing[routingOffset + outputIndex]; tile < end; tile++) {
  let partialIndex = partialsOffset + 2u * (tile * ${binCount}u + bin);
  sumReal += partials[partialIndex];
  sumImaginary += partials[partialIndex + 1u];
}
let outputBase = summedOffset + 2u * outputIndex * ${transformLength}u;
summed[outputBase + 2u * bin] = sumReal;
let isEndpoint = bin == 0u || bin == ${blockFrames}u;
summed[outputBase + 2u * bin + 1u] = select(sumImaginary, 0.0, isEndpoint);
if (!isEndpoint) {
  let reflectedBin = ${transformLength}u - bin;
  summed[outputBase + 2u * reflectedBin] = sumReal;
  summed[outputBase + 2u * reflectedBin + 1u] = -sumImaginary;
}
`,
    scatter: /* wgsl */ `
let outputIndex = index / ${blockFrames}u;
let frame = index % ${blockFrames}u;
let transformIndex = timeDomainOffset + 2u * (outputIndex * ${transformLength}u + ${blockFrames}u + frame);
outputs[outputsOffset + index] = timeDomain[transformIndex];
if (index == 0u) {
  clock[clockOffset] = (clock[clockOffset] + 1u) % ${partitionCount}u;
  clock[clockOffset + 1u] = min(clock[clockOffset + 1u] + 1u, ${partitionCount}u);
}
`
  };
}
