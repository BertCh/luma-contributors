// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeInverseRealFourierTransform,
  computeRealFourierTransform,
  createRealFourierTransformPlan,
  getNextPowerOfTwo
} from './fourier-transform';
import type {RealFourierTransformPlan} from './fourier-transform';

function validateBlockSize(blockSize: number): void {
  if (!Number.isSafeInteger(blockSize) || blockSize < 1) {
    throw new RangeError('Convolution block size must be a positive integer sample count.');
  }
}

/**
 * Returns full linear convolution in samples using FFT overlap-add. By default the block length
 * is the next power of two of the impulse length, capped at the next power of two of the input
 * length. An empty input or impulse produces an empty result.
 */
export function convolveSignals(
  signal: ArrayLike<number>,
  impulseResponse: ArrayLike<number>,
  options: {blockSize?: number} = {}
): Float32Array {
  const blockSize =
    options.blockSize ?? getNextPowerOfTwo(Math.min(signal.length, impulseResponse.length));
  validateBlockSize(blockSize);
  if (signal.length === 0 || impulseResponse.length === 0) {
    return new Float32Array(0);
  }
  const plan = createRealFourierTransformPlan(
    Math.max(2, getNextPowerOfTwo(blockSize + impulseResponse.length - 1))
  );
  const block = new Float64Array(blockSize);
  const impulseReal = new Float64Array(plan.binCount);
  const impulseImaginary = new Float64Array(plan.binCount);
  const real = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  const timeDomain = new Float64Array(plan.size);
  const output = new Float64Array(signal.length + impulseResponse.length - 1);
  computeRealFourierTransform(plan, impulseResponse, impulseReal, impulseImaginary);

  for (let start = 0; start < signal.length; start += blockSize) {
    const sampleCount = Math.min(blockSize, signal.length - start);
    for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
      block[sampleIndex] = signal[start + sampleIndex];
    }
    block.fill(0, sampleCount);
    computeRealFourierTransform(plan, block, real, imaginary);
    multiplyAccumulateSpectrum(
      real,
      imaginary,
      impulseReal,
      impulseImaginary,
      real,
      imaginary,
      false
    );
    computeInverseRealFourierTransform(plan, real, imaginary, timeDomain);
    const resultLength = sampleCount + impulseResponse.length - 1;
    for (let sampleIndex = 0; sampleIndex < resultLength; sampleIndex++) {
      output[start + sampleIndex] += timeDomain[sampleIndex];
    }
  }
  return new Float32Array(output);
}

function multiplyAccumulateSpectrum(
  inputReal: Float64Array,
  inputImaginary: Float64Array,
  impulseReal: Float64Array,
  impulseImaginary: Float64Array,
  resultReal: Float64Array,
  resultImaginary: Float64Array,
  accumulate: boolean
): void {
  for (let binIndex = 0; binIndex < resultReal.length; binIndex++) {
    const real = inputReal[binIndex];
    const imaginary = inputImaginary[binIndex];
    const kernelReal = impulseReal[binIndex];
    const kernelImaginary = impulseImaginary[binIndex];
    const productReal = real * kernelReal - imaginary * kernelImaginary;
    const productImaginary = real * kernelImaginary + imaginary * kernelReal;
    resultReal[binIndex] = (accumulate ? resultReal[binIndex] : 0) + productReal;
    resultImaginary[binIndex] = (accumulate ? resultImaginary[binIndex] : 0) + productImaginary;
  }
}

/** Streaming linear convolution using uniform partitions and a frequency-domain delay line. */
export class OverlapAddConvolver {
  /** Sample count of each input/output block and impulse partition. */
  readonly blockSize: number;

  private readonly plan: RealFourierTransformPlan;
  private readonly impulseReal: Float64Array[];
  private readonly impulseImaginary: Float64Array[];
  private readonly historyReal: Float64Array[];
  private readonly historyImaginary: Float64Array[];
  private readonly resultReal: Float64Array;
  private readonly resultImaginary: Float64Array;
  private readonly timeDomain: Float64Array;
  private readonly overlap: Float64Array;
  private writeIndex = 0;
  private historyLength = 0;

  /** Precomputes spectra of impulse partitions, each up to blockSize samples long. */
  constructor(impulseResponse: ArrayLike<number>, blockSize: number) {
    validateBlockSize(blockSize);
    this.blockSize = blockSize;
    this.plan = createRealFourierTransformPlan(Math.max(2, getNextPowerOfTwo(2 * blockSize - 1)));
    const {size, binCount} = this.plan;
    const partitionCount = Math.ceil(impulseResponse.length / blockSize);
    this.impulseReal = [];
    this.impulseImaginary = [];
    this.historyReal = [];
    this.historyImaginary = [];
    this.resultReal = new Float64Array(binCount);
    this.resultImaginary = new Float64Array(binCount);
    this.timeDomain = new Float64Array(size);
    this.overlap = new Float64Array(blockSize - 1);

    const impulseBlock = new Float64Array(blockSize);
    for (let partitionIndex = 0; partitionIndex < partitionCount; partitionIndex++) {
      const start = partitionIndex * blockSize;
      const sampleCount = Math.min(blockSize, impulseResponse.length - start);
      for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
        impulseBlock[sampleIndex] = impulseResponse[start + sampleIndex];
      }
      impulseBlock.fill(0, sampleCount);
      const real = new Float64Array(binCount);
      const imaginary = new Float64Array(binCount);
      computeRealFourierTransform(this.plan, impulseBlock, real, imaginary);
      this.impulseReal.push(real);
      this.impulseImaginary.push(imaginary);
      this.historyReal.push(new Float64Array(binCount));
      this.historyImaginary.push(new Float64Array(binCount));
    }
  }

  /** Processes one exact-size block of PCM samples without allocation. Feed zeros to drain the tail. */
  processBlock(input: Float32Array, output: Float32Array): void {
    const {blockSize, plan, writeIndex, resultReal, resultImaginary, timeDomain, overlap} = this;
    if (input.length !== blockSize || output.length !== blockSize) {
      throw new RangeError('Convolution input and output lengths must equal the block size.');
    }
    const partitionCount = this.impulseReal.length;
    if (partitionCount === 0) {
      output.fill(0);
      return;
    }
    computeRealFourierTransform(
      plan,
      input,
      this.historyReal[writeIndex],
      this.historyImaginary[writeIndex]
    );
    this.historyLength = Math.min(partitionCount, this.historyLength + 1);
    let historyIndex = writeIndex;
    for (let partitionIndex = 0; partitionIndex < this.historyLength; partitionIndex++) {
      multiplyAccumulateSpectrum(
        this.historyReal[historyIndex],
        this.historyImaginary[historyIndex],
        this.impulseReal[partitionIndex],
        this.impulseImaginary[partitionIndex],
        resultReal,
        resultImaginary,
        partitionIndex > 0
      );
      historyIndex = historyIndex === 0 ? partitionCount - 1 : historyIndex - 1;
    }
    this.writeIndex = writeIndex + 1 === partitionCount ? 0 : writeIndex + 1;
    computeInverseRealFourierTransform(plan, resultReal, resultImaginary, timeDomain);
    for (let sampleIndex = 0; sampleIndex < overlap.length; sampleIndex++) {
      output[sampleIndex] = timeDomain[sampleIndex] + overlap[sampleIndex];
      overlap[sampleIndex] = timeDomain[blockSize + sampleIndex];
    }
    output[blockSize - 1] = timeDomain[blockSize - 1];
  }

  /** Clears all prior input and overlapping tail samples while retaining the impulse response. */
  reset(): void {
    this.writeIndex = 0;
    this.historyLength = 0;
    this.overlap.fill(0);
  }
}
