// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Radix-2 complex transform tables for a fixed size in samples, with positive-angle twiddles. */
export interface FourierTransformPlan {
  readonly size: number;
  readonly log2Size: number;
  readonly cosineTable: Float64Array;
  readonly sineTable: Float64Array;
  readonly bitReversalTable: Uint32Array;
}

/** Tests whether a number is a positive, safe integer power of two. */
export function isPowerOfTwo(value: number): boolean {
  return Number.isSafeInteger(value) && value > 0 && 2 ** Math.floor(Math.log2(value)) === value;
}

/** Returns the smallest power of two at least as large as a nonnegative count, with a minimum of 1. */
export function getNextPowerOfTwo(value: number): number {
  if (!Number.isFinite(value) || value < 0 || value > 2 ** 52) {
    throw new RangeError('Count must be finite and between 0 and 2^52.');
  }
  const power = 2 ** Math.max(0, Math.ceil(Math.log2(value)));
  return power < value ? power * 2 : power;
}

/** Precomputes radix-2 tables for a positive power-of-two size in samples. */
export function createFourierTransformPlan(size: number): FourierTransformPlan {
  if (!isPowerOfTwo(size)) {
    throw new RangeError('Fourier transform size must be a positive power of two.');
  }
  if (size > 2 ** 32) {
    throw new RangeError('Fourier transform indices must fit in the 32-bit bit-reversal table.');
  }
  const log2Size = Math.log2(size);
  const cosineTable = new Float64Array(Math.floor(size / 2));
  const sineTable = new Float64Array(cosineTable.length);
  for (let index = 0; index < cosineTable.length; index++) {
    const angle = (2 * Math.PI * index) / size;
    cosineTable[index] = Math.cos(angle);
    sineTable[index] = Math.sin(angle);
  }
  const bitReversalTable = new Uint32Array(size);
  for (let index = 1; index < size; index++) {
    bitReversalTable[index] = (bitReversalTable[index >>> 1] >>> 1) + (index % 2) * (size / 2);
  }
  return {size, log2Size, cosineTable, sineTable, bitReversalTable};
}

function transformComplex(
  plan: FourierTransformPlan,
  real: Float64Array,
  imaginary: Float64Array,
  inverse: boolean
): void {
  const {size, cosineTable, sineTable, bitReversalTable} = plan;
  if (real.length !== size || imaginary.length !== size) {
    throw new RangeError('Complex transform arrays must match the plan size.');
  }
  for (let index = 0; index < size; index++) {
    const reversedIndex = bitReversalTable[index];
    if (reversedIndex > index) {
      const realValue = real[index];
      const imaginaryValue = imaginary[index];
      real[index] = real[reversedIndex];
      imaginary[index] = imaginary[reversedIndex];
      real[reversedIndex] = realValue;
      imaginary[reversedIndex] = imaginaryValue;
    }
  }
  const direction = inverse ? 1 : -1;
  for (let width = 2; width <= size; width *= 2) {
    const halfWidth = width / 2;
    const tableStep = size / width;
    for (let start = 0; start < size; start += width) {
      for (let offset = 0; offset < halfWidth; offset++) {
        const evenIndex = start + offset;
        const oddIndex = evenIndex + halfWidth;
        const cosine = cosineTable[offset * tableStep];
        const sine = direction * sineTable[offset * tableStep];
        const oddReal = real[oddIndex] * cosine - imaginary[oddIndex] * sine;
        const oddImaginary = real[oddIndex] * sine + imaginary[oddIndex] * cosine;
        real[oddIndex] = real[evenIndex] - oddReal;
        imaginary[oddIndex] = imaginary[evenIndex] - oddImaginary;
        real[evenIndex] += oddReal;
        imaginary[evenIndex] += oddImaginary;
      }
    }
  }
  if (inverse) {
    for (let index = 0; index < size; index++) {
      real[index] /= size;
      imaginary[index] /= size;
    }
  }
}

/** Computes the unscaled forward DFT in place, with exponent −2πikn/N and bins in natural order. */
export function computeFourierTransform(
  plan: FourierTransformPlan,
  real: Float64Array,
  imaginary: Float64Array
): void {
  transformComplex(plan, real, imaginary, false);
}

/** Computes the inverse DFT in place, with exponent +2πikn/N and amplitude scaling 1/N. */
export function computeInverseFourierTransform(
  plan: FourierTransformPlan,
  real: Float64Array,
  imaginary: Float64Array
): void {
  transformComplex(plan, real, imaginary, true);
}

/** Reusable real transform of `size` samples, with bins from DC through Nyquist and mutable scratch. */
export interface RealFourierTransformPlan {
  readonly size: number;
  readonly binCount: number;
  /** @internal Half-size transform of the interleaved even and odd samples. */
  readonly packedPlan: FourierTransformPlan;
  /** @internal Real parts of the packed complex transform. */
  readonly packedReal: Float64Array;
  /** @internal Imaginary parts of the packed complex transform. */
  readonly packedImaginary: Float64Array;
  /** @internal Cosines of the full-size unpacking angles. */
  readonly cosineTable: Float64Array;
  /** @internal Sines of the full-size unpacking angles. */
  readonly sineTable: Float64Array;
}

/** Creates scratch and tables for a power-of-two real size of at least two samples. */
export function createRealFourierTransformPlan(size: number): RealFourierTransformPlan {
  if (size < 2 || !isPowerOfTwo(size)) {
    throw new RangeError('Real Fourier transform size must be a power of two of at least two.');
  }
  const packedSize = size / 2;
  const packedPlan = createFourierTransformPlan(packedSize);
  const cosineTable = new Float64Array(packedSize);
  const sineTable = new Float64Array(packedSize);
  for (let index = 0; index < packedSize; index++) {
    const angle = (2 * Math.PI * index) / size;
    cosineTable[index] = Math.cos(angle);
    sineTable[index] = Math.sin(angle);
  }
  return {
    size,
    binCount: packedSize + 1,
    packedPlan,
    packedReal: new Float64Array(packedSize),
    packedImaginary: new Float64Array(packedSize),
    cosineTable,
    sineTable
  };
}

/** Writes unscaled DFT bins from DC through Nyquist, zero-padding short real inputs in samples. */
export function computeRealFourierTransform(
  plan: RealFourierTransformPlan,
  input: ArrayLike<number>,
  outputReal: Float64Array,
  outputImaginary: Float64Array
): void {
  const {size, binCount, packedPlan, packedReal, packedImaginary, cosineTable, sineTable} = plan;
  const inputLength = input.length;
  if (inputLength > size || outputReal.length < binCount || outputImaginary.length < binCount) {
    throw new RangeError('Real transform input or output length does not fit the plan.');
  }
  const packedSize = packedPlan.size;
  for (let index = 0; index < packedSize; index++) {
    const sampleIndex = 2 * index;
    packedReal[index] = sampleIndex < inputLength ? input[sampleIndex] : 0;
    packedImaginary[index] = sampleIndex + 1 < inputLength ? input[sampleIndex + 1] : 0;
  }
  computeFourierTransform(packedPlan, packedReal, packedImaginary);
  outputReal[0] = packedReal[0] + packedImaginary[0];
  outputReal[packedSize] = packedReal[0] - packedImaginary[0];
  outputImaginary[0] = 0;
  outputImaginary[packedSize] = 0;
  for (let binIndex = 1; binIndex < packedSize; binIndex++) {
    // Separate the even and odd DFTs using the conjugate of the reflected packed bin.
    const reflectedIndex = packedSize - binIndex;
    const evenReal = (packedReal[binIndex] + packedReal[reflectedIndex]) / 2;
    const evenImaginary = (packedImaginary[binIndex] - packedImaginary[reflectedIndex]) / 2;
    const oddReal = (packedImaginary[binIndex] + packedImaginary[reflectedIndex]) / 2;
    const oddImaginary = (packedReal[reflectedIndex] - packedReal[binIndex]) / 2;
    const cosine = cosineTable[binIndex];
    const sine = sineTable[binIndex];
    outputReal[binIndex] = evenReal + cosine * oddReal + sine * oddImaginary;
    outputImaginary[binIndex] = evenImaginary + cosine * oddImaginary - sine * oddReal;
  }
}

/** Reconstructs real samples with a 1/N inverse DFT from bins DC through Nyquist. */
export function computeInverseRealFourierTransform(
  plan: RealFourierTransformPlan,
  inputReal: Float64Array,
  inputImaginary: Float64Array,
  output: Float64Array | Float32Array
): void {
  const {size, binCount, packedPlan, packedReal, packedImaginary, cosineTable, sineTable} = plan;
  if (output.length < size || inputReal.length < binCount || inputImaginary.length < binCount) {
    throw new RangeError('Inverse real transform input or output length does not fit the plan.');
  }
  const packedSize = packedPlan.size;
  packedReal[0] = (inputReal[0] + inputReal[packedSize]) / 2;
  packedImaginary[0] = (inputReal[0] - inputReal[packedSize]) / 2;
  for (let binIndex = 1; binIndex < packedSize; binIndex++) {
    // Divide the odd contribution by its forward twiddle, then pack even + i·odd.
    const reflectedIndex = packedSize - binIndex;
    const evenReal = (inputReal[binIndex] + inputReal[reflectedIndex]) / 2;
    const evenImaginary = (inputImaginary[binIndex] - inputImaginary[reflectedIndex]) / 2;
    const differenceReal = (inputReal[binIndex] - inputReal[reflectedIndex]) / 2;
    const differenceImaginary = (inputImaginary[binIndex] + inputImaginary[reflectedIndex]) / 2;
    const cosine = cosineTable[binIndex];
    const sine = sineTable[binIndex];
    packedReal[binIndex] = evenReal - (sine * differenceReal + cosine * differenceImaginary);
    packedImaginary[binIndex] =
      evenImaginary + cosine * differenceReal - sine * differenceImaginary;
  }
  computeInverseFourierTransform(packedPlan, packedReal, packedImaginary);
  for (let index = 0; index < packedSize; index++) {
    output[2 * index] = packedReal[index];
    output[2 * index + 1] = packedImaginary[index];
  }
}
