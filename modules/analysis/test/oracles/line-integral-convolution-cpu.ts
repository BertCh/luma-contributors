// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  sampleFieldOnCPU,
  type FieldRaster
} from '../../src/raster-analysis/vector-field-common/vector-field-sampling';
import {getPhilox4x32, getPhiloxUnitFloat} from '../../src/analysis-core/kernels/philox-random';
import {LINE_INTEGRAL_CONVOLUTION_NOISE_PURPOSE} from '../../src/raster-analysis/flow-texture/line-integral-convolution-parameters';

// Greatest float32 component below sqrt(maxFloat32 / 2), expressed as a significand.
const GUARANTEED_UNSCALED_VELOCITY_COMPONENT = 0xb504f2 * 2 ** 40;

/** Result of {@link convolveLineIntegralOnCPU}. */
export type LineIntegralConvolutionCPUResult = {
  /** Row-major LIC values in `[0, 1]`, NaN where the pixel centre has no field data. */
  values: Float32Array;
  /** Field speed at each pixel centre, NaN where it has no field data. */
  speeds: Float32Array;
  /** Row-major white noise in `[0, 1)`. */
  noise: Float32Array;
};

/** Represent a finite binary32 value as an exact integer in units of 2^-149. */
export function getLICBinary32Units(value: number): bigint {
  const [bits] = new Uint32Array(Float32Array.of(value).buffer);
  const exponent = (bits >>> 23) & 0xff;
  const fraction = bits & 0x007fffff;
  const magnitude =
    BigInt(exponent ? fraction + 0x00800000 : fraction) << BigInt(Math.max(0, exponent - 1));
  return bits >>> 31 ? -magnitude : magnitude;
}

/** White noise of output pixel `(column, row)`: Philox `((column, row, 0, 0), (seed, 1)).x`. */
export function getLineIntegralConvolutionNoise(column: number, row: number, seed: number): number {
  return getPhiloxUnitFloat(
    getPhilox4x32([column, row, 0, 0], [seed, LINE_INTEGRAL_CONVOLUTION_NOISE_PURPOSE])[0]
  );
}

/** Kernel weight of signed step `step`: a Hann window times the optional animated ripple. */
export function getLineIntegralConvolutionWeight(
  step: number,
  stepCount: number,
  phase: number,
  period: number
): number {
  const window = 0.5 * (1 + Math.cos((Math.PI * step) / (stepCount + 1)));
  const ripple = period > 0 ? 0.5 * (1 + Math.cos(2 * Math.PI * (step / period - phase))) : 1;
  return window * ripple;
}

/**
 * CPU oracle of `GPULineIntegralConvolution`.
 *
 * Mirrors the WGSL control flow with BigInt differences of products on cancellation-sensitive
 * steps. Values differ from the GPU by transcendental and
 * normalisation rounding, which can occasionally move a streamline sample into a neighbouring
 * pixel near a pixel edge. RK2 state stays in output-cell coordinates; velocity samples map
 * those cells into the field grid, and noise lookup floors the output-cell landing.
 *
 * @param field Packed vector field.
 * @param width Output width in pixels.
 * @param height Output height in pixels.
 * @param stepCount Steps per direction `L`.
 * @param parameters Float parameters from `getGPULineIntegralConvolutionParameterValues`.
 * @param seed Noise seed.
 * @param pixelInterpretation Output grid pixel interpretation.
 */
export function convolveLineIntegralOnCPU(
  field: FieldRaster,
  width: number,
  height: number,
  stepCount: number,
  parameters: ArrayLike<number>,
  seed: number,
  pixelInterpretation: 'area' | 'point' = 'area'
): LineIntegralConvolutionCPUResult {
  const fround = Math.fround;
  const originX = fround(parameters[4]);
  const originY = fround(parameters[5]);
  // Sample displacements from the output origin, never a rounded world centre.
  const fieldExtent = [
    fround(fround(parameters[0]) - originX),
    fround(fround(parameters[1]) - originY),
    fround(parameters[2]),
    fround(parameters[3])
  ];
  const columnX = parameters[6];
  const rowY = parameters[7];
  const rowX = parameters[12];
  const columnY = parameters[13];
  const determinant = parameters[14];
  const scaledInverse = parameters[15] === 1;
  const axisAligned = rowX === 0 && columnY === 0;
  const pixelOffset = pixelInterpretation === 'point' ? 0.5 : 0;
  const stepLength = fround(parameters[8]);
  type DirectionComponent = {fraction: number; exponent: number};
  const getDirectionComponent = (value: number, exponent = 0): DirectionComponent => {
    if (value === 0) return {fraction: 0, exponent: -512};
    const power = Math.floor(Math.log2(Math.abs(value))) + 1;
    return {fraction: value * 2 ** -power, exponent: exponent + power};
  };
  const divideDirectionComponent = (flow: DirectionComponent, axis: DirectionComponent) =>
    getDirectionComponent(fround(flow.fraction / axis.fraction), flow.exponent - axis.exponent);
  const scaleDirectionComponent = (component: DirectionComponent, exponent: number) =>
    fround(component.fraction * 2 ** (component.exponent - exponent));
  const hasDirectionCancellation = (first: number, second: number) =>
    first !== 0 &&
    second !== 0 &&
    first < 0 === second < 0 &&
    Math.abs(first - second) <= Math.abs(first) * 2 ** -20;
  const getAdjugateComponent = (
    firstFlow: number,
    firstAxis: number,
    secondFlow: number,
    secondAxis: number
  ) => {
    const firstFlowParts = getDirectionComponent(firstFlow);
    const firstAxisParts = getDirectionComponent(firstAxis);
    const secondFlowParts = getDirectionComponent(secondFlow);
    const secondAxisParts = getDirectionComponent(secondAxis);
    const first = getDirectionComponent(
      fround(firstFlowParts.fraction * firstAxisParts.fraction),
      firstFlowParts.exponent + firstAxisParts.exponent
    );
    const second = getDirectionComponent(
      fround(secondFlowParts.fraction * secondAxisParts.fraction),
      secondFlowParts.exponent + secondAxisParts.exponent
    );
    const exponent = Math.max(first.exponent, second.exponent);
    const alignedFirst = scaleDirectionComponent(first, exponent);
    const alignedSecond = scaleDirectionComponent(second, exponent);
    if (hasDirectionCancellation(alignedFirst, alignedSecond)) {
      // Use a single fixed radix point for both products, independent of shader word alignment.
      const exact =
        getLICBinary32Units(firstFlow) * getLICBinary32Units(firstAxis) -
        getLICBinary32Units(secondFlow) * getLICBinary32Units(secondAxis);
      const component = getDirectionComponent(Number(exact) * 2 ** -298);
      return getDirectionComponent(fround(component.fraction), component.exponent);
    }
    return getDirectionComponent(fround(alignedFirst - alignedSecond), exponent);
  };
  const normalizeStep = (pixelX: number, pixelY: number): [number, number] => {
    const scale = fround(stepLength / getSpeed([pixelX, pixelY]));
    return [fround(scale * pixelX), fround(scale * pixelY)];
  };
  const normalizeScaledStep = (
    column: DirectionComponent,
    row: DirectionComponent,
    orientation: number
  ): [number, number] => {
    if (column.fraction === 0 && row.fraction === 0) return [0, 0];
    const exponent = Math.max(column.exponent, row.exponent);
    return normalizeStep(
      orientation * scaleDirectionComponent(column, exponent),
      orientation * scaleDirectionComponent(row, exponent)
    );
  };
  const needsScaledSpeed = ([velocityX, velocityY]: [number, number]) => {
    const largest = Math.max(Math.abs(velocityX), Math.abs(velocityY));
    if (largest === 0 || !Number.isFinite(largest)) return false;
    if (largest < 2 ** -63) return true;
    const smallest = Math.min(Math.abs(velocityX), Math.abs(velocityY));
    if (smallest < 2 ** -63 && smallest * 2 ** 13 >= largest) return true;
    if (largest <= GUARANTEED_UNSCALED_VELOCITY_COMPONENT) return false;
    if (largest >= 2 ** 64) return true;
    const boundedX = velocityX * 2 ** -64;
    const boundedY = velocityY * 2 ** -64;
    return fround(fround(boundedX * boundedX) + fround(boundedY * boundedY)) > 1 - 2 ** -22;
  };
  // Convert the signed world velocity to output cells and normalize to stepLength pixels.
  const getStepVector = ([flowX, flowY, speed]: [number, number, number]): [number, number] => {
    if (scaledInverse || needsScaledSpeed([flowX, flowY])) {
      if (axisAligned) {
        return normalizeScaledStep(
          divideDirectionComponent(getDirectionComponent(flowX), getDirectionComponent(columnX)),
          divideDirectionComponent(getDirectionComponent(flowY), getDirectionComponent(rowY)),
          1
        );
      }
      return normalizeScaledStep(
        getAdjugateComponent(flowX, rowY, flowY, rowX),
        getAdjugateComponent(flowY, columnX, flowX, columnY),
        scaledInverse ? determinant : Math.sign(determinant)
      );
    }
    const directionX = fround(flowX / speed);
    const directionY = fround(flowY / speed);
    if (axisAligned) {
      return normalizeStep(fround(directionX / columnX), fround(directionY / rowY));
    }
    const firstColumn = fround(directionX * rowY);
    const secondColumn = fround(directionY * rowX);
    const firstRow = fround(directionY * columnX);
    const secondRow = fround(directionX * columnY);
    const columnNumerator = fround(firstColumn - secondColumn);
    const rowNumerator = fround(firstRow - secondRow);
    const columnSuspect = hasDirectionCancellation(firstColumn, secondColumn);
    const rowSuspect = hasDirectionCancellation(firstRow, secondRow);
    if (columnSuspect || rowSuspect) {
      const column = getAdjugateComponent(flowX, rowY, flowY, rowX);
      const row = getAdjugateComponent(flowY, columnX, flowX, columnY);
      if (
        (columnSuspect && (columnNumerator !== 0 || column.fraction !== 0)) ||
        (rowSuspect && (rowNumerator !== 0 || row.fraction !== 0))
      ) {
        return normalizeScaledStep(column, row, Math.sign(determinant));
      }
    }
    return normalizeStep(fround(columnNumerator / determinant), fround(rowNumerator / determinant));
  };
  const minimumSpeed = fround(parameters[9]);
  const phase = fround(parameters[10]);
  const period = fround(parameters[11]);
  const noise = new Float32Array(width * height);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      noise[row * width + column] = getLineIntegralConvolutionNoise(column, row, seed);
    }
  }
  const values = new Float32Array(width * height);
  const speeds = new Float32Array(width * height);
  const getSpeed = (velocity: [number, number]): number =>
    fround(
      Math.sqrt(fround(fround(velocity[0] * velocity[0]) + fround(velocity[1] * velocity[1])))
    );
  // Evaluate exceptional world norms independently in binary64, then round for the threshold.
  const getWorldSpeed = (velocity: [number, number]): number =>
    needsScaledSpeed(velocity) ? fround(Math.hypot(...velocity)) : getSpeed(velocity);
  const samplePixel = (x: number, y: number): [number, number] | undefined => {
    const column = fround(x - pixelOffset);
    const row = fround(y - pixelOffset);
    return sampleFieldOnCPU(
      field,
      fround(fround(column * columnX) + fround(row * rowX)),
      fround(fround(column * columnY) + fround(row * rowY)),
      fieldExtent
    );
  };
  const getDirection = (
    x: number,
    y: number,
    sign: number
  ): [number, number, number] | undefined => {
    const sample = samplePixel(x, y);
    if (!sample) {
      return undefined;
    }
    // WGSL length and its threshold comparison operate on binary32 values. A
    // binary64 norm can lie just below an equality boundary that the shader admits.
    const speed = getWorldSpeed(sample);
    if (!(speed > 0) || speed < minimumSpeed) {
      return undefined;
    }
    return [sign * sample[0], sign * sample[1], speed];
  };
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const pixel = row * width + column;
      const centreX = fround(column + 0.5);
      const centreY = fround(row + 0.5);
      const centre = samplePixel(centreX, centreY);
      if (!centre) {
        values[pixel] = NaN;
        speeds[pixel] = NaN;
        continue;
      }
      speeds[pixel] = getWorldSpeed(centre);
      let weightSum = getLineIntegralConvolutionWeight(0, stepCount, phase, period);
      let sum = weightSum * noise[pixel];
      for (const sign of [1, -1]) {
        let x = centreX;
        let y = centreY;
        for (let step = 1; step <= stepCount; step++) {
          const first = getDirection(x, y, sign);
          if (!first) {
            break;
          }
          const firstStep = getStepVector(first);
          const middle = getDirection(
            fround(x + 0.5 * firstStep[0]),
            fround(y + 0.5 * firstStep[1]),
            sign
          );
          if (!middle) {
            break;
          }
          const middleStep = getStepVector(middle);
          x = fround(x + middleStep[0]);
          y = fround(y + middleStep[1]);
          if (!getDirection(x, y, sign)) {
            break;
          }
          const sampleColumn = Math.floor(x);
          const sampleRow = Math.floor(y);
          if (sampleColumn < 0 || sampleRow < 0 || sampleColumn >= width || sampleRow >= height) {
            break;
          }
          const weight = getLineIntegralConvolutionWeight(sign * step, stepCount, phase, period);
          sum += weight * noise[sampleRow * width + sampleColumn];
          weightSum += weight;
        }
      }
      values[pixel] = weightSum > 0 ? sum / weightSum : noise[pixel];
    }
  }
  return {values, speeds, noise};
}
