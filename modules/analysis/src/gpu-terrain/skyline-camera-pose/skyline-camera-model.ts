// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  MAXIMUM_SKYLINE_CROSSING_SEGMENTS,
  MAXIMUM_SKYLINE_FIELD_OF_VIEW,
  MAXIMUM_SKYLINE_PITCH,
  MINIMUM_SKYLINE_FIELD_OF_VIEW,
  MINIMUM_SKYLINE_HORIZONTAL_LENGTH_SQUARED,
  MINIMUM_SKYLINE_ROW_SENSITIVITY,
  SKYLINE_CROSSING_BISECTION_STEPS,
  type SkylineCameraPose
} from './skyline-camera-pose-parameters';

export const RADIANS_PER_DEGREE = Math.PI / 180;
export const SKYLINE_POSE_PARAMETER_COUNT = 4;
const MINIMUM_PITCH_RADIANS = -MAXIMUM_SKYLINE_PITCH * RADIANS_PER_DEGREE;
const MAXIMUM_PITCH_RADIANS = MAXIMUM_SKYLINE_PITCH * RADIANS_PER_DEGREE;

export type SkylineCameraModel = {
  width: number;
  height: number;
  horizonAngles: Float32Array;
  azimuthCount: number;
  firstAzimuthIndex: number;
};

export function toSkylineCameraState(pose: SkylineCameraPose, width: number): Float64Array {
  return new Float64Array([
    pose.yaw * RADIANS_PER_DEGREE,
    pose.pitch * RADIANS_PER_DEGREE,
    pose.roll * RADIANS_PER_DEGREE,
    Math.log(getFocalLength(width, pose.horizontalFieldOfView))
  ]);
}

function getFocalLength(width: number, horizontalFieldOfView: number): number {
  return (width * 0.5) / Math.tan(horizontalFieldOfView * RADIANS_PER_DEGREE * 0.5);
}

export function wrapSkylineAngle(angle: number, period: number): number {
  return ((angle % period) + period) % period;
}

export function getSkylineCameraPose(state: Float64Array, width: number): SkylineCameraPose {
  return {
    yaw: wrapSkylineAngle(state[0] / RADIANS_PER_DEGREE, 360),
    pitch: state[1] / RADIANS_PER_DEGREE,
    roll: wrapSkylineAngle(state[2] / RADIANS_PER_DEGREE + 180, 360) - 180,
    horizontalFieldOfView: (2 * Math.atan((width * 0.5) / Math.exp(state[3]))) / RADIANS_PER_DEGREE
  };
}

export function clampSkylineCameraState(state: Float64Array, width: number): void {
  const minimumLogFocal = Math.log(getFocalLength(width, MAXIMUM_SKYLINE_FIELD_OF_VIEW));
  const maximumLogFocal = Math.log(getFocalLength(width, MINIMUM_SKYLINE_FIELD_OF_VIEW));
  state[1] = Math.max(MINIMUM_PITCH_RADIANS, Math.min(MAXIMUM_PITCH_RADIANS, state[1]));
  state[3] = Math.max(minimumLogFocal, Math.min(maximumLogFocal, state[3]));
}

/**
 * Converts the angular ray-to-horizon difference to a signed row error in pixels.
 * Uses a local linear estimate inside a segment and brackets crossings beyond it.
 * Derivatives of the local estimate include the change in row sensitivity with pose.
 * NaN marks an unavailable or reversed boundary. Infinity marks supported terrain with
 * no verified crossing in the bounded search.
 * Trigonometry is evaluated once per pose; the caller supplies reusable Jacobian storage.
 */
export function createSkylineColumnEvaluator(
  state: Float64Array,
  model: SkylineCameraModel,
  crossingSearchRadius = model.height
) {
  const [yaw, pitch, roll, logFocal] = state;
  const rollCosine = Math.cos(roll);
  const rollSine = Math.sin(roll);
  const pitchCosine = Math.cos(pitch);
  const pitchSine = Math.sin(pitch);
  const inverseFocal = Math.exp(-logFocal);
  const {width, height, horizonAngles, azimuthCount, firstAzimuthIndex} = model;
  const binsPerRadian = azimuthCount / (2 * Math.PI);
  const yawBin = wrapSkylineAngle(yaw, 2 * Math.PI) * binsPerRadian;
  const wholeYaw = Math.floor(yawBin);
  const yawFraction = yawBin - wholeYaw;
  const rightPerRow = -rollSine;
  const downPerRow = pitchCosine * rollCosine;
  const forwardPerRow = pitchSine * rollCosine;
  const angleAt = (index: number) => {
    const angle = horizonAngles[wrapSkylineAngle(index, azimuthCount)];
    return Math.abs(angle) < 90 ? angle * RADIANS_PER_DEGREE : NaN;
  };
  const evaluate = (
    column: number,
    row: number,
    jacobian: Float64Array | undefined,
    searchCrossing: boolean
  ): number => {
    const horizontal = (column + 0.5 - width * 0.5) * inverseFocal;
    const vertical = (row - height * 0.5) * inverseFocal;
    const levelRight = rollCosine * horizontal - rollSine * vertical;
    const levelDown = rollSine * horizontal + rollCosine * vertical;
    const rayDown = pitchCosine * levelDown - pitchSine;
    const rayForward = pitchSine * levelDown + pitchCosine;
    const horizontalLengthSquared = levelRight * levelRight + rayForward * rayForward;
    if (horizontalLengthSquared <= MINIMUM_SKYLINE_HORIZONTAL_LENGTH_SQUARED) return NaN;

    const relativeBin = Math.atan2(levelRight, rayForward) * binsPerRadian;
    const wholeRelativeBin = Math.floor(relativeBin);
    const phase = yawFraction + (relativeBin - wholeRelativeBin);
    const carry = Math.floor(phase);
    let lower = wholeYaw + wholeRelativeBin + carry - firstAzimuthIndex;
    let fraction = phase - carry;
    let lowerAngle = angleAt(lower);
    let upperAngle = angleAt(lower + 1);
    // An exact endpoint has a well-defined value and incoming slope even without a next sample.
    if (fraction === 0 && Number.isFinite(lowerAngle) && !Number.isFinite(upperAngle)) {
      lower--;
      fraction = 1;
      upperAngle = lowerAngle;
      lowerAngle = angleAt(lower);
    }
    if (!(Number.isFinite(lowerAngle) && Number.isFinite(upperAngle))) return NaN;

    const horizontalLength = Math.sqrt(horizontalLengthSquared);
    const rayLengthSquared = horizontalLengthSquared + rayDown * rayDown;
    const elevation = Math.atan2(-rayDown, horizontalLength);
    const angleDifference = upperAngle - lowerAngle;
    const horizon = lowerAngle + angleDifference * fraction;
    const horizonSlope = angleDifference * binsPerRadian;
    const horizontalPerRow =
      (levelRight * rightPerRow + rayForward * forwardPerRow) / horizontalLength;
    const elevationPerRow =
      (rayDown * horizontalPerRow - horizontalLength * downPerRow) / rayLengthSquared;
    const azimuthPerRow =
      (rayForward * rightPerRow - levelRight * forwardPerRow) / horizontalLengthSquared;
    const signedSensitivity = elevationPerRow - horizonSlope * azimuthPerRow;
    if (signedSensitivity >= -MINIMUM_SKYLINE_ROW_SENSITIVITY) return NaN;
    const pixelScale = -1 / (inverseFocal * signedSensitivity);
    const gap = elevation - horizon;
    const residual = gap * pixelScale;
    if (searchCrossing) {
      const along = horizontalPerRow / horizontalLength;
      const step = residual * inverseFocal;
      const predictedPhase =
        fraction + Math.atan2(azimuthPerRow * step, 1 + along * step) * binsPerRadian;
      if (predictedPhase < 0 || predictedPhase > 1) {
        if (azimuthPerRow === 0) return Infinity;
        const direction = Math.sign(gap);
        const binStep = Math.sign(direction * azimuthPerRow);
        let segment = lower;
        let startAngle = lowerAngle;
        let endAngle = upperAngle;
        let startDistance = 0;
        let startGap = Math.abs(gap);
        for (let visit = 0; visit < MAXIMUM_SKYLINE_CROSSING_SEGMENTS; visit++) {
          const boundary = segment + Number(binStep > 0) - lower;
          const delta = (boundary - fraction) / binsPerRadian;
          const sine = Math.sin(delta);
          // Solve for the row whose horizontal ray points at this azimuth boundary.
          const boundaryDistance =
            sine / (direction * inverseFocal * (azimuthPerRow * Math.cos(delta) - along * sine));
          const reachesBoundary =
            Math.abs(delta) < Math.PI &&
            boundaryDistance >= startDistance &&
            boundaryDistance < crossingSearchRadius;
          const endDistance = reachesBoundary ? boundaryDistance : crossingSearchRadius;
          const gapAt = (distance: number) => {
            const rowStep = direction * distance * inverseFocal;
            const phaseHere =
              fraction + Math.atan2(azimuthPerRow * rowStep, 1 + along * rowStep) * binsPerRadian;
            const angleHere =
              startAngle +
              (endAngle - startAngle) * Math.min(1, Math.max(0, phaseHere - (segment - lower)));
            const elevationHere = Math.atan2(
              -(rayDown + downPerRow * rowStep),
              Math.hypot(levelRight + rightPerRow * rowStep, rayForward + forwardPerRow * rowStep)
            );
            return direction * (elevationHere - angleHere);
          };
          const endGap = gapAt(endDistance);
          if (endGap <= 0) {
            let near = startDistance;
            let far = endDistance;
            for (let stepIndex = 0; stepIndex < SKYLINE_CROSSING_BISECTION_STEPS; stepIndex++) {
              const middle = (near + far) * 0.5;
              const middleGap = gapAt(middle);
              if (middleGap > 0) {
                near = middle;
                startGap = middleGap;
              } else {
                far = middle;
              }
            }
            const farGap = gapAt(far);
            const distance =
              startGap > 0 ? near + ((far - near) * startGap) / (startGap - farGap) : near;
            const crossing = direction * distance;
            // At the crossing, the linearized derivative equals the implicit row derivative.
            if (!Number.isFinite(evaluate(column, row + direction * near, jacobian, false)))
              return Infinity;
            return crossing;
          }
          if (!reachesBoundary) break;
          segment += binStep;
          startAngle = angleAt(segment);
          endAngle = angleAt(segment + 1);
          if (!(Number.isFinite(startAngle) && Number.isFinite(endAngle))) break;
          startDistance = endDistance;
          startGap = endGap;
        }
        return Infinity;
      }
    }
    if (jacobian) {
      // Differentiate both the angular difference and its analytic row sensitivity.
      const derivative = (
        right: number,
        down: number,
        forward: number,
        mixedRight: number,
        mixedDown: number,
        mixedForward: number
      ) => {
        const horizontalChange = (levelRight * right + rayForward * forward) / horizontalLength;
        const horizontalMixed =
          (right * rightPerRow +
            forward * forwardPerRow +
            levelRight * mixedRight +
            rayForward * mixedForward -
            horizontalPerRow * horizontalChange) /
          horizontalLength;
        const rayLengthSquaredChange = 2 * (horizontalLength * horizontalChange + rayDown * down);
        const elevationChange =
          (rayDown * horizontalChange - horizontalLength * down) / rayLengthSquared;
        const azimuthChange = (rayForward * right - levelRight * forward) / horizontalLengthSquared;
        const elevationMixed =
          (down * horizontalPerRow +
            rayDown * horizontalMixed -
            horizontalChange * downPerRow -
            horizontalLength * mixedDown -
            elevationPerRow * rayLengthSquaredChange) /
          rayLengthSquared;
        const azimuthMixed =
          (forward * rightPerRow +
            rayForward * mixedRight -
            right * forwardPerRow -
            levelRight * mixedForward -
            azimuthPerRow * 2 * horizontalLength * horizontalChange) /
          horizontalLengthSquared;
        const sensitivityChange = elevationMixed - horizonSlope * azimuthMixed;
        return (
          (elevationChange - horizonSlope * azimuthChange) * pixelScale -
          (residual * sensitivityChange) / signedSensitivity
        );
      };
      jacobian[0] = -horizonSlope * pixelScale;
      jacobian[1] = derivative(0, -rayForward, rayDown, 0, -forwardPerRow, downPerRow);
      jacobian[2] = derivative(
        -levelDown,
        pitchCosine * levelRight,
        pitchSine * levelRight,
        -rollCosine,
        -pitchCosine * rollSine,
        -pitchSine * rollSine
      );
      // Inverse focal length also contributes directly to the row sensitivity in pixels.
      jacobian[3] =
        residual +
        derivative(-levelRight, -pitchCosine * levelDown, -pitchSine * levelDown, 0, 0, 0);
    }
    return residual;
  };
  return (column: number, row: number, jacobian: Float64Array | undefined) =>
    evaluate(column, row, jacobian, true);
}
