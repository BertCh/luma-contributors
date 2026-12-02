// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type WaveReferenceOptions = {
  width: number;
  height: number;
  columnSpacing?: number;
  rowSpacing?: number;
  timeStep: number;
  maximumSoundSpeed: number;
  soundSpeed: Float32Array;
  rigidWall?: Uint32Array;
  spongeWidth?: number;
  stepCount: number;
  elapsedStepCount?: number;
  pressure?: Float32Array;
  particleVelocity?: Float32Array;
  sources?: {cells: readonly number[]; samples: Float32Array};
  receivers?: readonly number[];
  onStep?: (pressure: Float32Array, particleVelocity: Float32Array) => void;
};

const round = Math.fround;

/** The products of two float32 values are exact in float64; retain small terms in their sum. */
function sumFaceFluxes(east: number, west: number, south: number, north: number): number {
  let sum = 0;
  let correction = 0;
  for (const flux of [east, west, south, north]) {
    const next = sum + flux;
    correction += Math.abs(sum) >= Math.abs(flux) ? sum - next + flux : flux - next + sum;
    sum = next;
  }
  return round(sum + correction);
}

/** Float32 reference for an accepted prefix. Traverses oriented faces, then cell volumes. */
export function advanceAcousticWaveReference(options: WaveReferenceOptions) {
  const {
    width,
    height,
    timeStep,
    maximumSoundSpeed,
    soundSpeed,
    rigidWall,
    columnSpacing = 1,
    rowSpacing = 1,
    spongeWidth = 0,
    stepCount,
    elapsedStepCount = 0,
    sources,
    receivers = [],
    onStep
  } = options;
  const count = width * height;
  const pressure = options.pressure?.slice() ?? new Float32Array(count);
  const particleVelocity = options.particleVelocity?.slice() ?? new Float32Array(2 * count);
  const weights = [
    round((maximumSoundSpeed * timeStep) / columnSpacing),
    round((maximumSoundSpeed * timeStep) / rowSpacing)
  ];
  const peakPressure = Float32Array.from(pressure, (value, cell) =>
    rigidWall?.[cell] ? NaN : Math.abs(value)
  );
  const validity = Uint32Array.from(pressure, (_, cell) => (rigidWall?.[cell] ? 0 : 1));
  const samples = new Float32Array(stepCount * receivers.length);
  const strength = round(round(3 * Math.max(...weights)) / Math.max(1, spongeWidth));
  const halfDrag = (column: number, row: number) => {
    if (!spongeWidth) return 0;
    const distance = Math.min(column, row, width - column, height - row);
    const depth = Math.max(0, round(1 - round(distance / spongeWidth)));
    return round(round(strength * depth) * depth);
  };
  const dampedUpdate = (current: number, increment: number, drag: number) =>
    round(current + round(round(increment - round(round(2 * drag) * current)) / round(1 + drag)));

  for (let step = 0; step < stepCount; step++) {
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const cell = row * width + column;
        for (const axis of [0, 1]) {
          const face = 2 * cell + axis;
          const neighbor = axis === 0 ? cell + 1 : cell + width;
          const inside = axis === 0 ? column + 1 < width : row + 1 < height;
          if (!inside || rigidWall?.[cell] || rigidWall?.[neighbor]) {
            particleVelocity[face] = 0;
            continue;
          }
          const gradient = round(pressure[neighbor] - pressure[cell]);
          const drag = halfDrag(column + (axis === 0 ? 1 : 0.5), row + (axis === 1 ? 1 : 0.5));
          particleVelocity[face] = dampedUpdate(
            particleVelocity[face],
            round(-weights[axis] * gradient),
            drag
          );
        }
      }
    }

    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const cell = row * width + column;
        if (rigidWall?.[cell]) {
          pressure[cell] = 0;
          continue;
        }
        const incomingColumn = column ? particleVelocity[2 * (cell - 1)] : 0;
        const incomingRow = row ? particleVelocity[2 * (cell - width) + 1] : 0;
        const outgoingColumn = particleVelocity[2 * cell];
        const outgoingRow = particleVelocity[2 * cell + 1];
        const divergence = sumFaceFluxes(
          weights[0] * outgoingColumn,
          -weights[0] * incomingColumn,
          weights[1] * outgoingRow,
          -weights[1] * incomingRow
        );
        const relativeSpeed = round(soundSpeed[cell] / maximumSoundSpeed);
        const increment = round(-round(relativeSpeed * relativeSpeed) * divergence);
        pressure[cell] = dampedUpdate(pressure[cell], increment, halfDrag(column + 0.5, row + 0.5));
      }
    }

    if (sources) {
      const firstSample = (elapsedStepCount + step) * sources.cells.length;
      if (firstSample < sources.samples.length) {
        for (const [sourceIndex, cell] of sources.cells.entries()) {
          pressure[cell] += sources.samples[firstSample + sourceIndex];
        }
      }
    }
    for (let cell = 0; cell < count; cell++) {
      if (!rigidWall?.[cell])
        peakPressure[cell] = Math.max(peakPressure[cell], Math.abs(pressure[cell]));
    }
    for (const [receiverIndex, cell] of receivers.entries()) {
      samples[step * receivers.length + receiverIndex] = rigidWall?.[cell] ? NaN : pressure[cell];
    }
    onStep?.(pressure, particleVelocity);
  }
  return {
    pressure,
    peakPressure,
    validity,
    particleVelocity,
    samples,
    elapsedStepCount: elapsedStepCount + stepCount
  };
}
