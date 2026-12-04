// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type LatticeDimensions = readonly [number, number, number];

type AcousticVolumeReferenceOptions = {
  dimensions: LatticeDimensions;
  spacing: readonly [number, number, number];
  timeStep: number;
  maximumSoundSpeed: number;
  soundSpeed?: ArrayLike<number>;
  rigidWall?: ArrayLike<number>;
  pressure?: ArrayLike<number>;
  particleVelocity?: ArrayLike<number>;
  spongeWidth: number;
  stepCount: number;
  sourceCells?: readonly number[];
  sourceSamples?: ArrayLike<number>;
  receiverCells?: readonly number[];
};

export function getVolumeCell(
  dimensions: LatticeDimensions,
  column: number,
  row: number,
  layer: number
): number {
  return (layer * dimensions[1] + row) * dimensions[0] + column;
}

/** Float64 finite-volume oracle. Each face contributes oppositely signed fluxes to its two cells. */
export function advanceAcousticVolumeReference(options: AcousticVolumeReferenceOptions) {
  const {
    dimensions,
    spacing,
    timeStep,
    soundSpeed,
    rigidWall,
    spongeWidth,
    stepCount,
    sourceCells = [],
    sourceSamples,
    receiverCells = []
  } = options;
  const maximumSoundSpeed = Math.fround(options.maximumSoundSpeed);
  const [width, height, depth] = dimensions;
  const cellCount = width * height * depth;
  const pressure = Float64Array.from(options.pressure ?? new Float64Array(cellCount));
  const particleVelocity = Float64Array.from(
    options.particleVelocity ?? new Float64Array(3 * cellCount)
  );
  const validity = Uint32Array.from(pressure, (_, cell) => Number(!rigidWall?.[cell]));
  const peakPressure = Float64Array.from(pressure, (value, cell) =>
    validity[cell] ? Math.abs(value) : NaN
  );
  const receiverSamples = new Float64Array(stepCount * receiverCells.length);
  // Quantize only the input coefficients to the packet's format. Scatter and integrate in float64.
  const courant = spacing.map(distance => Math.fround((maximumSoundSpeed * timeStep) / distance));
  const strides = [1, width, width * height];
  const cellDrag = new Float64Array(cellCount);
  const faceDrag = new Float64Array(3 * cellCount);
  const faceNeighbor = new Int32Array(3 * cellCount).fill(-1);
  const speedCoefficient = Float64Array.from(
    pressure,
    (_, cell) => ((soundSpeed?.[cell] ?? maximumSoundSpeed) / maximumSoundSpeed) ** 2
  );
  const dragAt = (column: number, row: number, layer: number) => {
    if (spongeWidth === 0) return 0;
    const distance = Math.min(column, width - column, row, height - row, layer, depth - layer);
    return (3 * Math.max(...courant) * Math.max(0, 1 - distance / spongeWidth) ** 2) / spongeWidth;
  };

  for (let layer = 0; layer < depth; layer++) {
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const cell = getVolumeCell(dimensions, column, row, layer);
        cellDrag[cell] = dragAt(column + 0.5, row + 0.5, layer + 0.5);
        const coordinate = [column, row, layer];
        for (let axis = 0; axis < 3; axis++) {
          const neighbor = cell + strides[axis];
          const word = 3 * cell + axis;
          if (coordinate[axis] + 1 === dimensions[axis] || !validity[cell] || !validity[neighbor]) {
            continue;
          }
          faceNeighbor[word] = neighbor;
          faceDrag[word] = dragAt(
            column + (axis === 0 ? 1 : 0.5),
            row + (axis === 1 ? 1 : 0.5),
            layer + (axis === 2 ? 1 : 0.5)
          );
        }
      }
    }
  }

  const netFlux = new Float64Array(cellCount);
  for (let step = 0; step < stepCount; step++) {
    netFlux.fill(0);
    for (let cell = 0; cell < cellCount; cell++) {
      for (let axis = 0; axis < 3; axis++) {
        const word = 3 * cell + axis;
        const neighbor = faceNeighbor[word];
        if (neighbor === -1) {
          particleVelocity[word] = 0;
          continue;
        }
        const drag = faceDrag[word];
        particleVelocity[word] =
          ((1 - drag) * particleVelocity[word] +
            courant[axis] * (pressure[cell] - pressure[neighbor])) /
          (1 + drag);
        const flux = courant[axis] * particleVelocity[word];
        netFlux[cell] += flux;
        netFlux[neighbor] -= flux;
      }
    }
    for (let cell = 0; cell < cellCount; cell++) {
      const drag = cellDrag[cell];
      pressure[cell] = validity[cell]
        ? ((1 - drag) * pressure[cell] - speedCoefficient[cell] * netFlux[cell]) / (1 + drag)
        : 0;
    }
    sourceCells.forEach((cell, source) => {
      pressure[cell] += sourceSamples?.[step * sourceCells.length + source] ?? 0;
    });
    for (let cell = 0; cell < cellCount; cell++) {
      if (validity[cell])
        peakPressure[cell] = Math.max(peakPressure[cell], Math.abs(pressure[cell]));
    }
    receiverCells.forEach((cell, receiver) => {
      receiverSamples[step * receiverCells.length + receiver] = validity[cell]
        ? pressure[cell]
        : NaN;
    });
  }
  return {pressure, particleVelocity, peakPressure, validity, receiverSamples};
}

/** d'Alembert split for a quiescent, even-extended cell-centred standing cosine. */
export function getDAlembertPressure(position: number, time: number, waveNumber: number): number {
  return (Math.cos(waveNumber * (position - time)) + Math.cos(waveNumber * (position + time))) / 2;
}

/** The pressure-rate source envelope, compactly supported on [0, duration]. */
export function getSphericalSourceRate(time: number, duration: number): number {
  return time > 0 && time < duration ? Math.sin((Math.PI * time) / duration) ** 4 : 0;
}

/** Unit-speed free-space pressure from the derivative of the injected pressure-rate envelope. */
export function getSphericalPressure(distance: number, time: number, duration: number): number {
  const retardedTime = time - distance;
  if (retardedTime <= 0 || retardedTime >= duration) return 0;
  const frequency = Math.PI / duration;
  const phase = frequency * retardedTime;
  return (frequency * Math.sin(phase) ** 3 * Math.cos(phase)) / (Math.PI * distance);
}
