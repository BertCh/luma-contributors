// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeNearshoreWavesOnCPU} from '../../../src/raster-analysis/nearshore-waves/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  getWaveGroupSpeed,
  getWaveNumber
} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';

type Complex = [number, number];

function multiply(
  [leftReal, leftImaginary]: Complex,
  [rightReal, rightImaginary]: Complex
): Complex {
  return [
    leftReal * rightReal - leftImaginary * rightImaginary,
    leftReal * rightImaginary + leftImaginary * rightReal
  ];
}

function fitReflection(
  signal: readonly Complex[],
  positions: readonly number[],
  airyWaveNumber: number
) {
  let bestResidual = Infinity;
  let reflection = NaN;
  for (let candidate = -80; candidate <= 80; candidate++) {
    const waveNumber = airyWaveNumber * (1 + candidate * 0.00025);
    const count = positions.length;
    const basis = positions.map(
      position => [Math.cos(waveNumber * position), Math.sin(waveNumber * position)] as Complex
    );
    const cross: Complex = [0, 0];
    const incidentSum: Complex = [0, 0];
    const reflectedSum: Complex = [0, 0];
    for (const [index, [cosine, sine]] of basis.entries()) {
      const crossTerm = multiply([cosine, -sine], [cosine, -sine]);
      const incidentTerm = multiply([cosine, -sine], signal[index]);
      const reflectedTerm = multiply([cosine, sine], signal[index]);
      for (const element of [0, 1] as const) {
        cross[element] += crossTerm[element];
        incidentSum[element] += incidentTerm[element];
        reflectedSum[element] += reflectedTerm[element];
      }
    }
    const determinant = count ** 2 - cross[0] ** 2 - cross[1] ** 2;
    const incidentMix = multiply(cross, reflectedSum);
    const reflectedMix = multiply([cross[0], -cross[1]], incidentSum);
    const incident: Complex = [
      (count * incidentSum[0] - incidentMix[0]) / determinant,
      (count * incidentSum[1] - incidentMix[1]) / determinant
    ];
    const reflected: Complex = [
      (count * reflectedSum[0] - reflectedMix[0]) / determinant,
      (count * reflectedSum[1] - reflectedMix[1]) / determinant
    ];
    let residual = 0;
    for (const [index, [cosine, sine]] of basis.entries()) {
      const toward = multiply([cosine, sine], incident);
      const away = multiply([cosine, -sine], reflected);
      residual +=
        (signal[index][0] - toward[0] - away[0]) ** 2 +
        (signal[index][1] - toward[1] - away[1]) ** 2;
    }
    if (residual < bestResidual) {
      bestResidual = residual;
      reflection = Math.hypot(...reflected) / Math.hypot(...incident);
    }
  }
  return reflection;
}

/** Measures reflection of two independently launched, small-amplitude packets at the carrier. */
export function measureNearshoreStripReflection(
  period: number,
  stripWavelengths: number,
  activeMaker = false
) {
  const cellSize = 4;
  const depth = 20;
  const frequency = (2 * Math.PI) / period;
  const waveNumber = getWaveNumber(frequency, depth);
  const wavelength = (2 * Math.PI) / waveNumber;
  const groupSpeed = getWaveGroupSpeed(frequency, depth);
  const phaseSpeed = frequency / waveNumber;
  const width = Math.ceil((18.5 * wavelength) / cellSize);
  const span = width * cellSize;
  const timeStep = 0.08;
  const steps = Math.ceil((13.5 * wavelength) / (groupSpeed * timeStep));
  const spongeWidth = Math.round((stripWavelengths * wavelength) / cellSize);
  const grid = makeGPURasterMetadata({width, height: 2, cellSize});
  const elevation = new Float32Array(2 * width).fill(-depth);
  const initialState = new Float32Array(4 * elevation.length);
  const packet = (distance: number) => {
    const relative = distance / wavelength - 6.6;
    const envelope =
      Math.abs(relative) < 1.6 ? 0.5 * (1 + Math.cos((Math.PI * relative) / 1.6)) : 0;
    return 0.00015 * envelope * Math.cos(2 * Math.PI * relative);
  };
  for (let cell = 0; cell < elevation.length; cell++) {
    const column = cell % width;
    const centre = (column + 0.5) * cellSize;
    const face = (column + 1) * cellSize;
    initialState[4 * cell] = packet(centre) + packet(span - centre);
    initialState[4 * cell + 1] =
      (phaseSpeed * (packet(span - face) - packet(face))) /
      (depth * Math.cos((waveNumber * cellSize) / 2));
  }
  const first = Math.ceil((2.5 * wavelength) / cellSize);
  const last = Math.floor((4.75 * wavelength) / cellSize);
  const left = Array.from({length: last - first + 1}, (_, gauge) => first + gauge);
  const right = left.map(column => width - 1 - column);
  const cells = Uint32Array.from([...left, ...right]);
  const props = {
    grid,
    elevation,
    maximumDepth: 20.5,
    waveMakerSide: 'west' as const,
    spongeWidth,
    solidSides: ['first-row', 'last-row'] as const,
    gauges: {cells, sampleCapacity: steps},
    frames: [
      {
        timeStep,
        steps,
        waveMakerDepth: depth,
        ...(activeMaker
          ? {
              componentCount: 1,
              components: Float32Array.of(0.00015, period, 270, 0),
              rampDuration: 3 * period
            }
          : {})
      }
    ]
  };
  const result = computeNearshoreWavesOnCPU({...props, initialState});
  const background = activeMaker ? computeNearshoreWavesOnCPU(props) : undefined;
  if (result.unstable || background?.unstable) throw new Error('Unstable reflection probe');
  const {surfaceElevation, time} = result.gauges!;
  const backgroundSurface = background?.gauges?.surfaceElevation;
  const harmonics: Complex[] = Array.from(cells, () => [0, 0]);
  for (let sample = 0; sample < steps; sample++) {
    // Taper the far end after the first reflection. The next basin crossing falls outside this window.
    const fraction = (time[sample] * groupSpeed) / wavelength;
    const weight =
      fraction < 12 ? 1 : 0.5 * (1 + Math.cos(Math.PI * Math.min(1, (fraction - 12) / 1.5)));
    const cosine = weight * Math.cos(frequency * time[sample]);
    const sine = -weight * Math.sin(frequency * time[sample]);
    for (const [gauge, pair] of harmonics.entries()) {
      const offset = sample * cells.length + gauge;
      const value = surfaceElevation[offset] - (backgroundSurface?.[offset] ?? 0);
      pair[0] += cosine * value;
      pair[1] += sine * value;
    }
  }
  const positions = left.map(column => (column + 0.5) * cellSize);
  return {
    period,
    stripWavelengths,
    cells: spongeWidth,
    actualWavelengths: (spongeWidth * cellSize) / wavelength,
    maker: fitReflection(harmonics.slice(0, left.length), positions, waveNumber),
    open: fitReflection(harmonics.slice(left.length), positions, waveNumber)
  };
}
