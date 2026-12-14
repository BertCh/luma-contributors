// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {selectBoundaryTriangles} from '../../src/modal-analysis/instrument-geometry/boundary-selection';
import {createCylinderTetrahedralMesh} from '../../src/modal-analysis/mesh/tetrahedral-cylinder';
import {createAcousticModalModel} from '../../src/modal-analysis/structural-acoustic/acoustic-modal-model';
import type {AcousticBoundaryCondition} from '../../src/modal-analysis/structural-acoustic/structural-acoustic-types';
import {ClarinetVoice} from '../../src/physical-synthesis/clarinet-voice';
import {FluteVoice} from '../../src/physical-synthesis/flute-voice';
import {renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {AIR_DENSITY, SPEED_OF_SOUND_IN_AIR} from '../../src/physical-synthesis/tuning';
import {OpenEndReflection} from '../../src/physical-synthesis/wind-physics';
import {
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency,
  estimatePartialFrequency
} from '../../src/signal-processing/index';

const SAMPLE_RATE = 48000;

test.each([
  ['clarinet', 0.46, 0.0075],
  ['clarinet', 0.24, 0.0075],
  ['clarinet', 0.09, 0.0075],
  ['flute', 0.61, 0.0095],
  ['flute', 0.28, 0.0095],
  ['flute', 0.075, 0.0095]
] as const)('%s with a %s m bore sounds near the cylinder FEM resonance', (instrument, length, radius) => {
  const openMouth = instrument === 'flute';
  const mesh = createCylinderTetrahedralMesh({
    radius,
    height: length,
    radialDivisions: 1,
    angularDivisions: 8,
    heightDivisions: 16
  });
  const ends = [selectBoundaryTriangles(mesh, (_, normal) => normal[2] > 0.99)];
  if (openMouth) {
    ends.push(selectBoundaryTriangles(mesh, (_, normal) => normal[2] < -0.99));
  }
  const solveResonance = (correction?: number): number => {
    const boundaryConditions: AcousticBoundaryCondition[] = ends.map(boundaryTriangles =>
      correction === 0
        ? {kind: 'pressure-release', boundaryTriangles}
        : {kind: 'open-end', boundaryTriangles, radius, endCorrection: correction}
    );
    return createAcousticModalModel({
      mesh,
      boundaryConditions,
      modeCount: 1,
      fluid: {density: AIR_DENSITY, soundSpeed: SPEED_OF_SOUND_IN_AIR}
    }).frequencies[0];
  };
  // T10 velocity-potential FEM with the Levine–Schwinger unflanged Robin boundary.
  // Bore dimensions are explicit. The instrument factories only enter the separate tuning specs.
  const resonance = solveResonance();
  const clarinet = openMouth ? undefined : new ClarinetVoice(length, {radius});
  const flute = openMouth ? new FluteVoice(length, {radius}) : undefined;
  const voice = clarinet ?? flute!;
  // Compare near the playing regime of the quasi-static reed (Wilson & Beavers, 1974)
  // and the flute's nominal jet. Active excitation can pull the passive resonance slightly.
  const pressure = clarinet ? 1.5 * clarinet.computeThresholdPressure() : flute!.nominalPressure;
  const audio = renderOffline(
    voice,
    [{time: 0, kind: 'breath', position: 0, pressure}],
    1.25,
    SAMPLE_RATE
  );
  const sustain = audio.subarray(SAMPLE_RATE / 2);
  const frequency = estimateFundamentalFrequency(sustain, SAMPLE_RATE, {
    minimumFrequency: 0.8 * resonance,
    maximumFrequency: 1.2 * resonance
  });
  const magnitude = estimatePartialFrequency(sustain, SAMPLE_RATE, frequency, {
    searchCents: 0
  }).magnitude;
  const error = convertFrequencyRatioToCents(frequency, resonance);
  const zeroCorrectionGap = convertFrequencyRatioToCents(solveResonance(0), resonance);
  const flangedCorrectionGap = convertFrequencyRatioToCents(
    solveResonance(0.85 * radius),
    resonance
  );
  console.log({
    instrument,
    length,
    resonance,
    frequency,
    error,
    zeroCorrectionGap,
    flangedCorrectionGap
  });
  expect(magnitude).toBeGreaterThan(1e-6);
  // This allowance covers the active pitch pull. Both pressure release at the physical
  // exit and a 0.85a correction give FEM resonances more than five cents away.
  expect(Math.abs(error)).toBeLessThan(5);
  expect(Math.abs(zeroCorrectionGap)).toBeGreaterThan(5);
  expect(Math.abs(flangedCorrectionGap)).toBeGreaterThan(5);
});

test('an unflanged reflection contributes the radiation-inertance phase itself', () => {
  const radius = 0.0075;
  const frequency = 1000;
  const wavenumber = (2 * Math.PI * frequency) / SPEED_OF_SOUND_IN_AIR;
  const angularFrequency = (2 * Math.PI * frequency) / SAMPLE_RATE;
  const measurePhase = (reflection: OpenEndReflection) => {
    let real = 0;
    let imaginary = 0;
    for (let frame = 0; frame < 1024; frame++) {
      const sample = reflection.process(frame === 0 ? 1 : 0);
      real -= sample * Math.cos(angularFrequency * frame);
      imaginary += sample * Math.sin(angularFrequency * frame);
    }
    return -Math.atan2(imaginary, real);
  };
  const reflection = new OpenEndReflection(frequency, SAMPLE_RATE, radius, 0);
  const pressureRelease = new OpenEndReflection(frequency, SAMPLE_RATE, radius, 0, 0);
  // The analogue Robin impedance is j k Δ, so the inverting reflection rotates by
  // -2 atan(k Δ). Differencing removes digital loss phase. Zero inertance misses by 0.168 rad.
  const expected = 2 * Math.atan(wavenumber * 0.6133 * radius);
  const phase = measurePhase(reflection);
  const radiationPhase = phase - measurePhase(pressureRelease);
  console.log({radiationPhase, expected, residual: radiationPhase - expected});
  expect(Math.abs(radiationPhase - expected)).toBeLessThan(0.002);
  expect(
    Math.abs(phase / angularFrequency - reflection.computePhaseDelay(frequency, SAMPLE_RATE))
  ).toBeLessThan(1e-8);
});
