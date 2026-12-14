// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// biome-ignore-all lint/suspicious/noConsole: Report the measured quadrature and builder errors.
import {expect, test} from 'vitest';
import {
  computeBesselJ,
  computeBoxedPlateRadiationWeights,
  computeMembraneFrequencies,
  computeRadiationDampingRatios,
  computeSlenderTubeRadiationWeights,
  computeThinBodyRadiationWeights,
  createBarModalModel,
  type ModalModel,
  MATERIALS
} from '../../src/modal-analysis/index';
import {sampleCircularModes} from '../../src/modal-analysis/circular-sampling';
import {createUnitQuadrature} from '../../src/modal-analysis/modal-sampling';
import {computeThinBodyRadiationDampingRatios} from '../../src/modal-analysis/radiation';
import {computeBesselY} from '../../src/modal-analysis/special-functions';
import {createHarpSoundboardModel} from '../../src/physical-synthesis/modal-body';
import {
  createTimpani,
  createTubularBell
} from '../../src/physical-synthesis/percussion-instruments';
import {
  createFreeFreeBarModel,
  createTimpaniModel,
  createTubularBellModel,
  createUndercutBarModel,
  solveTimpaniTension,
  type TubularBellModelOptions,
  solveTubularBellLength
} from '../../src/physical-synthesis/percussion-models';
import {AIR_DENSITY, SPEED_OF_SOUND_IN_AIR} from '../../src/physical-synthesis/tuning';

const RADIATION_OPTIONS = {airDensity: 1.18, speedOfSound: 340, listenerDistance: 5};

function computeMidpointMean(sampleCount: number, evaluate: (fraction: number) => number): number {
  let sum = 0;
  for (let index = 0; index < sampleCount; index++) {
    sum += evaluate((index + 0.5) / sampleCount);
  }
  return sum / sampleCount;
}

function createRigidLine(length: number, wavenumber: number, sampleCount: number) {
  const samplePositions = new Float64Array(3 * sampleCount);
  for (let index = 0; index < sampleCount; index++) {
    samplePositions[3 * index] = length * ((index + 0.5) / sampleCount - 0.5);
  }
  const angularFrequency = wavenumber * RADIATION_OPTIONS.speedOfSound;
  return {
    frequencies: Float64Array.of(angularFrequency / (2 * Math.PI)),
    modeCount: 1,
    modeShapes: new Float64Array(sampleCount).fill(1),
    samplePositions,
    sampleLengths: new Float64Array(sampleCount).fill(length / sampleCount)
  };
}

function computePressureScale(wavenumber: number): number {
  const {airDensity, speedOfSound, listenerDistance} = RADIATION_OPTIONS;
  return (airDensity * speedOfSound * wavenumber) / (4 * Math.PI * listenerDistance);
}

test.each([0.02, 10])('matches compact cylinder pressure at kL = %s', lengthPhase => {
  const length = 1;
  const outerRadius = 0.005;
  const wavenumber = lengthPhase / length;
  const line = createRigidLine(length, wavenumber, 256);
  const actual = computeSlenderTubeRadiationWeights({...line, outerRadius}, RADIATION_OPTIONS)[0];
  expect(
    computeSlenderTubeRadiationWeights(
      {...line, outerRadius, crossSection: 'compact'},
      RADIATION_OPTIONS
    )[0]
  ).toBe(actual);
  const compact = lengthPhase < 1;
  // The translating cylinder has equal added and displaced area. At finite kL the axial
  // transform is a sinc, and the mean normal directivity squared at axial cosine μ is (1−μ²)/2.
  const meanSquare = compact
    ? 1 / 3
    : computeMidpointMean(12000, fraction => {
        const axialCosine = 2 * fraction - 1;
        const phase = (lengthPhase * axialCosine) / 2;
        return ((1 - axialCosine ** 2) / 2) * (Math.sin(phase) / phase) ** 2;
      });
  const reference =
    computePressureScale(wavenumber) *
    wavenumber *
    (2 * Math.PI * outerRadius ** 2 * length) *
    Math.sqrt(meanSquare);
  const relativeError = actual / reference - 1;
  console.log('Cylinder', {lengthPhase, actual, reference, relativeError});
  // 0.02% covers the compact case's omitted phase. 0.1% covers both finite-length quadratures.
  expect(Math.abs(relativeError)).toBeLessThan(compact ? 0.0002 : 0.001);
  if (compact) {
    const [rigidPressure] = computeSlenderTubeRadiationWeights(
      {...line, outerRadius, crossSection: 'rigid-cylinder'},
      RADIATION_OPTIONS
    );
    expectCompactDamping(
      line.frequencies[0],
      rigidPressure,
      0,
      2 * Math.PI * outerRadius ** 2 * length
    );
  }
});

function expectCompactDamping(frequency: number, pressure: number, volume: number, dipole: number) {
  const frequencies = Float64Array.of(frequency);
  const [compactDamping] = computeRadiationDampingRatios(
    {
      frequencies,
      volumeDisplacements: Float64Array.of(volume),
      dipoleMoments: Float64Array.of(dipole)
    },
    RADIATION_OPTIONS
  );
  const [farFieldDamping] = computeThinBodyRadiationDampingRatios(
    frequencies,
    Float64Array.of(pressure),
    RADIATION_OPTIONS
  );
  expect(Math.abs(farFieldDamping / compactDamping - 1)).toBeLessThanOrEqual(0.01);
}

function computeReferenceCylinderCorrection(phase: number): number {
  // A five-point finite difference of H₁^(2) avoids the derivative recurrence under test.
  const step = 1e-4 * phase;
  const derivative = (evaluate: (argument: number) => number) =>
    (8 * (evaluate(phase + step) - evaluate(phase - step)) -
      (evaluate(phase + 2 * step) - evaluate(phase - 2 * step))) /
    (12 * step);
  const magnitude = Math.hypot(
    derivative(argument => computeBesselJ(1, argument)),
    derivative(argument => computeBesselY(1, argument))
  );
  return 2 / (Math.PI * phase ** 2 * magnitude);
}

test('a rigid cylinder approaches the compact dipole at ka = 1e-3', () => {
  const wavenumber = 1;
  const length = 160;
  const line = createRigidLine(length, wavenumber, 512);
  // A tapered standing wave concentrates radiation near the axis. The leading correction
  // is x² log(x), so at this ka the broadside difference alone exceeds one part per million.
  const modeShapes = line.modeShapes.map((_, index) => {
    const position = line.samplePositions[3 * index];
    return Math.cos((Math.PI * position) / length) ** 2 * Math.cos(0.97 * wavenumber * position);
  });
  const input = {...line, modeShapes, outerRadius: 1e-3 / wavenumber};
  const [compact] = computeSlenderTubeRadiationWeights(input, RADIATION_OPTIONS);
  const [rigid] = computeSlenderTubeRadiationWeights(
    {...input, crossSection: 'rigid-cylinder'},
    RADIATION_OPTIONS
  );
  const relativeError = rigid / compact - 1;
  console.log('Compact cylinder limit', {relativeError});
  expect(Math.abs(relativeError)).toBeLessThan(1e-6);
});

test.each([
  0.5, 2
])('matches the rigid-cylinder spherical RMS at kL = 10 and ka = %s', radiusPhase => {
  const length = 1;
  const lengthPhase = 10;
  const wavenumber = lengthPhase / length;
  const outerRadius = radiusPhase / wavenumber;
  const line = createRigidLine(length, wavenumber, 512);
  const [actual] = computeSlenderTubeRadiationWeights(
    {...line, outerRadius, crossSection: 'rigid-cylinder'},
    RADIATION_OPTIONS
  );
  const meanSquare = computeMidpointMean(12000, fraction => {
    const axialCosine = 2 * fraction - 1;
    const transverseSine = Math.sqrt(1 - axialCosine ** 2);
    // Independently integrate the real axial Fourier amplitude with Simpson's rule.
    // The imaginary part vanishes for a uniform velocity about the tube centre.
    const panelCount = 128;
    const axialPhase = lengthPhase * axialCosine;
    let axialSum = 2 * Math.cos(axialPhase / 2);
    for (let panel = 1; panel < panelCount; panel++) {
      const weight = panel % 2 === 0 ? 2 : 4;
      axialSum += weight * Math.cos(axialPhase * (panel / panelCount - 0.5));
    }
    const axialIntegral = (length * axialSum) / (3 * panelCount);
    const correction = computeReferenceCylinderCorrection(radiusPhase * transverseSine);
    return (transverseSine * correction * axialIntegral) ** 2 / 2;
  });
  const reference =
    computePressureScale(wavenumber) *
    wavenumber *
    2 *
    Math.PI *
    outerRadius ** 2 *
    Math.sqrt(meanSquare);
  const relativeError = actual / reference - 1;
  console.log('Rigid cylinder', {lengthPhase, radiusPhase, actual, reference, relativeError});
  expect(Math.abs(relativeError)).toBeLessThan(0.001);
  if (radiusPhase === 2) {
    console.log(
      'Cylinder correction C(x)',
      [0.5, 1, 2, 4].map(x => ({x, correction: computeReferenceCylinderCorrection(x)}))
    );
  }
});

test.each([
  false,
  true
])('matches the elliptic strip integral with varying width = %s', varyingWidth => {
  const length = 1;
  const wavenumber = 5 / length;
  const width = 3 / wavenumber;
  const sampleCount = 320;
  const {sampleLengths, ...line} = createRigidLine(length, wavenumber, sampleCount);
  const secondWidth = varyingWidth ? 0.65 * width : width;
  const widths = Float64Array.from({length: sampleCount}, (_, index) =>
    index < sampleCount / 2 ? width : secondWidth
  );
  const surface = {
    ...line,
    sampleAreas: sampleLengths.map((sampleLength, index) => sampleLength * widths[index]),
    stripWidth: varyingWidth ? widths : width,
    stripCrossSection: 'lamb-strip' as const
  };
  const actual = computeThinBodyRadiationWeights(surface, RADIATION_OPTIONS)[0];

  // Direct midpoint integration of each rectangular half. Separability lets us integrate x and
  // y independently, retaining their phase and coherently combining the two halves afterward.
  const meanSquare = computeMidpointMean(96, axialFraction => {
    const axialCosine = 2 * axialFraction - 1;
    const transverseCosine = Math.sqrt(1 - axialCosine ** 2);
    const halfLength = length / 2;
    const axialIntegral =
      halfLength *
      computeMidpointMean(256, fraction =>
        Math.cos(wavenumber * axialCosine * halfLength * (fraction - 0.5))
      );
    const halfCentrePhase = (wavenumber * axialCosine * halfLength) / 2;
    return computeMidpointMean(96, azimuthFraction => {
      const azimuth = 2 * Math.PI * azimuthFraction;
      const widthCosine = transverseCosine * Math.cos(azimuth);
      const normalCosine = transverseCosine * Math.sin(azimuth);
      const integrateWidth = (localWidth: number) => {
        const addedArea = (Math.PI * localWidth ** 2) / 4;
        return (
          addedArea *
          (4 / Math.PI) *
          computeMidpointMean(256, fraction => {
            const normalizedWidth = 2 * fraction - 1;
            const phase = (wavenumber * widthCosine * localWidth * normalizedWidth) / 2;
            return Math.sqrt(1 - normalizedWidth ** 2) * Math.cos(phase);
          })
        );
      };
      const left = integrateWidth(width);
      const right = integrateWidth(secondWidth);
      const real = (left + right) * Math.cos(halfCentrePhase);
      const imaginary = (left - right) * Math.sin(halfCentrePhase);
      return (axialIntegral * normalCosine) ** 2 * (real ** 2 + imaginary ** 2);
    });
  });
  const reference = computePressureScale(wavenumber) * wavenumber * Math.sqrt(meanSquare);
  const relativeError = actual / reference - 1;
  console.log('Lamb strip', {varyingWidth, actual, reference, relativeError});
  // 0.2% covers the midpoint integration of the square-root edge and both angle variables.
  expect(Math.abs(relativeError)).toBeLessThan(0.002);
});

test('Lamb strips recover the axial line as the width phase tends to zero', () => {
  const length = 1;
  const width = 1e-7;
  const {sampleLengths, ...line} = createRigidLine(length, 5, 64);
  const input = {
    ...line,
    sampleAreas: sampleLengths.map(sampleLength => width * sampleLength),
    stripWidth: width
  };
  const reference = computeThinBodyRadiationWeights(
    {...input, stripCrossSection: 'axial-line'},
    RADIATION_OPTIONS
  )[0];
  const actual = computeThinBodyRadiationWeights(
    {...input, stripCrossSection: 'lamb-strip'},
    RADIATION_OPTIONS
  )[0];
  const relativeError = actual / reference - 1;
  console.log('Narrow strip', {actual, reference, relativeError});
  // The width phase is 5e-7 and should change pressure by far less than one part per million.
  expect(Math.abs(relativeError)).toBeLessThan(1e-6);
});

test('matches boxed circular piston directivity and its compact pressure', () => {
  const radius = 0.4;
  const radialCount = 24;
  const angularCount = 72;
  const sampleCount = radialCount * angularCount;
  const area = Math.PI * radius ** 2;
  const radiusPhases = [0.01, 1, 3];
  const samplePositions = new Float64Array(3 * sampleCount);
  for (let ring = 0; ring < radialCount; ring++) {
    const ringRadius = radius * Math.sqrt((ring + 0.5) / radialCount);
    for (let index = 0; index < angularCount; index++) {
      const angle = (2 * Math.PI * index) / angularCount;
      const offset = 3 * (ring * angularCount + index);
      samplePositions[offset] = ringRadius * Math.cos(angle);
      samplePositions[offset + 1] = ringRadius * Math.sin(angle);
    }
  }
  const actual = computeBoxedPlateRadiationWeights(
    {
      frequencies: Float64Array.from(
        radiusPhases,
        phase => (phase * RADIATION_OPTIONS.speedOfSound) / (2 * Math.PI * radius)
      ),
      modeCount: radiusPhases.length,
      modeShapes: new Float64Array(sampleCount * radiusPhases.length).fill(1),
      samplePositions,
      sampleAreas: new Float64Array(sampleCount).fill(area / sampleCount)
    },
    RADIATION_OPTIONS
  );
  for (const [index, radiusPhase] of radiusPhases.entries()) {
    const compactPressure = computePressureScale(radiusPhase / radius) * area;
    // Rayleigh's circular piston directivity, with simple-source pressure into full space.
    const reference =
      compactPressure *
      Math.sqrt(
        computeMidpointMean(4096, normalCosine => {
          const phase = radiusPhase * Math.sqrt(1 - normalCosine ** 2);
          return ((2 * computeBesselJ(1, phase)) / phase) ** 2;
        })
      );
    const relativeError = actual[index] / reference - 1;
    console.log('Boxed piston', {radiusPhase, actual: actual[index], reference, relativeError});
    // 0.5% covers the disc quadrature; a one-sided Rayleigh pressure would be twice as large.
    expect(Math.abs(relativeError)).toBeLessThan(0.005);
    if (index === 0) {
      const compactError = actual[index] / compactPressure - 1;
      console.log('Compact piston', {compactPressure, compactError});
      // The leading compact approximation error at ka = 0.01 is of order (ka)².
      expect(Math.abs(compactError)).toBeLessThan(1e-4);
      expectCompactDamping(
        (radiusPhase * RADIATION_OPTIONS.speedOfSound) / (2 * Math.PI * radius),
        actual[index],
        area,
        0
      );
    }
  }
});

test('recovers the compact dipole of two antiphase halves of a boxed square plate', () => {
  const length = 0.6;
  const wavenumber = 0.1 / length;
  const sideCount = 32;
  const sampleCount = sideCount ** 2;
  const samplePositions = new Float64Array(3 * sampleCount);
  const modeShapes = new Float64Array(sampleCount);
  for (let column = 0; column < sideCount; column++) {
    for (let row = 0; row < sideCount; row++) {
      const index = column * sideCount + row;
      samplePositions[3 * index] = length * ((column + 0.5) / sideCount - 0.5);
      samplePositions[3 * index + 1] = length * ((row + 0.5) / sideCount - 0.5);
      samplePositions[3 * index + 2] = column; // This coordinate is outside the planar integral.
      modeShapes[index] = column < sideCount / 2 ? -1 : 1;
    }
  }
  const actual = computeBoxedPlateRadiationWeights(
    {
      frequencies: Float64Array.of((wavenumber * RADIATION_OPTIONS.speedOfSound) / (2 * Math.PI)),
      modeCount: 1,
      modeShapes,
      samplePositions,
      sampleAreas: new Float64Array(sampleCount).fill(length ** 2 / sampleCount)
    },
    RADIATION_OPTIONS
  )[0];
  // Integrating |x| over the square gives L³/4. The plane dipole has mean cos² = 1/3.
  const reference =
    (computePressureScale(wavenumber) * wavenumber * length ** 3) / (4 * Math.sqrt(3));
  const relativeError = actual / reference - 1;
  console.log('Boxed antiphase plate', {actual, reference, relativeError});
  // 1% covers the finite phase at kL = 0.1.
  expect(Math.abs(relativeError)).toBeLessThan(0.01);
});

test('tubular bell defaults to the transverse dipole with far-field power damping', () => {
  const material = MATERIALS.brass;
  const outerRadius = 0.019;
  const wallThickness = 0.0015;
  const length = solveTubularBellLength(440, outerRadius, wallThickness, material);
  const options = {material, outerRadius, wallThickness, length};
  const legacyOptions = {
    radiationModel: 'line-volume',
    radiationDamping: 'compact-multipole'
  } as const;
  const legacy = createTubularBellModel({...options, ...legacyOptions});
  const corrected = createTubularBellModel({
    ...options,
    radiationModel: 'transverse-dipole',
    radiationDamping: 'compact-multipole'
  });
  const correctedDefaults = createTubularBellModel({
    ...options,
    radiationModel: 'transverse-dipole',
    radiationDamping: 'far-field-power'
  });
  expectSameRadiation(createTubularBellModel(options), correctedDefaults);
  expectSameRadiation(createTubularBell(69).model, correctedDefaults);
  expectSameRadiation(createTubularBell(69, legacyOptions).model, legacy);
  expectSameRadiation(
    createTubularBell(69, {radiationModel: 'line-volume', radiationDamping: 'far-field-power'})
      .model,
    legacy
  );
  expect(corrected.radiationWeights[0]).toBe(1);
  expect(corrected.relativeRadiationOutputGain).toBeUndefined();
  expect(corrected.dampingRatios).toStrictEqual(legacy.dampingRatios);
  const ratios = corrected.radiationWeights
    .slice(1)
    .map((weight, index) => weight / legacy.radiationWeights[index + 1]);
  console.log('Bell mode 2–10 corrected/legacy', Array.from(ratios));
  expect(Math.min(...ratios)).toBeGreaterThan(1);
});

test('bell axial quadrature resolves rapid propagation phase at the highest mode', () => {
  // A deliberately short tube stresses axial quadrature for the transverse dipole model.
  const length = 0.25;
  const outerRadius = 0.019;
  const wallThickness = 0.0015;
  const modeCount = 10;
  const material = MATERIALS.brass;
  const model = createTubularBellModel({
    length,
    outerRadius,
    wallThickness,
    modeCount,
    material,
    radiationModel: 'transverse-dipole'
  });
  const reference = computeReferenceBellWeights(model, {
    length,
    outerRadius,
    wallThickness,
    material
  });
  const relativeError = Math.max(
    ...model.radiationWeights.map((weight, index) =>
      Math.abs((weight * reference[0]) / reference[index] - 1)
    )
  );
  console.log('Bell quadrature stress case', {relativeError});
  // The finer numerical reference uses the public beam builder's float32 shapes and positions.
  expect(relativeError).toBeLessThan(2e-6);
});

function computeReferenceBellWeights(
  {frequencies, modeCount}: ModalModel,
  {length, outerRadius, wallThickness, material}: TubularBellModelOptions
) {
  const highestPhase = (2 * Math.PI * frequencies[modeCount - 1] * length) / SPEED_OF_SOUND_IN_AIR;
  const sampleCount = 2 * (Math.ceil(highestPhase) + modeCount);
  const {nodes, weights} = createUnitQuadrature(sampleCount);
  const samplePositions = new Float64Array(3 * sampleCount);
  for (let index = 0; index < sampleCount; index++) {
    samplePositions[3 * index] = nodes[index] * length;
  }
  const innerRadius = outerRadius - wallThickness;
  const thickness = Math.sqrt(3 * (outerRadius ** 2 + innerRadius ** 2));
  const beam = createBarModalModel({
    length,
    width: (Math.PI * wallThickness * (outerRadius + innerRadius)) / thickness,
    thickness,
    material,
    modeCount,
    vertexPositions: new Float32Array(samplePositions)
  });
  return computeSlenderTubeRadiationWeights(
    {
      frequencies,
      modeCount,
      modeShapes: beam.modeShapes,
      samplePositions,
      sampleLengths: weights.map(weight => weight * length),
      outerRadius,
      crossSection: 'rigid-cylinder'
    },
    {airDensity: AIR_DENSITY, speedOfSound: SPEED_OF_SOUND_IN_AIR}
  );
}

test('harp defaults to compact monopole and the boxed board radiates antisymmetric modes', () => {
  const legacy = createHarpSoundboardModel({
    radiationModel: 'compact-monopole',
    radiationDamping: 'compact-monopole'
  });
  const corrected = createHarpSoundboardModel({radiationModel: 'boxed-simple-source'});
  expectSameRadiation(createHarpSoundboardModel(), legacy);
  expect(corrected.dampingRatios).toStrictEqual(legacy.dampingRatios);
  const antisymmetric = Array.from(corrected.radiationWeights).filter(
    (_, index) => Math.abs(legacy.radiationWeights[index]) < 1e-6
  );
  expect(antisymmetric.length).toBeGreaterThan(0);
  expect(Math.min(...antisymmetric)).toBeGreaterThanOrEqual(0.05);

  // A thinner equivalent plate lowers the mode frequencies while keeping the original geometry.
  // The compact reference applies to this acoustically compact fundamental.
  const compactLegacy = createHarpSoundboardModel({
    thickness: 0.001,
    modeCount: 1,
    radiationModel: 'compact-monopole'
  });
  const compactCorrected = createHarpSoundboardModel({
    thickness: 0.001,
    modeCount: 1,
    radiationModel: 'boxed-simple-source'
  });
  const modeOneOutput = (model: typeof legacy) =>
    (model.relativeRadiationOutputGain ?? 1) * model.radiationWeights[0];
  const compactOutputRatio = modeOneOutput(compactCorrected) / modeOneOutput(compactLegacy);
  console.log('Boxed harp', {
    antisymmetric,
    nominalOutputRatio: modeOneOutput(corrected) / modeOneOutput(legacy),
    compactOutputRatio
  });
  // 2% covers the remaining propagation phase of the compact fundamental.
  expect(Math.abs(compactOutputRatio - 1)).toBeLessThan(0.02);
});

test.each([
  'euler-bernoulli',
  'timoshenko'
] as const)('marimba-sized undercut bar defaults to the Lamb strip with %s kinematics', beamTheory => {
  const options = {
    length: 0.4,
    width: 0.055,
    thickness: 0.02,
    material: MATERIALS['wood-rosewood'],
    beamTheory,
    modeCount: 8,
    undercut: {length: 0.21, depth: 0.008}
  };
  const legacy = createUndercutBarModel({...options, stripCrossSection: 'axial-line'});
  const corrected = createUndercutBarModel({...options, stripCrossSection: 'lamb-strip'});
  const defaultModel = createUndercutBarModel(options);
  expectSameRadiation(defaultModel, corrected);
  const relativeError = corrected.radiationWeights[0] / legacy.radiationWeights[0] - 1;
  const lastModeRatio = corrected.radiationWeights[7] / legacy.radiationWeights[7];
  console.log('Marimba bar', {beamTheory, relativeError, lastModeRatio});
  // Relative weights keep the fundamental within 0.5% while the width phase reduces upper modes.
  expect(Math.abs(relativeError)).toBeLessThan(0.005);
  expect(lastModeRatio).toBeLessThan(0.9);
  expect(corrected.dampingRatios[7]).toBeLessThan(legacy.dampingRatios[7]);
});

test('uniform marimba retains its absolute fundamental pressure with width phase', () => {
  const options = {
    length: 0.4,
    width: 0.055,
    thickness: 0.02,
    material: MATERIALS['wood-rosewood'],
    modeCount: 8
  };
  const bar = {...options, radiationModel: 'thin-body-dipole' as const};
  const legacy = createBarModalModel({...bar, stripCrossSection: 'axial-line'});
  const corrected = createBarModalModel({...bar, stripCrossSection: 'lamb-strip'});
  const freeFreeBar = createFreeFreeBarModel({...options, stripCrossSection: 'lamb-strip'});
  expectSameRadiation(
    createFreeFreeBarModel(options),
    createFreeFreeBarModel({...options, stripCrossSection: 'lamb-strip'})
  );
  const actual = corrected.radiationWeights[0];
  const reference = legacy.radiationWeights[0];
  const relativeError = actual / reference - 1;
  console.log('Uniform marimba fundamental', {actual, reference, relativeError});
  // A 0.5% bound allows the small width phase at mode one before relative normalization.
  expect(Math.abs(relativeError)).toBeLessThan(0.005);
  expect(freeFreeBar.radiationWeights).toStrictEqual(
    corrected.radiationWeights.map(weight => weight / actual)
  );
});

function expectSameRadiation(actual: ModalModel, expected: ModalModel) {
  for (const key of ['dampingRatios', 'radiationWeights'] as const) {
    expect(new Uint8Array(actual[key].buffer)).toStrictEqual(new Uint8Array(expected[key].buffer));
  }
  expect(actual.relativeRadiationOutputGain).toBe(expected.relativeRadiationOutputGain);
}

function expectFarFieldDamping(
  model: ModalModel,
  structuralDamping: Float64Array,
  absoluteWeights: Float64Array,
  relativeTolerance: number
) {
  const listenerDistance = 1;
  const energy = 0.5; // Unit modal mass and unit peak modal velocity.
  for (const [index, frequency] of model.frequencies.entries()) {
    const pressure = absoluteWeights[index];
    const power =
      (4 * Math.PI * listenerDistance ** 2 * pressure ** 2) /
      (2 * AIR_DENSITY * SPEED_OF_SOUND_IN_AIR);
    const radiationDamping = power / (2 * (2 * Math.PI * frequency) * energy);
    const actual = model.dampingRatios[index] - structuralDamping[index];
    expect(Math.abs(actual - radiationDamping), `mode ${index + 1}`).toBeLessThan(
      2e-16 + relativeTolerance * radiationDamping
    );
  }
}

function printDampingComparison(
  title: string,
  legacy: ModalModel,
  farField: ModalModel,
  labels?: string[],
  structuralDamping?: number
) {
  const timeToDecay = (frequency: number, damping: number) =>
    (3 * Math.log(10)) / (damping * 2 * Math.PI * frequency);
  console.log(title);
  console.table(
    Array.from(farField.frequencies, (frequency, index) => {
      const legacyDamping = legacy.dampingRatios[index];
      const newDamping = farField.dampingRatios[index];
      return {
        mode: labels?.[index] ?? index + 1,
        'f (Hz)': frequency.toFixed(2),
        'ζ legacy': legacyDamping.toExponential(5),
        'ζ new': newDamping.toExponential(5),
        ...(structuralDamping === undefined
          ? {}
          : {'ζ rad new': (newDamping - structuralDamping).toExponential(5)}),
        'T60 legacy (s)': timeToDecay(frequency, legacyDamping).toFixed(5),
        'T60 new (s)': timeToDecay(frequency, newDamping).toFixed(5)
      };
    })
  );
}

test('tubular bell adds rigid-cylinder power damping to the brass material loss', () => {
  const material = MATERIALS.brass;
  const outerRadius = 0.019;
  const wallThickness = 0.0015;
  const length = solveTubularBellLength(440, outerRadius, wallThickness, material);
  const options = {length, outerRadius, wallThickness, material};
  const legacy = createTubularBell(69).model;
  const farField = createTubularBell(69, {
    radiationModel: 'transverse-dipole',
    radiationDamping: 'far-field-power'
  }).model;
  expectSameRadiation(
    farField,
    createTubularBellModel({
      ...options,
      radiationModel: 'transverse-dipole',
      radiationDamping: 'far-field-power'
    })
  );
  const absoluteWeights = computeReferenceBellWeights(farField, options);
  const materialDamping = new Float64Array(farField.modeCount).fill(material.lossFactor / 2);
  // The reference beam uses float32 positions and displacements. Squaring its pressure
  // doubles the relative quadrature error in the radiation part of the damping.
  expectFarFieldDamping(farField, materialDamping, absoluteWeights, 4e-6);
  printDampingComparison('A4 tubular bell', legacy, farField);

  const nearCritical = createTubularBellModel({
    ...options,
    material: {...material, lossFactor: 1.997999999},
    modeCount: 1,
    radiationModel: 'transverse-dipole',
    radiationDamping: 'far-field-power'
  });
  expect(nearCritical.dampingRatios[0]).toBe(0.999);
});

test('harp board uses boxed power damping only when air damping is enabled', () => {
  const options = {
    radiationModel: 'boxed-simple-source',
    radiationDamping: 'far-field-power'
  } as const;
  const legacy = createHarpSoundboardModel();
  const farField = createHarpSoundboardModel(options);
  const structural = createHarpSoundboardModel({...options, includeRadiationDamping: false});
  const compact = createHarpSoundboardModel({includeRadiationDamping: false});
  expect(structural.dampingRatios).toStrictEqual(compact.dampingRatios);
  expect(farField.radiationWeights).toStrictEqual(structural.radiationWeights);
  expect(() => createHarpSoundboardModel({radiationDamping: 'far-field-power'})).toThrow(
    RangeError
  );
  // Boxed playback stores pressure relative to the first mode and expresses its gain in
  // volume-velocity units. Restore the absolute 1 m pressure before computing power.
  const referencePressure =
    ((farField.relativeRadiationOutputGain ?? 1) * AIR_DENSITY * farField.frequencies[0]) / 2;
  const absoluteWeights = farField.radiationWeights.map(weight => weight * referencePressure);
  expectFarFieldDamping(farField, structural.dampingRatios, absoluteWeights, 1e-12);
  printDampingComparison('Harp soundboard', legacy, farField);
});

test('timpani agrees with an analytic polar power integral for all 18 air-loaded modes', () => {
  const radius = 0.4;
  const surfaceDensity = 1380 * 0.00019;
  const tension = solveTimpaniTension(110, radius, surfaceDensity);
  const options = {radius, surfaceDensity, tension};
  const legacy = createTimpaniModel({...options, radiationDamping: 'fixed-axisymmetric'});
  const farField = createTimpaniModel({...options, radiationDamping: 'far-field-power'});
  expectSameRadiation(createTimpaniModel(options), legacy);
  expectSameRadiation(createTimpani(45).model, legacy);
  expectSameRadiation(createTimpani(45, {radiationDamping: 'far-field-power'}).model, farField);
  expect(farField.radiationWeights).toStrictEqual(legacy.radiationWeights);
  const filmDamping = 0.006 / 2;
  const {
    frequencies: roots,
    circularOrders,
    radialOrders
  } = computeMembraneFrequencies({
    radius: 1,
    tension: (2 * Math.PI) ** 2,
    arealDensity: 1,
    modeCount: 48,
    includeDegenerateModes: false
  });
  const modes = Array.from(roots, (root, index) => ({
    root,
    circularOrder: circularOrders[index],
    radialOrder: radialOrders[index]
  })).filter(({circularOrder, radialOrder}) => circularOrder <= 5 && radialOrder <= 3);
  expect(modes).toHaveLength(18);
  const {nodes, weights} = createUnitQuadrature(48);
  const absoluteWeights = Float64Array.from(modes, ({root, circularOrder, radialOrder}, index) => {
    const angularFrequency = 2 * Math.PI * farField.frequencies[index];
    const radiusPhase = (angularFrequency * radius) / SPEED_OF_SOUND_IN_AIR;
    // Infer the effective areal mass from the air-loaded frequency and the membrane equation.
    const effectiveDensity = tension * (root / (radius * angularFrequency)) ** 2;
    const rimValue = computeBesselJ(circularOrder + 1, root);
    const angularNorm = circularOrder === 0 ? 2 * Math.PI : Math.PI;
    const normalization =
      1 / Math.sqrt((effectiveDensity * radius ** 2 * angularNorm * rimValue ** 2) / 2);
    if (circularOrder === 0) {
      // The structural samples are stored in float32 before and after air-mass scaling.
      expect(Math.abs(farField.modeShapes[index] / normalization - 1)).toBeLessThan(1.2e-7);
      const samples = sampleCircularModes(
        [
          {
            mode: {root, circularOrder, radialOrder, frequency: farField.frequencies[index]},
            sine: false
          }
        ],
        radius,
        (_, fraction) => normalization * computeBesselJ(0, root * fraction),
        radiusPhase
      );
      expect(samples.sampleAreas.reduce((sum, area) => sum + area, 0)).toBeCloseTo(
        Math.PI * radius ** 2,
        12
      );
      const volume = samples.sampleAreas.reduce(
        (sum, area, sample) => sum + area * samples.modeShapes[sample],
        0
      );
      expect(volume).toBeCloseTo((2 * Math.PI * radius ** 2 * normalization * rimValue) / root, 12);
    }

    // Azimuthal integration reduces to cos(mφ) times the radial Hankel transform.
    // Its squared azimuthal mean is 1 for m=0 and 1/2 otherwise.
    const meanSquare =
      weights.reduce((sum, weight, direction) => {
        const phase = radiusPhase * Math.sqrt(1 - nodes[direction] ** 2);
        const projection =
          Math.abs(phase - root) < 1e-8 * root
            ? rimValue ** 2 / 2
            : (root * rimValue * computeBesselJ(circularOrder, phase)) / (root ** 2 - phase ** 2);
        return sum + weight * projection ** 2;
      }, 0) * (circularOrder === 0 ? 1 : 0.5);
    return (
      (AIR_DENSITY * angularFrequency * radius ** 2 * normalization * Math.sqrt(meanSquare)) / 2
    );
  });
  expectFarFieldDamping(farField, new Float64Array(18).fill(filmDamping), absoluteWeights, 1e-8);
  expect(legacy.dampingRatios[0] - filmDamping).toBe(0.017);
  const fundamentalRadiationDamping = farField.dampingRatios[0] - filmDamping;
  expect(fundamentalRadiationDamping).toBeGreaterThan(0);
  expect(fundamentalRadiationDamping).toBeLessThan(0.017);
  printDampingComparison(
    'A2 timpani (pitch mode 1,1)',
    legacy,
    farField,
    modes.map(({circularOrder, radialOrder}) => `(${circularOrder},${radialOrder})`),
    filmDamping
  );
});
