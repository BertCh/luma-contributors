// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// biome-ignore-all lint/suspicious/noConsole: Report model convergence and acoustics measurements.

import {beforeAll, describe, expect, it} from 'vitest';
import {MATERIALS, VIOLIN_SPRUCE} from '../../src/modal-analysis/materials';
import type {ModalModel} from '../../src/modal-analysis/modal-model';
import {computeRectangularPlateFrequencies} from '../../src/modal-analysis/plate-modes';
import {computeSphericalMonopoleRadiation} from '../../src/modal-analysis/radiation';
import {computeSkewSymmetricSchurDecomposition} from '../../src/modal-analysis/structural-acoustic/skew-symmetric-decomposition';
import {createHarpBodyModel} from '../../src/physical-synthesis';
import {
  getHarpSoundboardParameters,
  solveHarpBody,
  solveHarpMomentumModes
} from '../../src/physical-synthesis/harp-body';
import {
  solveHarpSoundboard,
  type HarpSoundboardParameters
} from '../../src/physical-synthesis/harp-soundboard';
import {
  createHarpSoundboardModel,
  ModalBodyCoupling
} from '../../src/physical-synthesis/modal-body';

const TWO_PI = 2 * Math.PI;
const BRIDGE_POINT = [0.076, 0.15, 0] as const;
const format = (values: Float64Array) => Array.from(values, value => value.toFixed(2)).join(', ');
const relativeError = (actual: number, expected: number) => Math.abs(actual / expected - 1);

describe('harp soundboard Ritz modes', () => {
  it('matches simply supported isotropic and orthotropic rectangles', () => {
    const rectangle: HarpSoundboardParameters = {
      length: 1.1,
      bassWidth: 0.4,
      trebleWidth: 0.4,
      bassThickness: 0.007,
      trebleThickness: 0.007,
      material: MATERIALS.spruce,
      longitudinalOrder: 12,
      transverseOrder: 8
    };
    const isotropic = computeRectangularPlateFrequencies({
      lengthX: rectangle.length,
      lengthY: rectangle.bassWidth,
      thickness: rectangle.bassThickness,
      material: rectangle.material,
      modeCount: 10
    });
    const orthotropic = VIOLIN_SPRUCE.orthotropic!;
    const {
      longitudinalModulus,
      radialModulus,
      longitudinalRadialPoissonRatio,
      longitudinalRadialShearModulus
    } = orthotropic;
    const rigidityScale = rectangle.bassThickness ** 3 / 12;
    const planeStress =
      1 - (longitudinalRadialPoissonRatio ** 2 * radialModulus) / longitudinalModulus;
    const rigidityX = (radialModulus * rigidityScale) / planeStress;
    const rigidityY = (longitudinalModulus * rigidityScale) / planeStress;
    const mixedRigidity =
      longitudinalRadialPoissonRatio * rigidityX +
      2 * longitudinalRadialShearModulus * rigidityScale;
    const analytic = [];
    for (let along = 1; along <= 12; along++) {
      for (let across = 1; across <= 8; across++) {
        const alongRate = along / rectangle.length;
        const acrossRate = across / rectangle.bassWidth;
        analytic.push(
          (Math.PI ** 2 / TWO_PI) *
            Math.sqrt(
              (rigidityX * alongRate ** 4 +
                2 * mixedRigidity * alongRate ** 2 * acrossRate ** 2 +
                rigidityY * acrossRate ** 4) /
                (VIOLIN_SPRUCE.density * rectangle.bassThickness)
            )
        );
      }
    }
    analytic.sort((first, second) => first - second);
    for (const [material, expected] of [
      [MATERIALS.spruce, isotropic],
      [VIOLIN_SPRUCE, analytic]
    ] as const) {
      const modes = solveHarpSoundboard({...rectangle, material});
      const frequencies = modes.angularFrequencies.slice(0, 10).map(rate => rate / TWO_PI);
      const error = Math.max(
        ...frequencies.map((frequency, mode) => relativeError(frequency, expected[mode]))
      );
      console.log(
        `Harp rectangular ${material.name} check (Hz): ${format(frequencies)}; max relative error ${error}`
      );
      expect(error).toBeLessThan(0.005);
    }
  });

  it('matches the midspan rib limits on a uniform rectangle', () => {
    const material = MATERIALS.spruce;
    const rectangle: HarpSoundboardParameters = {
      length: 1,
      bassWidth: 0.4,
      trebleWidth: 0.4,
      bassThickness: 0.007,
      trebleThickness: 0.007,
      material,
      longitudinalOrder: 2,
      transverseOrder: 3
    };
    const rib = {positions: [0.5], width: 0.012, height: 0.01};
    const spruceElasticity = VIOLIN_SPRUCE.orthotropic!;
    const stiffModulus = 1000 * spruceElasticity.longitudinalModulus;
    const stiffnessOnly = {
      ...VIOLIN_SPRUCE,
      density: 0,
      orthotropic: {...spruceElasticity, longitudinalModulus: stiffModulus}
    };
    const massOnly = {...material, youngsModulus: 0};
    const bare = solveHarpSoundboard(rectangle).angularFrequencies;
    const stiff = solveHarpSoundboard({
      ...rectangle,
      ribs: {...rib, material: stiffnessOnly}
    }).angularFrequencies;
    const heavy = solveHarpSoundboard({
      ...rectangle,
      ribs: {...rib, material: massOnly}
    }).angularFrequencies;
    const plateRigidity =
      (material.youngsModulus * rectangle.bassThickness ** 3) /
      (12 * (1 - material.poissonRatio ** 2));
    const plateIntegral = (rectangle.length * rectangle.bassWidth) / 4;
    const plateMass = material.density * rectangle.bassThickness * plateIntegral;
    const lineMass = massOnly.density * rib.width * rib.height;
    const ribRigidity = (stiffModulus * rib.width * rib.height ** 3) / 12;
    const expectedStiff = [];
    const expectedHeavy = [];
    // Midspan is a node of the second longitudinal sine. For the first sine,
    // the rib contributes width/2 times its line mass and bending rigidity.
    for (let along = 1; along <= rectangle.longitudinalOrder; along++) {
      const longitudinalRate = (along * Math.PI) / rectangle.length;
      const ribIntegral = along === 1 ? rectangle.bassWidth / 2 : 0;
      for (let across = 1; across <= rectangle.transverseOrder; across++) {
        const transverseRate = (across * Math.PI) / rectangle.bassWidth;
        const plateStiffness =
          plateRigidity * plateIntegral * (longitudinalRate ** 2 + transverseRate ** 2) ** 2;
        expectedStiff.push(
          Math.sqrt((plateStiffness + ribRigidity * ribIntegral * transverseRate ** 4) / plateMass)
        );
        expectedHeavy.push(Math.sqrt(plateStiffness / (plateMass + lineMass * ribIntegral)));
      }
    }
    expectedStiff.sort((first, second) => first - second);
    expectedHeavy.sort((first, second) => first - second);
    for (const [mode, rate] of bare.entries()) {
      expect(stiff[mode] / rate).toBeGreaterThanOrEqual(1 - 1e-10);
      expect(heavy[mode] / rate).toBeLessThanOrEqual(1 + 1e-10);
      expect(relativeError(stiff[mode], expectedStiff[mode])).toBeLessThan(1e-10);
      expect(relativeError(heavy[mode], expectedHeavy[mode])).toBeLessThan(1e-10);
    }
  });

  it('converges the first ten tapered soundboard modes with the string bar', () => {
    const parameters = getHarpSoundboardParameters(1.4, 0.3);
    const standard = solveHarpSoundboard(parameters);
    const fine = solveHarpSoundboard({...parameters, longitudinalOrder: 36, transverseOrder: 9});
    const standardFrequencies = standard.angularFrequencies.slice(0, 10).map(rate => rate / TWO_PI);
    const fineFrequencies = fine.angularFrequencies.slice(0, 10).map(rate => rate / TWO_PI);
    const error = Math.max(
      ...standardFrequencies.map((frequency, mode) =>
        relativeError(frequency, fineFrequencies[mode])
      )
    );
    console.log(`Harp soundboard first 10 (Hz), 28×7: ${format(standardFrequencies)}`);
    console.log(
      `Harp soundboard first 10 (Hz), 36×9: ${format(fineFrequencies)}; max relative change ${error}`
    );
    expect(error).toBeLessThan(0.005);
    expect(standardFrequencies[0]).toBeGreaterThan(100);
    expect(standardFrequencies[0]).toBeLessThan(150);
  });
});

it('adds modes below 400 Hz with a ribbed board and flexible back', () => {
  const options = {maximumFrequency: 400, columns: 9, rows: 5};
  const board = createHarpBodyModel({...options, density: 'board-only'});
  const flexible = solveHarpBody({...options, density: 'ribs-back'});
  expect(flexible.model.modeCount).toBeGreaterThan(board.modeCount);
  expect(flexible.cavity.openings).toHaveLength(5);
  const backCoupling = flexible.coupling.subarray(
    flexible.boardRates.length * flexible.cavityRates.length
  );
  expect(backCoupling.some(value => Math.abs(value) > 1e-6)).toBe(true);
  const backRadiation = flexible.volumeVelocities.subarray(
    flexible.boardSampleCount * flexible.model.modeCount,
    2 * flexible.boardSampleCount * flexible.model.modeCount
  );
  expect(backRadiation.some(value => Math.abs(value) > 1e-6)).toBe(true);
});

it('integrates the full-sphere phase between front and back monopoles', () => {
  const frequency = 1000;
  const depth = 0.29;
  const wavenumber = (TWO_PI * frequency) / 343;
  const {pressure, primaryPressure} = computeSphericalMonopoleRadiation({
    frequencies: Float64Array.of(frequency),
    samplePositions: Float64Array.of(0, 0, 0, 0, 0, -depth),
    volumeVelocities: Float64Array.of(1, -1),
    primarySampleCount: 1
  });
  const expected = Math.sqrt(2 - (2 * Math.sin(wavenumber * depth)) / (wavenumber * depth));
  expect(relativeError(pressure[0] / primaryPressure[0], expected)).toBeLessThan(1e-12);
});

it('matches the skew energy spectrum, including a zero cavity pole', () => {
  const boardRates = Float64Array.of(3.17, 8.34, 14.51);
  // Fixed draw from a seeded uniform distribution to keep the spectral check reproducible.
  const coupling = Float64Array.of(
    -0.6713,
    0.3647,
    1.0663,
    -0.1786,
    1.3342,
    0.5415,
    0.4599,
    -0.603,
    0.7471
  );

  for (const cavityRates of [
    Float64Array.of(5.92, 11.28, 18.73),
    Float64Array.of(0, 11.28, 18.73)
  ]) {
    const boardCount = boardRates.length;
    const fluidCount = cavityRates.length;
    const boardPositionStart = boardCount + fluidCount;
    const fluidPositionStart = boardPositionStart + boardCount;
    const size = fluidPositionStart + cavityRates.filter(rate => rate > 0).length;
    const skew = new Float64Array(size * size);
    function setSkew(row: number, column: number, value: number) {
      skew[row * size + column] = value;
      skew[column * size + row] = -value;
    }
    for (const [board, rate] of boardRates.entries()) {
      setSkew(board, boardPositionStart + board, -rate);
      for (let fluid = 0; fluid < fluidCount; fluid++) {
        setSkew(board, boardCount + fluid, coupling[board * fluidCount + fluid]);
      }
    }
    let fluidPosition = fluidPositionStart;
    for (const [fluid, rate] of cavityRates.entries()) {
      if (rate > 0) setSkew(boardCount + fluid, fluidPosition++, -rate);
    }
    const {frequencies} = computeSkewSymmetricSchurDecomposition(skew, size);
    const reduced = solveHarpMomentumModes(boardRates, cavityRates, coupling);
    expect(frequencies).toHaveLength(reduced.size);
    const error = Math.max(
      ...frequencies.map((frequency, mode) =>
        relativeError(Math.sqrt(reduced.eigenvalues[mode]), frequency)
      )
    );
    console.log(
      `Harp momentum vs skew relative error (first cavity rate ${cavityRates[0]} s⁻¹): ${error}`
    );
    expect(error).toBeLessThan(1e-9);
  }
});

describe('concert harp body', () => {
  let body: ReturnType<typeof solveHarpBody>;

  beforeAll(() => {
    const start = performance.now();
    body = solveHarpBody({});
    console.log(
      `Harp body build ${(performance.now() - start).toFixed(0)} ms; ${body.model.modeCount} modes`
    );
    console.log(`Harp uncoupled board (Hz): ${format(body.boardRates.map(rate => rate / TWO_PI))}`);
    console.log(
      `Harp uncoupled cavity (Hz): ${format(body.cavityRates.map(rate => rate / TWO_PI))}`
    );
    console.log(
      'Harp first 15 coupled modes (Hz, board energy fraction, relative pressure):',
      Array.from(body.model.frequencies.slice(0, 15), (frequency, mode) =>
        [
          frequency.toFixed(2),
          body.structuralEnergyFractions[mode].toFixed(3),
          body.model.radiationWeights[mode].toFixed(3)
        ].join(' ')
      ).join(' | ')
    );
  });

  it('returns an ordinary mass-normalized body with the required display and pressure layout', () => {
    const {model, pressure, cavity} = body;
    expect(cavity.openings).toHaveLength(5);
    expect(model.modeCount).toBeGreaterThan(15);
    expect(model.frequencies.at(-1)).toBeLessThanOrEqual(1700);
    expect(model.modalMasses).toBeUndefined();
    const {modes, boardRates, cavityRates} = body;
    for (let mode = 0; mode < model.modeCount; mode++) {
      let mass = 0;
      for (let board = 0; board < boardRates.length; board++) {
        mass += modes.eigenvectors[board * modes.size + mode] ** 2;
      }
      for (const [offset, fluid] of modes.oscillatoryModes.entries()) {
        const momentum = modes.eigenvectors[(boardRates.length + offset) * modes.size + mode];
        mass += (momentum / cavityRates[fluid]) ** 2;
      }
      expect(mass).toBeCloseTo(1, 12);
    }
    expect(model.radiationWeightUnits).toBe('relative-pascal-per-modal-velocity');
    expect(model.radiationWeights[0]).toBe(1);
    expect(model.relativeRadiationOutputGain).toBeCloseTo(
      (pressure[0] * 4 * Math.PI) / (cavity.fluid.density * TWO_PI * model.frequencies[0]),
      12
    );
    expect(model.vertexCount).toBe(57 * 17);
    expect(model.modeShapes).toHaveLength(model.vertexCount * model.modeCount);
    for (let column = 0; column < 57; column++) {
      for (let row = 0; row < 17; row++) {
        const vertex = column * 17 + row;
        expect(model.vertexPositions[3 * vertex]).toBeCloseTo((1.4 * column) / 56, 6);
        expect(model.vertexPositions[3 * vertex + 1]).toBeCloseTo(
          0.15 + (row / 16 - 0.5) * (0.5 - (0.4 * column) / 56),
          6
        );
        expect(model.vertexPositions[3 * vertex + 2]).toBe(0);
        if (column === 0 || column === 56 || row === 0 || row === 16) {
          expect(model.modeShapes[vertex * model.modeCount]).toBe(0);
        }
      }
    }
    const empty = createHarpBodyModel({maximumFrequency: 1, columns: 25, rows: 9});
    expect(empty.modeCount).toBe(0);
    expect(empty.vertexCount).toBe(25 * 9);
  });

  it('honors the mode cap, geometry, grid and damping options', () => {
    const options = {
      lengthX: 1.3,
      lengthY: 0.32,
      columns: 29,
      rows: 11,
      maximumFrequency: 400,
      modeCount: 3,
      structuralDampingRatio: 0.013,
      additionalCavityDampingRatio: 0.013
    };
    const lossOnly = createHarpBodyModel({...options, includeRadiationDamping: false});
    const radiating = createHarpBodyModel(options);
    expect(lossOnly.modeCount).toBe(3);
    expect(lossOnly.vertexCount).toBe(29 * 11);
    expect(lossOnly.vertexPositions[3 * 28 * 11]).toBeCloseTo(1.3, 6);
    expect(lossOnly.vertexPositions[1]).toBeCloseTo(0.32 / 2 - (5 * 0.32) / 3 / 2, 6);
    expect(lossOnly.frequencies).toEqual(radiating.frequencies);
    expect(lossOnly.radiationWeights).toEqual(radiating.radiationWeights);
    for (const [mode, damping] of lossOnly.dampingRatios.entries()) {
      expect(damping).toBeCloseTo(0.013, 12);
      expect(radiating.dampingRatios[mode]).toBeGreaterThan(damping);
    }
  });

  it('approaches the open-end Helmholtz mode for a stiff, light board', () => {
    const {boardRates, cavityRates, coupling} = body;
    const rigid = solveHarpMomentumModes(
      boardRates.map(rate => 1000 * rate),
      cavityRates,
      coupling.map(value => 2 * value)
    );
    const coupledFrequency = Math.sqrt(rigid.eigenvalues[0]) / TWO_PI;
    const cavityFrequency = cavityRates[0] / TWO_PI;
    console.log(
      `Harp stiff-board / air-only Helmholtz (Hz): ${coupledFrequency.toFixed(3)} / ${cavityFrequency.toFixed(3)}`
    );
    expect(relativeError(coupledFrequency, cavityFrequency)).toBeLessThan(0.001);
  });

  it('cancels the quasistatic board volume velocity at the holes', () => {
    const {
      model,
      cavity,
      cavityRates,
      boardRates,
      coupling,
      modes,
      volumeVelocities,
      boardSampleCount
    } = body;
    let boardVolume = 0;
    let holeVolume = 0;
    for (let sample = 0; sample < boardSampleCount; sample++) {
      boardVolume += volumeVelocities[sample * model.modeCount];
    }
    for (let hole = 0; hole < cavity.openings.length; hole++) {
      holeVolume += volumeVelocities[(boardSampleCount + hole) * model.modeCount];
    }
    const lowest = model.frequencies[0];
    expect(lowest).toBeLessThan(cavityRates[0] / TWO_PI);
    expect(holeVolume / boardVolume).toBeLessThan(0);

    // Freeze the lowest mode's board motion and evaluate the driven cavity at
    // longer wavelengths. This preserves its spatial distribution and takes ka → 0.
    const cancellation = [1, 0.5, 0.25, 0.125, 0].map(scale => {
      let volume = 0;
      for (const [fluid, rate] of cavityRates.entries()) {
        let interfaceVelocity = 0;
        for (let board = 0; board < boardRates.length; board++) {
          interfaceVelocity +=
            coupling[board * cavityRates.length + fluid] * modes.eigenvectors[board * modes.size];
        }
        for (const opening of cavity.openings) {
          volume +=
            (opening.openingPotentialIntegrals[fluid] * interfaceVelocity) /
            (opening.endCorrection * (rate ** 2 - (scale * lowest * TWO_PI) ** 2));
        }
      }
      return Math.abs((boardVolume + volume) / boardVolume);
    });
    console.log(
      `Harp board+hole volume residual at ${lowest.toFixed(2)} Hz and scaled (1, ½, ¼, ⅛, 0): ${cancellation.join(', ')}`
    );
    expect(cancellation[0]).toBeCloseTo(Math.abs((boardVolume + holeVolume) / boardVolume), 8);
    expect(cancellation[1]).toBeLessThan(cancellation[0]);
    expect(cancellation[2]).toBeLessThan(cancellation[1]);
    expect(cancellation[3]).toBeLessThan(0.05);
    expect(cancellation[4]).toBeLessThan(0.01);
  });

  it('matches direct integration of the actual undamped board and velocity-potential equations', () => {
    const {modes, boardRates, cavityRates, coupling} = body;
    const boardSize = boardRates.length;
    const fluidSize = cavityRates.length;
    const size = modes.size;
    expect(size).toBe(boardSize + fluidSize);
    function evaluateReducedState(time: number): Float64Array {
      const expected = new Float64Array(2 * size);
      for (const [index, mode] of [0, 6, 14].entries()) {
        const rate = Math.sqrt(modes.eigenvalues[mode]);
        const position = Math.cos(rate * time + index) / (index + 1);
        const velocity = (-rate * Math.sin(rate * time + index)) / (index + 1);
        for (let board = 0; board < boardSize; board++) {
          const shape = modes.eigenvectors[board * size + mode];
          expected[board] += position * shape;
          expected[size + board] += velocity * shape;
        }
        for (let fluid = 0; fluid < fluidSize; fluid++) {
          const momentum = modes.eigenvectors[(boardSize + fluid) * size + mode];
          let potentialRate = momentum;
          for (let board = 0; board < boardSize; board++) {
            potentialRate -=
              coupling[board * fluidSize + fluid] * modes.eigenvectors[board * size + mode];
          }
          expected[boardSize + fluid] -= (velocity * momentum) / cavityRates[fluid] ** 2;
          expected[size + boardSize + fluid] += position * potentialRate;
        }
      }
      return expected;
    }

    function computeDerivative(state: Float64Array, derivative: Float64Array) {
      derivative.set(state.subarray(size));
      for (let fluid = 0; fluid < fluidSize; fluid++) {
        derivative[size + boardSize + fluid] =
          -(cavityRates[fluid] ** 2) * state[boardSize + fluid];
      }
      for (let board = 0; board < boardSize; board++) {
        let acceleration = -(boardRates[board] ** 2) * state[board];
        for (let fluid = 0; fluid < fluidSize; fluid++) {
          const coefficient = coupling[board * fluidSize + fluid];
          acceleration += coefficient * state[size + boardSize + fluid];
          derivative[size + boardSize + fluid] -= coefficient * state[size + board];
        }
        derivative[size + board] = acceleration;
      }
    }

    const state = evaluateReducedState(0);
    const scratch = new Float64Array(state.length);
    const stages = Array.from({length: 4}, () => new Float64Array(state.length));
    const stepSize = 1e-5;
    let maxError = 0;
    for (let step = 1; step <= 1000; step++) {
      computeDerivative(state, stages[0]);
      for (let stage = 1; stage <= 3; stage++) {
        const scale = stage === 3 ? stepSize : stepSize / 2;
        for (let index = 0; index < state.length; index++) {
          scratch[index] = state[index] + scale * stages[stage - 1][index];
        }
        computeDerivative(scratch, stages[stage]);
      }
      for (let index = 0; index < state.length; index++) {
        state[index] +=
          (stepSize / 6) *
          (stages[0][index] + 2 * stages[1][index] + 2 * stages[2][index] + stages[3][index]);
      }
      if (step % 100 === 0) {
        const expected = evaluateReducedState(step * stepSize);
        let error = 0;
        let energy = 0;
        for (let index = 0; index < state.length; index++) {
          const scale =
            index < boardSize
              ? boardRates[index]
              : index < size
                ? cavityRates[index - boardSize]
                : 1;
          error += (scale * (state[index] - expected[index])) ** 2;
          energy += (scale * expected[index]) ** 2;
        }
        maxError = Math.max(maxError, Math.sqrt(error / energy));
      }
    }
    console.log(`Harp free-response maximum relative energy-norm error: ${maxError}`);
    expect(maxError).toBeLessThan(1e-3);
  });

  it('reports bass-bridge admittance against the flat soundboard', () => {
    function computeMobility(model: ModalModel, frequency: number): number {
      const bodyCoupling = new ModalBodyCoupling({
        model,
        bridgePoint: BRIDGE_POINT,
        sampleRate: 48000
      });
      const rate = TWO_PI * frequency;
      let real = 0;
      let imaginary = 0;
      for (const [mode, resonance] of model.frequencies.entries()) {
        const resonanceRate = TWO_PI * resonance;
        const detuning = resonanceRate ** 2 - rate ** 2;
        const loss = 2 * model.dampingRatios[mode] * resonanceRate * rate;
        const shape = model.modeShapes[bodyCoupling.bridgeVertexIndex * model.modeCount + mode];
        const mobility =
          (rate * shape ** 2) / ((model.modalMasses?.[mode] ?? 1) * (detuning ** 2 + loss ** 2));
        real += mobility * loss;
        imaginary += mobility * detuning;
      }
      return Math.hypot(real, imaginary);
    }
    const flat = createHarpSoundboardModel();
    for (const frequency of [98, 196]) {
      const coupled = computeMobility(body.model, frequency);
      const equivalent = computeMobility(flat, frequency);
      console.log(
        `Harp bass bridge |Y| at ${frequency} Hz (m/(N·s)), coupled / flat: ${coupled.toExponential(5)} / ${equivalent.toExponential(5)}`
      );
      expect(coupled).toBeGreaterThan(0);
      expect(Number.isFinite(coupled)).toBe(true);
      if (frequency === 98) expect(coupled).toBeGreaterThan(equivalent);
    }
  });
});

it('the harp soundboard default is the flat plate, identical to the explicit option', async () => {
  const {createHarpSoundboardModel} = await import('../../src/physical-synthesis/modal-body');
  const implicit = createHarpSoundboardModel({lengthX: 1.4, lengthY: 0.3});
  const explicit = createHarpSoundboardModel({lengthX: 1.4, lengthY: 0.3, body: 'flat-plate'});
  expect(implicit).toStrictEqual(explicit);
});
