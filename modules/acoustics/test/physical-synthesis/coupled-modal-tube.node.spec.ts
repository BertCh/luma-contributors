// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  ModalResonatorBank,
  computeCoupledModalTube,
  type TubeResonatorProperties
} from '../../src/physical-synthesis/modal-resonator-bank';
import {MALLETS} from '../../src/physical-synthesis/hertzian-contact';
import {
  AIR_DENSITY,
  computeCentsDifference,
  computeMidiNoteFrequency,
  SPEED_OF_SOUND_IN_AIR
} from '../../src/physical-synthesis/tuning';
import {
  createBiquadState,
  designBiquadFilter,
  processBiquadBlock
} from '../../src/signal-processing/filters';
import {estimatePartialFrequency} from '../../src/signal-processing/peak-picking';
import {
  COUPLED_MARIMBA_PITCHES,
  createMarimbaElement,
  getMarimbaMalletName
} from '../gpu-synthesis/clip-parity-helpers';
import {measureDecayTime, sliceSeconds} from './signal-analysis-helpers';

const SAMPLE_RATE = 48000;
const STRIKE = {kind: 'strike', time: 0, position: 0.4, velocity: 0.9} as const;

test('omitting two-way coupling is byte-identical to explicitly disabling it', () => {
  const {model, tubeResonator} = createMarimbaElement(53);
  for (const contactModel of ['dynamic', 'half-sine'] as const) {
    for (const radiationLaw of ['velocity', 'acceleration'] as const) {
      const options = {sampleRate: SAMPLE_RATE, contactModel, radiationLaw};
      const implicit = new ModalResonatorBank(model, {...options, tubeResonator});
      const explicit = new ModalResonatorBank(model, {
        ...options,
        tubeResonator: {...tubeResonator, twoWayCoupling: false}
      });
      const output = [new Float32Array(4096), new Float32Array(4096)];
      for (const [index, bank] of [implicit, explicit].entries()) {
        bank.excite(STRIKE);
        bank.renderBlock(output[index], 0, 511);
        bank.excite(STRIKE);
        bank.renderBlock(output[index], 511, output[index].length - 511);
        expect(bank.getTubeEnergy()).toBeUndefined();
      }
      expect(new Uint8Array(output[0].buffer)).toEqual(new Uint8Array(output[1].buffer));
    }
  }
});

test('conserves combined free energy for one second with a lossless bar and tube', () => {
  const {model, tubeResonator} = createMarimbaElement(53);
  const lossless = {...model, dampingRatios: new Float64Array(model.modeCount)};
  for (const contactModel of ['dynamic', 'half-sine'] as const) {
    const bank = new ModalResonatorBank(lossless, {
      sampleRate: SAMPLE_RATE,
      contactModel,
      tubeResonator: {
        ...tubeResonator,
        qualityFactor: Infinity,
        twoWayCoupling: true,
        compensatePitch: false
      }
    });
    const scratch = new Float32Array(512);
    bank.excite(STRIKE);
    bank.renderBlock(scratch, 0, scratch.length);
    const initial = bank.getTubeEnergy()!;
    const initialEnergy = initial.kinetic + initial.potential;
    let maximumError = 0;
    for (let frame = 0; frame < SAMPLE_RATE; frame += scratch.length) {
      bank.renderBlock(scratch, 0, Math.min(scratch.length, SAMPLE_RATE - frame));
      const energy = bank.getTubeEnergy()!;
      maximumError = Math.max(
        maximumError,
        Math.abs((energy.kinetic + energy.potential) / initialEnergy - 1)
      );
    }
    console.log(`${contactModel} lossless maximum relative energy drift`, maximumError);
    expect(initialEnergy).toBeGreaterThan(0);
    expect(maximumError, contactModel).toBeLessThan(1e-6);
    expect(initial.radiatedPower + initial.wallLossPower + initial.barLossPower).toBe(0);
    bank.reset();
    expect(bank.getTubeEnergy()).toEqual({
      kinetic: 0,
      potential: 0,
      radiatedPower: 0,
      wallLossPower: 0,
      barLossPower: 0
    });
  }
});

test('normalizes mouth pressure by acoustic energy and honors an explicit tube Q', () => {
  const pitch = 63;
  const {model, tubeResonator} = createMarimbaElement(pitch);
  const qualityFactor = 40;
  const tube = computeCoupledModalTube(
    model,
    {...tubeResonator, twoWayCoupling: true, qualityFactor},
    SAMPLE_RATE,
    false
  )!;
  const frequency = computeMidiNoteFrequency(pitch);
  const speed = SPEED_OF_SOUND_IN_AIR;
  const effectiveLength = speed / (4 * frequency);
  const volume = (Math.PI * tubeResonator.radius ** 2 * effectiveLength) / 2;
  const mouthValue = Math.cos((2 * Math.PI * frequency * tubeResonator.length) / speed);
  expect(tube.pressureScale ** 2).toBeCloseTo(
    (AIR_DENSITY * speed ** 2 * mouthValue ** 2) / volume
  );
  expect(tube.radiationDecayRate + tube.wallDecayRate).toBeCloseTo(
    (Math.PI * frequency) / qualityFactor
  );
});

test('accounts for one second of free energy loss with separate tube radiation and wall sinks', () => {
  const {model, tubeResonator} = createMarimbaElement(53, 'constant-loss');
  const bank = new ModalResonatorBank(model, {
    sampleRate: SAMPLE_RATE,
    mallet: MALLETS.yarn,
    tubeResonator: {...tubeResonator, twoWayCoupling: true}
  });
  const scratch = new Float32Array(512);
  bank.excite(STRIKE);
  bank.renderBlock(scratch, 0, scratch.length);
  let previous = bank.getTubeEnergy()!;
  const initialEnergy = previous.kinetic + previous.potential;
  let radiation = 0;
  let wallLoss = 0;
  let barLoss = 0;
  let maximumIncrease = 0;
  for (let frame = 0; frame < SAMPLE_RATE; frame++) {
    scratch[0] = 0;
    bank.renderBlock(scratch, 0, 1);
    const next = bank.getTubeEnergy()!;
    maximumIncrease = Math.max(
      maximumIncrease,
      next.kinetic + next.potential - previous.kinetic - previous.potential
    );
    radiation += (next.radiatedPower + previous.radiatedPower) / (2 * SAMPLE_RATE);
    wallLoss += (next.wallLossPower + previous.wallLossPower) / (2 * SAMPLE_RATE);
    barLoss += (next.barLossPower + previous.barLossPower) / (2 * SAMPLE_RATE);
    previous = next;
  }
  const budgetRadiation =
    initialEnergy - previous.kinetic - previous.potential - wallLoss - barLoss;
  const relativeResidual = Math.abs(budgetRadiation / radiation - 1);
  console.log('Combined energy ledger', {
    initialEnergy,
    radiation,
    wallLoss,
    barLoss,
    relativeResidual,
    maximumIncrease
  });
  expect(maximumIncrease).toBeLessThan(1e-13 * initialEnergy);
  expect(radiation).toBeGreaterThan(0);
  expect(wallLoss).toBeGreaterThan(0);
  expect(relativeResidual).toBeLessThan(1e-3);
});

test('retunes the dominant structural pole and reports app-style marimba metrics without fitting losses', () => {
  const rows = [];
  for (const pitch of [52, ...COUPLED_MARIMBA_PITCHES, 88]) {
    const frequency = computeMidiNoteFrequency(pitch);
    const {model, tubeResonator} = createMarimbaElement(pitch, 'constant-loss');
    const twoWay = {...tubeResonator, twoWayCoupling: true};
    const tube = computeCoupledModalTube(model, twoWay, SAMPLE_RATE, false)!;
    const [bar, acoustic] = tube.poles;
    const split = Math.abs(bar.angularFrequency - acoustic.angularFrequency) / (2 * Math.PI);
    // Each half-power bandwidth is 2γ in rad/s for a lightly damped pole.
    const bandwidth = (bar.decayRate + acoustic.decayRate) / Math.PI;
    const poleError = computeCentsDifference(bar.angularFrequency / (2 * Math.PI), frequency);
    expect(Math.abs(poleError), `MIDI ${pitch} bar-like pole`).toBeLessThan(1);
    expect(bar.barEnergyShare).toBeGreaterThan(acoustic.barEnergyShare);
    expect(split, `MIDI ${pitch} split in Hz`).toBeLessThan(bandwidth);

    const uncompensated = computeCoupledModalTube(
      model,
      {...twoWay, compensatePitch: false},
      SAMPLE_RATE,
      false
    )!;
    expect(uncompensated.barAngularFrequency).toBe(2 * Math.PI * model.frequencies[0]);
    expect(tube.pitchPullCents).toBeCloseTo(
      computeCentsDifference(uncompensated.poles[0].angularFrequency, tube.targetAngularFrequency),
      9
    );

    function renderMetrics(tubeResonator?: TubeResonatorProperties) {
      const bank = new ModalResonatorBank(model, {
        sampleRate: SAMPLE_RATE,
        mallet: MALLETS[getMarimbaMalletName(pitch)],
        tubeResonator,
        radiationLaw: 'acceleration'
      });
      const output = new Float32Array(Math.round(2.5 * SAMPLE_RATE));
      bank.excite(STRIKE);
      bank.renderBlock(output, 0, output.length);
      const filtered = new Float32Array(output.length);
      // A constant-peak, one-octave band at f0 for the tone and onset energy comparison.
      const coefficients = designBiquadFilter({
        type: 'bandpass',
        frequency,
        sampleRate: SAMPLE_RATE,
        qualityFactor: Math.SQRT2
      });
      processBiquadBlock(coefficients, createBiquadState(), output, filtered);
      const spectralPeak = estimatePartialFrequency(
        sliceSeconds(output, SAMPLE_RATE, 0.24, 0.35),
        SAMPLE_RATE,
        frequency,
        {searchCents: 20}
      );
      return {
        decay: measureDecayTime(filtered, SAMPLE_RATE, 0.025, -12, -40),
        error: computeCentsDifference(spectralPeak.frequency, frequency),
        thump:
          10 *
          Math.log10(
            getEnergy(sliceSeconds(filtered, SAMPLE_RATE, 0, 0.01)) /
              getEnergy(sliceSeconds(filtered, SAMPLE_RATE, 0.03, 0.05))
          ),
        peak: output.reduce((peak, sample) => Math.max(peak, Math.abs(sample)), 0),
        early: getEnergy(sliceSeconds(output, SAMPLE_RATE, 0, 0.2))
      };
    }
    const barOnly = renderMetrics();
    const oneWay = renderMetrics(tubeResonator);
    const coupled = renderMetrics(twoWay);
    expect(Math.abs(coupled.error), `MIDI ${pitch} rendered f0`).toBeLessThan(1);
    const poleDecay = Math.log(1000) / bar.decayRate;
    expect(coupled.decay / poleDecay, `MIDI ${pitch} late decay versus pole`).toBeGreaterThan(0.9);
    expect(coupled.decay / poleDecay, `MIDI ${pitch} late decay versus pole`).toBeLessThan(1.1);

    rows.push({
      MIDI: pitch,
      g: Math.abs(tube.couplingRate),
      gammaTube: tube.radiationDecayRate + tube.wallDecayRate,
      deltaGamma: bar.decayRate - tube.barDecayRate,
      split,
      bandwidth,
      share: bar.barEnergyShare,
      pull: tube.pitchPullCents,
      poleError,
      cents: coupled.error,
      barT60: barOnly.decay,
      oneWayT60: oneWay.decay,
      twoWayT60: coupled.decay,
      barThump: barOnly.thump,
      oneWayThump: oneWay.thump,
      twoWayThump: coupled.thump,
      peakVsBar: 20 * Math.log10(coupled.peak / barOnly.peak),
      peakVsOneWay: 20 * Math.log10(coupled.peak / oneWay.peak),
      earlyVsBar: 10 * Math.log10(coupled.early / barOnly.early),
      earlyVsOneWay: 10 * Math.log10(coupled.early / oneWay.early)
    });
  }
  console.log('Two-way marimba at constant η = 0.004');
  console.table(
    rows.map(row =>
      Object.fromEntries(
        Object.entries(row).map(([key, value]) => [key, key === 'MIDI' ? value : value.toFixed(4)])
      )
    )
  );
  expect(rows[0].barT60).toBeGreaterThan(3);
  expect(rows[0].barT60).toBeLessThan(3.6);
  expect(rows.at(-1)!.barT60).toBeGreaterThan(0.35);
  expect(rows.at(-1)!.barT60).toBeLessThan(0.48);
});

function getEnergy(samples: Float32Array): number {
  return samples.reduce((energy, sample) => energy + sample ** 2, 0);
}
