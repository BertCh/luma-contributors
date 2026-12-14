// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type ImpulseResponseOptions,
  ROOM_SURFACE_MATERIALS,
  type ShoeboxSurfaces,
  type SurfaceMaterial,
  computeImageSources,
  computeImpulseResponse,
  computeRoomAcousticMetrics,
  estimateReverberationTime,
  filterOctaveBand,
  measureReverberationTime,
  renderSharedLateTail
} from '@luma-contributors/acoustics/room-acoustics';
import {expect, test} from 'vitest';

function createRoomOptions(absorption: number): ImpulseResponseOptions {
  const material: SurfaceMaterial = {
    name: 'Diffuse room test material',
    absorption: [absorption, absorption, absorption, absorption, absorption, absorption]
  };
  return {
    room: {
      kind: 'shoebox',
      width: 12,
      depth: 9,
      height: 5,
      surfaces: {
        left: material,
        right: material,
        front: material,
        back: material,
        floor: material,
        ceiling: material
      }
    },
    sourcePosition: [2.1, 2.7, 1.9],
    listenerPosition: [8.3, 5.6, 2.2],
    sampleRate: 16000,
    airAbsorption: false
  };
}

function getExpectedDecay(absorption: number): number {
  // 540 cubic metres of volume and 426 square metres of surface area.
  return (24 * Math.LN10 * 540) / (343 * -426 * Math.log(1 - absorption));
}

function setScattering(
  options: ImpulseResponseOptions,
  scattering: number,
  faces: (keyof ShoeboxSurfaces)[] = ['left', 'right', 'front', 'back', 'floor', 'ceiling']
): ImpulseResponseOptions {
  const surfaces = {...options.room.surfaces};
  for (const face of faces) {
    surfaces[face] = {...surfaces[face], scattering};
  }
  return {...options, room: {...options.room, surfaces}};
}

test.each([
  0.15, 0.3
])('generator regression reproduces its prescribed Eyring envelope at uniform absorption %f', absorption => {
  const options = createRoomOptions(absorption);
  const [response] = computeImpulseResponse(options).channels;
  const {reverberationTime} = measureReverberationTime(response, options.sampleRate);
  // Generator regression: the renderer uses Eyring to prescribe the envelope.
  expect(Math.abs(reverberationTime / getExpectedDecay(absorption) - 1)).toBeLessThan(0.15);
});

test('generator regression applies different 500 Hz and 2 kHz decay envelopes', () => {
  const options = createRoomOptions(0.2);
  const absorption = [0.15, 0.15, 0.15, 0.35, 0.35, 0.35] as const;
  for (const face of Object.keys(options.room.surfaces) as (keyof ShoeboxSurfaces)[]) {
    options.room.surfaces[face] = {name: 'Band-dependent absorber', absorption};
  }
  const errors = [2, 4].map(band => {
    let sum = 0;
    for (let seed = 1; seed <= 4; seed++) {
      const [response] = renderSharedLateTail({...options, seed});
      const filtered = filterOctaveBand(response, options.sampleRate, band, {mode: 'analysis'});
      sum += measureReverberationTime(
        filtered.subarray(Math.ceil(0.08 * options.sampleRate)),
        options.sampleRate,
        {startDecibels: -5, endDecibels: -25}
      ).reverberationTime;
    }
    const measured = sum / 4;
    const target = getExpectedDecay(absorption[band]);
    console.info('Prescribed decay check (s)', {band, measured, target});
    return Math.abs(measured / target - 1);
  });
  // This exercises the Eyring envelope generator and the synthesis band routing.
  // Finite noise and the overlap of the pressure bands limit fit accuracy.
  for (const error of errors) expect(error).toBeLessThan(0.1);
});

test('specular image-source decay follows the directional wall-hit distribution', () => {
  const absorption = 0.3;
  const options = createRoomOptions(absorption);
  const images = computeImageSources({...options, maximumReflectionOrder: 75, duration: 0.8});
  // For uniform launch position, a ray that moves k + f room lengths has k wall hits
  // with probability 1-f and k+1 hits with probability f. Integrate the three independent
  // axes over an octant of the sphere (uniform in cosine of polar angle and in azimuth).
  const dimensions = [12, 9, 5];
  const getDirectionalEnergy = (time: number) => {
    let sum = 0;
    const quadratureSize = 200;
    for (let polar = 0; polar < quadratureSize; polar++) {
      const vertical = (polar + 0.5) / quadratureSize;
      const horizontal = Math.sqrt(1 - vertical ** 2);
      for (let azimuth = 0; azimuth < quadratureSize; azimuth++) {
        const angle = ((Math.PI / 2) * (azimuth + 0.5)) / quadratureSize;
        const direction = [horizontal * Math.cos(angle), horizontal * Math.sin(angle), vertical];
        let energy = 1;
        for (const [axis, extent] of dimensions.entries()) {
          const crossings = (343 * time * direction[axis]) / extent;
          const whole = Math.floor(crossings);
          energy *= (1 - absorption) ** whole * (1 - absorption * (crossings - whole));
        }
        sum += energy;
      }
    }
    return sum / quadratureSize ** 2;
  };
  const windows = [
    [0.15, 0.25],
    [0.45, 0.55]
  ];
  const reference = windows.map(([start, end]) => {
    let sum = 0;
    for (let index = 0; index < 20; index++) {
      sum += getDirectionalEnergy(start + ((end - start) * (index + 0.5)) / 20);
    }
    return sum;
  });
  const measured = windows.map(([start, end]) =>
    images.reduce(
      (sum, image) =>
        image.delay >= start && image.delay < end
          ? sum + (image.bandGains[0] / image.distance) ** 2
          : sum,
      0
    )
  );
  const expectedDecay = 10 * Math.log10(reference[1] / reference[0]);
  const measuredDecay = 10 * Math.log10(measured[1] / measured[0]);
  const eyring = (-60 * 0.3) / getExpectedDecay(absorption);
  const sabine = (eyring * absorption) / -Math.log1p(-absorption);
  console.info('Specular energy loss (dB)', {measuredDecay, expectedDecay, eyring, sabine});
  // Compare changes in incoherent path power, integrating wide arrival windows to average
  // lattice fluctuations. A 5% loss tolerance rejects the diffuse-field decay rates.
  expect(Math.abs(measuredDecay / expectedDecay - 1)).toBeLessThan(0.05);
});

test('fixed-flight diffuse energy transport discriminates Eyring from Sabine', () => {
  const absorption = 0.5;
  const flightTime = (4 * 540) / (343 * 426);
  let energy = 1;
  const levels = [0];
  // Each traversal ends at a fully mixing surface, so energy packets retain half their
  // energy per collision. Advance the energy by discrete collisions, then interpolate
  // the -60 dB crossing; no decay exponent or room-estimate routine prescribes the slope.
  while (levels.at(-1)! > -60) {
    energy *= 1 - absorption;
    levels.push(10 * Math.log10(energy));
  }
  const previous = levels[levels.length - 2];
  const crossing =
    (levels.length - 2 + (-60 - previous) / (levels.at(-1)! - previous)) * flightTime;
  const room = createRoomOptions(absorption).room;
  const eyring = estimateReverberationTime(room, {formula: 'eyring'})[0];
  const sabine = estimateReverberationTime(room, {formula: 'sabine'})[0];
  console.info('Fixed-flight T60 (s)', {crossing, eyring, sabine});
  // This idealized fixed-flight transport excludes the small-loss approximation, which
  // overestimates T60 by 39% at half energy loss per collision.
  expect(Math.abs(eyring / crossing - 1)).toBeLessThan(1e-12);
  expect(sabine / crossing - 1).toBeGreaterThan(0.35);
});

test('a carpet floor shortens measured high-band T60 and attenuates the first floor reflection', () => {
  const options: ImpulseResponseOptions = {
    ...createRoomOptions(0.2),
    sourcePosition: [1.13, 7.94, 1.27],
    listenerPosition: [11.09, 1.15, 1.37],
    sampleRate: 48000
  };
  const {woodPanel, marble, carpet} = ROOM_SURFACE_MATERIALS;
  const floors = [marble, carpet].map(floor => ({
    ...options,
    room: {
      ...options.room,
      surfaces: {
        left: woodPanel,
        right: woodPanel,
        front: woodPanel,
        back: woodPanel,
        floor: {...floor, scattering: 0},
        ceiling: woodPanel
      }
    }
  }));
  const responses = floors.map(roomOptions => {
    const [channel] = computeImpulseResponse(roomOptions).channels;
    return computeRoomAcousticMetrics(channel, options.sampleRate);
  });
  const reflections = floors.map(roomOptions =>
    computeImageSources({...roomOptions, maximumReflectionOrder: 1}).find(
      image => image.reflectionCounts.floor === 1
    )
  );
  for (const [band, carpetAbsorption] of [
    [4, 0.6],
    [5, 0.65]
  ]) {
    const marbleTime = responses[0].bands[band].reverberationTime;
    const carpetTime = responses[1].bands[band].reverberationTime;
    expect(Number.isFinite(marbleTime)).toBe(true);
    expect(carpetTime).toBeGreaterThan(0);
    expect(carpetTime / marbleTime).toBeLessThan(0.8);
    const [marbleGain, carpetGain] = reflections.map(
      reflection => reflection?.bandGains[band] ?? NaN
    );
    // The first floor hit retains 98% of its energy on marble. Relative tolerance 1e-12.
    expect(
      Math.abs((carpetGain / marbleGain) ** 2 / ((1 - carpetAbsorption) / 0.98) - 1)
    ).toBeLessThan(1e-12);
  }
});

test('generator regression treats omitted scattering as zero', () => {
  const options = createRoomOptions(0.15);
  const [response] = computeImpulseResponse(options).channels;
  const [explicitZero] = computeImpulseResponse(setScattering(options, 0)).channels;
  expect(explicitZero).toEqual(response);
  expect(response).toHaveLength(24128);
  const specular = computeImpulseResponse({...options, lateReverberation: false}).channels[0];
  const mixSample = Math.ceil(computeImpulseResponse(options).mixingTime * options.sampleRate);
  expect(response.subarray(0, mixSample)).toEqual(specular.subarray(0, mixSample));
});

test('scattering redistributes early specular energy while preserving the calibrated late tail', () => {
  const options: ImpulseResponseOptions = {
    ...createRoomOptions(0.15),
    sourcePosition: [3.1, 3.7, 1.4],
    listenerPosition: [4.3, 5.6, 1.5],
    maximumReflectionOrder: 10,
    sampleRate: 48000
  };
  const {sampleRate} = options;
  const scatteredOptions = setScattering(options, 0.5);
  const unscattered = computeImpulseResponse(options);
  const scattered = computeImpulseResponse(scatteredOptions);
  const [specular] = computeImpulseResponse({...options, lateReverberation: false}).channels;
  const [scatteredSpecular] = computeImpulseResponse({
    ...scatteredOptions,
    lateReverberation: false
  }).channels;

  const directSample = unscattered.directDelay * sampleRate;
  const reflectionSample = Math.round((Math.hypot(1.2, 1.9, 2.9) / 343) * sampleRate);
  const [before, after] = [specular, scatteredSpecular].map(channel =>
    channel
      .subarray(reflectionSample - 1, reflectionSample + 2)
      .reduce((energy, pressure) => energy + pressure ** 2, 0)
  );
  // The floor reflection is isolated and arrives inside the first 50 ms. Its energy halves.
  expect((reflectionSample - directSample) / sampleRate).toBeLessThan(0.05);
  expect(Math.abs(after / before - 0.5)).toBeLessThan(1e-6);

  const [response] = scattered.channels;
  const [zeroScattering] = unscattered.channels;
  const firstTailSample = Math.ceil((scattered.mixingTime + 0.06) * sampleRate) + 1;
  expect(response.subarray(firstTailSample)).toEqual(zeroScattering.subarray(firstTailSample));
  const firstDiffuseSample = Math.ceil(directSample);
  const mixingSample = Math.ceil(scattered.mixingTime * sampleRate);
  expect(response.subarray(0, firstDiffuseSample)).toEqual(
    scatteredSpecular.subarray(0, firstDiffuseSample)
  );
  let diffuseEnergy = 0;
  for (let sample = firstDiffuseSample; sample < mixingSample; sample++) {
    diffuseEnergy += (response[sample] - scatteredSpecular[sample]) ** 2;
  }
  expect(Number.isFinite(diffuseEnergy)).toBe(true);
  expect(diffuseEnergy).toBeGreaterThan(0);
  const {reverberationTime} = computeRoomAcousticMetrics(response, sampleRate).bands[4];
  // A 15% tolerance allows for the finite, stochastic, band-filtered response.
  expect(Math.abs(reverberationTime / getExpectedDecay(0.15) - 1)).toBeLessThan(0.15);
});

test('the early diffuse pressure follows the area-weighted mean-free-path energy law', () => {
  const options = {
    ...createRoomOptions(0.15),
    sourcePosition: [3.1, 3.7, 1.4] as const,
    listenerPosition: [4.3, 5.6, 1.5] as const,
    maximumReflectionOrder: 10,
    sampleRate: 48000
  };
  const allWalls = setScattering(options, 0.5);
  const floorOnly = setScattering(options, 0.5, ['floor']);
  const {
    channels: [reference],
    directDelay
  } = computeImpulseResponse(allWalls);
  const [floor] = computeImpulseResponse(floorOnly).channels;
  const [referenceSpecular] = computeImpulseResponse({
    ...allWalls,
    lateReverberation: false
  }).channels;
  const [floorSpecular] = computeImpulseResponse({...floorOnly, lateReverberation: false}).channels;
  const sample = Math.ceil((directDelay + 0.012345) * options.sampleRate);
  const elapsed = sample / options.sampleRate - directDelay;
  // A 108 m² floor out of 426 m², and a mean free path of 4 × 540 / 426 metres.
  const reflectionCount = (343 * elapsed * 426) / (4 * 540);
  const expectedRatio =
    (1 - (1 - (0.5 * 108) / 426) ** reflectionCount) / (1 - 0.5 ** reflectionCount);
  const actualRatio =
    ((floor[sample] - floorSpecular[sample]) / (reference[sample] - referenceSpecular[sample])) **
    2;
  // Relative tolerance 1e-4 for the Float32 subtraction. Both runs use the same noise.
  expect(Math.abs(actualRatio / expectedRatio - 1)).toBeLessThan(1e-4);
});

test('seeded late stereo tails are reproducible and decorrelated', () => {
  const options = {...createRoomOptions(0.3), channelCount: 2 as const, earSpacing: 0};
  const response = computeImpulseResponse(options);
  const repeated = computeImpulseResponse(options);
  const [left, right] = response.channels;
  const lateStart = Math.ceil((response.mixingTime + 0.02) * response.sampleRate);
  expect(left.subarray(lateStart)).toEqual(repeated.channels[0].subarray(lateStart));
  expect(right.subarray(lateStart)).toEqual(repeated.channels[1].subarray(lateStart));
  let leftEnergy = 0;
  let rightEnergy = 0;
  let product = 0;
  for (let sample = lateStart; sample < left.length; sample++) {
    leftEnergy += left[sample] ** 2;
    rightEnergy += right[sample] ** 2;
    product += left[sample] * right[sample];
  }
  // Independent sequences should have absolute normalized covariance below 0.1.
  expect(Math.abs(product / Math.sqrt(leftEnergy * rightEnergy))).toBeLessThan(0.1);
});
