// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  getGPUSolarDirectNormalIrradiance,
  getGPUSolarIrradianceParameterValues,
  getGPUSolarIrradianceSunTable,
  GPUSolarIrradiance,
  type GPUSolarIrradianceProps
} from '../../../src/gpu-terrain/terrain-illumination/gpu-solar-irradiance';
import {getSolarPosition} from '../../../src/gpu-terrain/terrain-illumination/solar-position';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

function createInputs(graph: GPUCommandGraph, sampleCapacity: number) {
  return {
    grid: makeGPURasterMetadata({width: 1, height: 1}),
    directionCount: 4,
    horizon: createTransientView(graph, 'horizon', 'float32', 4),
    sunTable: createTransientView(graph, 'sun-table', 'float32', sampleCapacity * 4),
    sampleCapacity,
    parameters: createTransientView(graph, 'parameters', 'float32', 8)
  };
}

it('F5 rejects separate views and imports of the same solar output subresource', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const descriptor = {
    id: 'solar-texture',
    width: 2,
    height: 2,
    depth: 2,
    dimension: '2d-array',
    mipLevels: 2,
    format: 'r32float',
    usage: Texture.STORAGE
  } as const;
  const texture = device.createTexture(descriptor);
  const wrappedTexture = device.createTexture(descriptor);
  try {
    const physicalHandle = {};
    Object.defineProperty(texture, 'handle', {value: physicalHandle});
    Object.defineProperty(wrappedTexture, 'handle', {value: physicalHandle});
    const firstImport = graph.importTexture(descriptor, texture);
    const secondImport = graph.importTexture({...descriptor, id: 'second-import'}, texture);
    const wrappedImport = graph.importTexture(
      {...descriptor, id: 'wrapped-import'},
      wrappedTexture
    );
    const selection = {
      dimension: '2d',
      baseMipLevel: 1,
      mipLevelCount: 1,
      arrayLayerCount: 1
    } as const;
    const sunHoursTexture = graph.createTextureView(firstImport, selection);
    const inputs = createInputs(graph, 1);
    for (const resource of [firstImport, secondImport, wrappedImport]) {
      const insolationTexture = graph.createTextureView(resource, selection);
      expect(insolationTexture).not.toBe(sunHoursTexture);
      expect(
        () => new GPUSolarIrradiance({...inputs, output: {sunHoursTexture, insolationTexture}})
      ).toThrow(
        /^solar-irradiance output\.sunHoursTexture and output\.insolationTexture must select distinct texture subresources$/
      );
    }
    const insolationTexture = graph.createTextureView(firstImport, {
      ...selection,
      baseArrayLayer: 1
    });
    const contributor = new GPUSolarIrradiance({
      ...inputs,
      output: {sunHoursTexture, insolationTexture}
    });
    expect(contributor.estimatedCommandNodeCount).toBe(3);
    expect(contributor.getCommandNodes(graph)).toHaveLength(3);
  } finally {
    wrappedTexture.destroy();
    texture.destroy();
    device.destroy();
  }
});

it('F10 budgets the shared accumulation nodes and selected writers from captured fields', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const inputs = createInputs(graph, 105120);
    const sunHours = createTransientView(graph, 'sun-hours', 'float32', 1);
    const insolation = createTransientView(graph, 'insolation', 'float32', 1);
    const outputValidity = createTransientView(graph, 'validity', 'uint32', 1);
    expect(
      () => new GPUSolarIrradiance({...inputs, samplesPerNode: 1, output: {sunHours}})
    ).toThrow(/^solar-irradiance estimated command node count must be at most 32768/);
    const validityOnly = new GPUSolarIrradiance({
      ...inputs,
      samplesPerNode: 1,
      output: {validity: outputValidity}
    });
    expect(validityOnly.estimatedCommandNodeCount).toBe(1);
    expect(validityOnly.getCommandNodes(graph)).toHaveLength(1);

    const boundary = {
      ...inputs,
      samplesPerNode: 1,
      sampleCapacity: 32768,
      sunTable: graph.createDataView(inputs.sunTable.buffer, {format: 'float32', length: 32768 * 4})
    };
    expect(
      new GPUSolarIrradiance({...boundary, output: {sunHours, insolation}})
        .estimatedCommandNodeCount
    ).toBe(32768);
    expect(
      () =>
        new GPUSolarIrradiance({
          ...boundary,
          output: {sunHours, insolation, validity: outputValidity}
        })
    ).toThrow(/estimated command node count must be at most 32768/);

    const affine: [number, number, number, number, number, number] = [1, 0, 0, 0, -1, 0];
    const grid = {...inputs.grid, affine};
    const sunHoursTexture = graph.createTextureView(
      graph.createTransientTexture({
        id: 'hours-texture',
        width: 1,
        height: 1,
        format: 'r32float',
        usage: Texture.STORAGE
      })
    );
    const output = Object.assign(Object.create({sunHours}), {
      insolation,
      validity: outputValidity,
      sunHoursTexture
    });
    const props: GPUSolarIrradianceProps = Object.assign(Object.create({...inputs, grid, output}), {
      sunTable: graph.createDataView(inputs.sunTable.buffer, {format: 'float32', length: 12 * 4}),
      sampleCapacity: 12,
      samplesPerNode: 5
    });
    const contributor = new GPUSolarIrradiance(props);
    props.sampleCapacity = 105120;
    props.samplesPerNode = 1;
    output.sunHours = undefined;
    output.insolation = undefined;
    output.validity = undefined;
    output.sunHoursTexture = undefined;
    grid.width = 80;
    affine[0] = 100;
    expect(contributor.props.grid.width).toBe(1);
    expect(contributor.props.grid.affine[0]).toBe(1);
    expect(contributor.props.horizon).toBe(inputs.horizon);
    expect(contributor.props.output.sunHours).toBe(sunHours);
    expect(contributor.props.output.sunHoursTexture).toBe(sunHoursTexture);
    expect(contributor.estimatedCommandNodeCount).toBe(5);
    expect(contributor.getCommandNodes(graph)).toHaveLength(5);
  } finally {
    device.destroy();
  }
});

it('F9 accumulates both solar outputs in table order on the original run and replay', () => {
  const device = createNullWebGPUDevice();
  try {
    const duration = Math.fround(1 / 12);
    const horizon = new Float32Array(4);
    const sunTable = new Float32Array(12 * 4);
    for (let sample = 0; sample < 12; sample++) {
      sunTable.set([0, 90, duration, 1], sample * 4);
    }
    for (const samplesPerNode of [12, 6, 1]) {
      const graph = new GPUCommandGraph(device);
      const contributor = new GPUSolarIrradiance({
        ...createInputs(graph, 12),
        samplesPerNode,
        output: {
          sunHours: createTransientView(graph, 'sun-hours', 'float32', 1),
          insolation: createTransientView(graph, 'insolation', 'float32', 1)
        }
      });
      const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
      const hours = new Float32Array([12345]);
      const energy = new Float32Array([12345]);
      for (const sampleCount of [12, 5, 0]) {
        const settings = getGPUSolarIrradianceParameterValues({
          sampleCount,
          angularRadiusDegrees: 0,
          diffuseIrradiance: 1
        });
        for (const {source, constants} of kernels) {
          new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
            'main',
            1,
            {0: {0: horizon, 1: sunTable, 2: settings, 3: hours, 4: energy}},
            {constants}
          );
        }
        // At zenith with unit direct and diffuse irradiance, the legacy unchunked hours sum adds
        // one duration per row and the energy sum adds it twice, with a rounding after each add.
        let expectedHours = 0;
        let expectedEnergy = 0;
        for (let sample = 0; sample < sampleCount; sample++) {
          expectedHours = Math.fround(expectedHours + duration);
          expectedEnergy = Math.fround(Math.fround(expectedEnergy + duration) + duration);
        }
        const [expectedHoursWord, expectedEnergyWord] = new Uint32Array(
          new Float32Array([expectedHours, expectedEnergy]).buffer
        );
        expect(new Uint32Array(hours.buffer)[0]).toBe(expectedHoursWord);
        expect(new Uint32Array(energy.buffer)[0]).toBe(expectedEnergyWord);
      }
    }
  } finally {
    device.destroy();
  }
});

it('M5 includes the millisecond that remains after a full sun-table step', () => {
  const start = Date.UTC(2024, 5, 20);
  const stepMinutes = 14 * 24 * 60;
  const stepMilliseconds = stepMinutes * 60000;
  for (const [period, expectedDurations] of [
    [1, [1]],
    [stepMilliseconds, [stepMilliseconds]],
    [stepMilliseconds + 1, [stepMilliseconds, 1]]
  ] as const) {
    const table = getGPUSolarIrradianceSunTable({
      longitude: 0,
      latitude: 0,
      start,
      end: start + period,
      stepMinutes
    });
    expect(table.counts.sampleCount).toBe(expectedDurations.length);
    expect(table.counts.sampleCapacity).toBe(expectedDurations.length);
    for (const [sample, milliseconds] of expectedDurations.entries()) {
      expect(table.values[sample * 4 + 2]).toBe(Math.fround(milliseconds / 3600000));
    }
  }
});

it.each([
  {stepMilliseconds: 0.0001, sampleCount: 10000},
  {stepMilliseconds: 0.06, sampleCount: 17}
])('packs positive rows covering a one-millisecond interval with step $stepMilliseconds', ({
  stepMilliseconds,
  sampleCount
}) => {
  const start = Date.UTC(2026, 11, 1);
  const table = getGPUSolarIrradianceSunTable({
    latitude: 0,
    longitude: 0,
    start,
    end: start + 1,
    stepMinutes: stepMilliseconds / 60000
  });
  expect(table.sampleCount).toBe(sampleCount);
  let coveredMilliseconds = 0;
  for (let sample = 0; sample < sampleCount; sample++) {
    const durationHours = table.values[sample * 4 + 2];
    expect(durationHours).toBeGreaterThan(0);
    coveredMilliseconds += durationHours * 3600000;
  }
  expect(Math.abs(coveredMilliseconds - 1)).toBeLessThan(1e-7);
});

it.each([
  {stepMilliseconds: 1e-50, end: 1e-49},
  {stepMilliseconds: 2 ** -124, end: 2 ** -124 + 2 ** -150},
  {stepMilliseconds: 1e50, end: 1e50}
])('rejects an unrepresentable float32 row duration in hours: %o', ({stepMilliseconds, end}) => {
  expect(() =>
    getGPUSolarIrradianceSunTable({
      latitude: 0,
      longitude: 0,
      start: 0,
      end,
      stepMinutes: stepMilliseconds / 60000
    })
  ).toThrow(/^getGPUSolarIrradianceSunTable stepMinutes.*positive float32 durationHours/);
});

it.each([5, 60])('preserves every packed word for an ordinary %i-minute step', stepMinutes => {
  const longitude = -74;
  const latitude = 40;
  const start = Date.UTC(2026, 11, 1, 8, 15);
  const end = start + 25 * 3600000 + 12345;
  const stepMilliseconds = stepMinutes * 60000;
  const legacyValues: number[] = [];
  for (let intervalStart = start; intervalStart < end; intervalStart += stepMilliseconds) {
    const intervalEnd = Math.min(intervalStart + stepMilliseconds, end);
    const position = getSolarPosition((intervalStart + intervalEnd) / 2, longitude, latitude);
    legacyValues.push(
      position.azimuthDegrees,
      position.altitudeDegrees,
      (intervalEnd - intervalStart) / 3600000,
      getGPUSolarDirectNormalIrradiance(position.altitudeDegrees)
    );
  }
  const table = getGPUSolarIrradianceSunTable({longitude, latitude, start, end, stepMinutes});
  expect(new Uint32Array(table.values.buffer)).toEqual(
    new Uint32Array(Float32Array.from(legacyValues).buffer)
  );
});
