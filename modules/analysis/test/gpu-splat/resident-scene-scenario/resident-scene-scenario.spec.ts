// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSplatToDSM} from '@luma-contributors/analysis/splat-analysis';
import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {CompiledGPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {LabBuffers} from '../../../../../examples/splat/analysis-lab/src/lab-buffers';
import {
  createResidentSceneScenario,
  runResidentSceneScenario
} from '../../../../../examples/splat/analysis-lab/resident-scene-scenario/resident-scene-scenario';
import {addSceneComparison} from '../../../../../examples/splat/analysis-lab/resident-scene-scenario/scene-comparison';
import {
  addSceneFrame,
  addSceneRunoff,
  addSceneSensor,
  addSceneSurfaces
} from '../../../../../examples/splat/analysis-lab/resident-scene-scenario/scene-stages';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  computeDepthComparison,
  computeSceneScenarioReference,
  EXPOSED_ELEVATIONS,
  GROUND_ELEVATIONS
} from './scene-scenario-oracle';

type ScalarView = GraphDataView<'float32'> | GraphDataView<'uint32'>;
const ACTIVE_CELLS = [1, 1, 1, 1, 1, 1];

async function readWords(buffers: LabBuffers, view: GraphDataView): Promise<Uint32Array> {
  const data = await buffers.buffer(view).readAsync(view.byteOffset, view.length * 4);
  return new Uint32Array(data.buffer, data.byteOffset, view.length);
}

async function readFloats(buffers: LabBuffers, view: GraphDataView<'float32'>) {
  const words = await readWords(buffers, view);
  return Array.from(new Float32Array(words.buffer, words.byteOffset, words.length));
}

function submitGraph(device: Device, compiled: CompiledGPUCommandGraph): void {
  const encoder = device.createCommandEncoder();
  try {
    compiled.encode(encoder, {parameters: undefined});
    device.submit(encoder.finish());
  } finally {
    encoder.destroy();
  }
}

async function withGraph<Outputs>(
  device: Device,
  build: (buffers: LabBuffers) => Outputs | Promise<Outputs>,
  check: (buffers: LabBuffers, outputs: Outputs) => Promise<void>
) {
  const buffers = new LabBuffers(device);
  try {
    const outputs = await build(buffers);
    const compiled = buffers.graph.compile();
    try {
      submitGraph(device, compiled);
      await check(buffers, outputs);
    } finally {
      compiled.destroy();
    }
  } finally {
    buffers.destroy();
  }
}

function expectNear(actual: number, expected: number, tolerance: number, name: string) {
  expect(Number.isFinite(actual), name).toBe(true);
  expect(Math.abs(actual - expected), name).toBeLessThanOrEqual(tolerance);
}

function expectColumnNear(actual: number[], expected: number[], tolerance: number, name: string) {
  expect(actual, name).toHaveLength(expected.length);
  actual.forEach((value, index) =>
    expectNear(value, expected[index], tolerance, `${name}[${index}]`)
  );
}

it('submits once and maps only the terminal 248-byte report on the production path', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Native spies also see staging submitted by an accidental read of a storage buffer.
  // Scope them to the production call so parity instrumentation is outside the measurement.
  const submissions = vi.spyOn(device.handle.queue, 'submit');
  const mappings = vi.spyOn(GPUBuffer.prototype, 'mapAsync');
  try {
    const report = await runResidentSceneScenario(device);
    expect(report.complete).toBe(true);
    expect(submissions).toHaveBeenCalledTimes(1);
    expect([...submissions.mock.calls[0][0]]).toHaveLength(1);
    expect(mappings.mock.calls).toEqual([[GPUMapMode.READ, 0, 248]]);
    expect(mappings.mock.contexts[0]).toMatchObject({label: 'scene-final-report', size: 248});
    expect(submissions.mock.invocationCallOrder[0]).toBeLessThan(
      mappings.mock.invocationCallOrder[0]
    );
  } finally {
    mappings.mockRestore();
    submissions.mockRestore();
  }
}, 60_000);

it('destroys the production encoder when graph encoding throws', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const failure = new Error('injected scene encoding failure');
  const encode = vi
    .spyOn(CompiledGPUCommandGraph.prototype, 'encode')
    .mockImplementationOnce(() => {
      throw failure;
    });
  try {
    await expect(runResidentSceneScenario(device)).rejects.toBe(failure);
    expect(encode).toHaveBeenCalledTimes(1);
    expect(encode.mock.calls[0][0]).toMatchObject({destroyed: true});
  } finally {
    encode.mockRestore();
  }
});

it('matches an independent scene, flow and sensor oracle and preserves isolated stage words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenario = createResidentSceneScenario(device, {});
  const {buffers, frame, surfaces, scenarios, summary} = scenario;
  try {
    const compiled = buffers.graph.compile();
    try {
      submitGraph(device, compiled);
      const report = await scenario.readReport();
      const {values, transfer} = report;
      expect(report.complete).toBe(true);
      expect(transfer.phase).toBe('after-analysis');
      expect(transfer.byteLength).toBe(248);
      expect(transfer.words.map(word => word.byteOffset)).toEqual(
        Array.from({length: 62}, (_, index) => 4 * index)
      );
      expect(new Set(transfer.words.map(word => word.name)).size).toBe(62);
      expect(values).toMatchObject({
        'frame.count': 7,
        'frame.requiredCount': 7,
        'frame.overflow': 0,
        'frame.invalidCount': 0,
        'frame.precisionCullCount': 0,
        'ground.validCount': 6,
        'exposed.validCount': 6,
        'ground.candidateOverflow': 0,
        'exposed.candidateOverflow': 0,
        'comparison.complete': 1,
        'comparison.validCount': 2,
        'comparison.validity': 1,
        'comparison.iterationCount': 2,
        'comparison.iterationLimitReached': 0,
        'comparison.approximation': 1
      });
      expect(await readFloats(buffers, surfaces.ground.elevations)).toEqual(GROUND_ELEVATIONS);
      expect(await readFloats(buffers, surfaces.exposed.elevations)).toEqual(EXPOSED_ELEVATIONS);
      expect(Array.from(await readWords(buffers, surfaces.terrain.validity))).toEqual(ACTIVE_CELLS);

      const baseline = computeSceneScenarioReference(0);
      const rainfall = computeSceneScenarioReference(0.5);
      for (const [index, {name, runoff, sensor}] of scenarios.entries()) {
        const oracle = index === 0 ? baseline : rainfall;
        expectColumnNear(await readFloats(buffers, runoff.state.depth), oracle.depth, 2e-6, name);
        expectColumnNear(
          await readFloats(buffers, runoff.state.maximumDepth),
          oracle.maximumDepth,
          2e-6,
          `${name} history`
        );
        expectColumnNear(
          await readFloats(buffers, runoff.state.faceDischarge),
          oracle.faceDischarge,
          2e-6,
          `${name} discharge`
        );
        expectColumnNear(
          await readFloats(buffers, runoff.output.velocityMagnitude),
          oracle.speed,
          2e-6,
          `${name} speed`
        );
        expect(Array.from(await readWords(buffers, runoff.output.validity))).toEqual(ACTIVE_CELLS);
        expectColumnNear(
          await readFloats(buffers, sensor.surfaceHeightOffset),
          oracle.surfaceHeightOffset,
          2e-6,
          `${name} observation surface`
        );
        expect(values).toMatchObject({
          [`${name}.runoff.complete`]: 1,
          [`${name}.runoff.approximation`]: 1,
          [`${name}.runoff.validity`]: 1,
          [`${name}.runoff.iterationCount`]: 1,
          [`${name}.runoff.cflExceeded`]: 0,
          [`${name}.runoff.lastTimeStep`]: 0.125,
          [`${name}.runoff.simulatedTime`]: 0.125,
          [`${name}.runoff.massBalance.initialStorage`]: oracle.initialStorage,
          [`${name}.runoff.massBalance.rainIn`]: oracle.rainIn,
          [`${name}.runoff.massBalance.outflow`]: 0,
          [`${name}.runoff.massBalance.infiltrationLoss`]: 0,
          [`${name}.camera.complete`]: 1,
          [`${name}.camera.converged`]: 1,
          [`${name}.camera.iterationCount`]: 1,
          [`${name}.camera.iterationLimitReached`]: 0,
          [`${name}.camera.validity`]: 1,
          [`${name}.camera.acceptedValidity`]: 1
        });
        expectNear(
          values[`${name}.runoff.massBalance.stored`],
          oracle.stored,
          2e-6,
          `${name} storage`
        );
        expectNear(values[`${name}.runoff.massBalance.residual`], 0, 2e-6, `${name} residual`);
        expectNear(values[`${name}.camera.depth`], oracle.cameraDepth, 4e-6, `${name} depth`);
        expectNear(
          values[`${name}.camera.incidenceAngle`],
          oracle.incidenceAngle,
          2e-5,
          `${name} incidence`
        );
      }
      const comparisonOracle = computeDepthComparison(baseline.cameraDepth, rainfall.cameraDepth);
      for (const [name, value] of Object.entries(comparisonOracle)) {
        expectNear(values[`comparison.${name}`], value, 4e-6, name);
      }
    } finally {
      compiled.destroy();
    }

    // The transfers below are test instrumentation. Each isolated stage receives the exact
    // input words seen in the resident graph, including validity and scalar loss signals.
    async function upload<Format extends 'float32' | 'uint32'>(
      isolated: LabBuffers,
      source: GraphDataView<Format>
    ) {
      return isolated.view(source.format, source.length, await readWords(buffers, source));
    }

    async function expectWords<Field extends string>(
      isolated: LabBuffers,
      actual: Record<Field, ScalarView>,
      expected: Record<NoInfer<Field>, ScalarView>
    ) {
      for (const name of Object.keys(actual) as Field[]) {
        expect(await readWords(isolated, actual[name]), name).toEqual(
          await readWords(buffers, expected[name])
        );
      }
    }

    const terrainFor = async (isolated: LabBuffers) => ({
      elevations: await upload(isolated, surfaces.terrain.elevations),
      validity: await upload(isolated, surfaces.terrain.validity)
    });

    await withGraph(
      device,
      isolated => addSceneFrame(isolated, 7),
      async (isolated, result) => {
        const {records, tileOffsets, sceneRows} = result;
        await expectWords(isolated, {records, tileOffsets, sceneRows}, frame);
        await expectWords(isolated, result.status, frame.status);
      }
    );

    await withGraph(
      device,
      async isolated =>
        addSceneSurfaces(isolated, {
          ...frame,
          records: await upload(isolated, frame.records),
          tileOffsets: await upload(isolated, frame.tileOffsets),
          sceneRows: await upload(isolated, frame.sceneRows),
          cameraParameters: await upload(isolated, frame.cameraParameters),
          status: {
            count: await upload(isolated, frame.status.count),
            requiredCount: await upload(isolated, frame.status.requiredCount),
            overflow: await upload(isolated, frame.status.overflow),
            invalidCount: await upload(isolated, frame.status.invalidCount),
            precisionCullCount: await upload(isolated, frame.status.precisionCullCount)
          }
        }),
      async (isolated, result) => {
        for (const surface of ['ground', 'exposed'] as const) {
          const {status, ...rasters} = result[surface];
          await expectWords(isolated, rasters, surfaces[surface]);
          await expectWords(isolated, status, surfaces[surface].status);
        }
        await expectWords(isolated, result.terrain, surfaces.terrain);
      }
    );

    for (const {name, runoff, sensor} of scenarios) {
      await withGraph(
        device,
        async isolated =>
          addSceneRunoff(isolated, name, await terrainFor(isolated), name === 'baseline' ? 0 : 0.5),
        async (isolated, result) => {
          const {status, ...products} = result.output;
          const {massBalance, ...scalars} = status;
          await expectWords(isolated, result.state, runoff.state);
          await expectWords(isolated, products, runoff.output);
          await expectWords(isolated, scalars, runoff.output.status);
          await expectWords(isolated, massBalance, runoff.output.status.massBalance);
        }
      );

      await withGraph(
        device,
        async isolated =>
          addSceneSensor(
            isolated,
            name,
            await terrainFor(isolated),
            await upload(isolated, surfaces.exposed.elevations),
            {
              depth: await upload(isolated, runoff.state.depth),
              validity: await upload(isolated, runoff.output.validity),
              complete: await upload(isolated, runoff.output.status.complete)
            },
            4
          ),
        async (isolated, result) => {
          const {status, ...products} = result.output;
          await expectWords(isolated, products, sensor.output);
          await expectWords(isolated, status, sensor.output.status);
          await expectWords(isolated, result.comparison, sensor.comparison);
          await expectWords(isolated, {surfaceHeightOffset: result.surfaceHeightOffset}, sensor);
        }
      );
    }

    await withGraph(
      device,
      async isolated => {
        const uploadObservation = async ({
          depth,
          validity
        }: (typeof scenarios)[number]['sensor']['comparison']) => ({
          depth: await upload(isolated, depth),
          validity: await upload(isolated, validity)
        });
        const baseline = await uploadObservation(scenarios[0].sensor.comparison);
        const rainfall = await uploadObservation(scenarios[1].sensor.comparison);
        const comparison = addSceneComparison(isolated, [baseline, rainfall]);
        comparison.destroy(); // Summary-only declaration has no owned executable or model state.
        return comparison.summary;
      },
      async (isolated, result) => {
        const {status, ...products} = result;
        await expectWords(isolated, products, summary);
        await expectWords(isolated, status, summary.status);
      }
    );
  } finally {
    scenario.destroy();
  }
}, 60_000);

it('suppresses a complete ground raster when the seventh pair, the roof, is dropped', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenario = createResidentSceneScenario(device, {pairCapacity: 6});
  const {buffers, surfaces} = scenario;
  try {
    const compiled = buffers.graph.compile();
    try {
      submitGraph(device, compiled);
      const report = await scenario.readReport();
      expect(report.complete).toBe(false);
      expect(report.values).toMatchObject({
        'frame.count': 6,
        'frame.requiredCount': 7,
        'frame.overflow': 1,
        'ground.validCount': 6,
        'ground.candidateOverflow': 1,
        'exposed.validCount': 6,
        'exposed.candidateOverflow': 1,
        'baseline.camera.complete': 1,
        'baseline.camera.validity': 0,
        'rainfall.camera.complete': 1,
        'rainfall.camera.validity': 0,
        'baseline.camera.acceptedValidity': 0,
        'rainfall.camera.acceptedValidity': 0,
        'comparison.validCount': 0,
        'comparison.validity': 0
      });
      for (const surface of [surfaces.ground, surfaces.exposed]) {
        expect(await readFloats(buffers, surface.elevations)).toEqual(GROUND_ELEVATIONS);
        expect(Array.from(await readWords(buffers, surface.validity))).toEqual(ACTIVE_CELLS);
      }
      expect(Array.from(await readWords(buffers, surfaces.terrain.validity))).toEqual([
        0, 0, 0, 0, 0, 0
      ]);
    } finally {
      compiled.destroy();
    }
  } finally {
    scenario.destroy();
  }
});

it.each([
  {
    reason: 'excludes a finite but masked depth',
    depths: [2, 6],
    validity: [1, 0],
    expected: {validCount: 1, minimum: 2, maximum: 2, mean: 2, variance: 0}
  },
  {
    reason: 'rounds an exact half unit to an even moment index',
    depths: [4 + 2 ** -13, 4],
    validity: [1, 1],
    expected: {validCount: 2, minimum: 4, maximum: 4 + 2 ** -13, mean: 4, variance: 0}
  }
])('$reason in the scenario fold', async ({depths, validity, expected}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(
    device,
    buffers => {
      const makeObservation = (index: number) => ({
        depth: buffers.view('float32', 1, Float32Array.of(depths[index])),
        validity: buffers.view('uint32', 1, Uint32Array.of(validity[index]))
      });
      const comparison = addSceneComparison(buffers, [makeObservation(0), makeObservation(1)]);
      comparison.destroy(); // Summary-only declaration owns no executable or model state.
      return comparison.summary;
    },
    async (buffers, summary) => {
      expect(await readWords(buffers, summary.validCount)).toEqual(
        Uint32Array.of(expected.validCount)
      );
      for (const field of ['minimum', 'maximum', 'mean', 'variance'] as const) {
        expect(await readFloats(buffers, summary[field]), field).toEqual([expected[field]]);
      }
    }
  );
});

it('uses the capped 0.2475 ground contribution beneath the roof', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(
    device,
    buffers => {
      const frame = addSceneFrame(buffers, 7);
      return [0.247, 0.249].map((lastSurfaceMinimumWeight, index) => {
        const elevations = buffers.view('float32', 6);
        buffers.graph.add(
          new GPUSplatToDSM({
            id: `scene-ground-weight-${index}`,
            frame,
            surface: 'last-surface',
            splatDepth: 'center',
            maximumTileSplats: 7,
            lastSurfaceMinimumWeight,
            output: {
              elevations,
              validity: buffers.view('uint32', 6),
              status: buffers.status('validCount', 'candidateOverflow')
            }
          })
        );
        return elevations;
      });
    },
    async (buffers, [lowerThreshold, upperThreshold]) => {
      // 0.247 < (1 - 0.75) × 0.99 < 0.249. The upper threshold still accepts the roof.
      expect(await readFloats(buffers, lowerThreshold)).toEqual(GROUND_ELEVATIONS);
      expect(await readFloats(buffers, upperThreshold)).toEqual(EXPOSED_ELEVATIONS);
    }
  );
});

it.each([
  {options: {pairCapacity: 1}, frameOverflow: 1, sensorLimit: 0},
  {options: {maximumIterations: 0}, frameOverflow: 0, sensorLimit: 1}
])('suppresses dependent observations with $options', async ({
  options,
  frameOverflow,
  sensorLimit
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const report = await runResidentSceneScenario(device, options);
  expect(report.complete).toBe(false);
  expect(report.values).toMatchObject({
    'frame.count': frameOverflow ? 1 : 7,
    'frame.requiredCount': 7,
    'frame.overflow': frameOverflow,
    'ground.candidateOverflow': frameOverflow,
    'exposed.candidateOverflow': frameOverflow,
    'baseline.camera.iterationLimitReached': sensorLimit,
    'rainfall.camera.iterationLimitReached': sensorLimit,
    'baseline.camera.acceptedValidity': 0,
    'rainfall.camera.acceptedValidity': 0,
    'comparison.validCount': 0,
    'comparison.validity': 0
  });
  expect(report.values['comparison.mean']).toBeNaN();
});
