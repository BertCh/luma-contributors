// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPUVectorFormat} from '@luma.gl/graph/gpu-data';
import {GPUTrajectoryClosestApproach} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  createInputBuffer,
  createOutputBuffer,
  importGraphBuffer,
  readFloat32,
  readUint32,
  requireTestDevice,
  submitGraph
} from '@luma-contributors/analysis/testing';
import {expect, test} from 'vitest';
import {fromRecordedLensFile} from '../../src/computation-lenses/registry-implementation';
import {captureLensScenarioRecord} from '../../src/computation-lenses/run-lens-scenario';
import type {LensScenarioDescriptor} from '../../src/computation-lenses/types';
import {buildFormulaCardModel} from '../../src/computation-views/views/formula-card';
import {getStructureSignature} from '../computation-lenses/scenario-declaration.test-utils';
import {
  ENCOUNTER_SETTINGS,
  POSITIONS,
  SPATIAL_CONTEXT,
  TEMPORAL_CONTEXT,
  TRACK_OFFSETS
} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/trajectory-intervals/crossing-fixture';
import {
  CROSSING_ENCOUNTER_SCENARIO,
  CROSSING_RECURSION_SCENARIO
} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/trajectory-intervals/trajectory-intervals-scenarios';
import {createCrossingScenario} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/trajectory-intervals/trajectory-intervals.run';
import {
  EXPECTED_TIMESTAMP_WORDS,
  referenceCrossing,
  referenceOffsetCrossing,
  referenceRecursions
} from './trajectory-intervals-reference';

const ENCOUNTER_ELEMENT_TYPES: Readonly<Record<string, 'f32' | 'u32'>> = {
  pairTracks: 'u32',
  pairPartners: 'u32',
  firstTimes: 'f32',
  closestTimes: 'f32',
  durations: 'f32',
  minimumDistances: 'f32',
  pairCount: 'u32',
  pairRequiredCount: 'u32',
  pairOverflow: 'u32',
  entryOverflow: 'u32',
  hitOverflow: 'u32',
  candidateOverflow: 'u32'
};

const RECURSION_ELEMENT_TYPES: Readonly<Record<string, 'f32' | 'u32'>> = {
  revisits: 'u32',
  residenceTimes: 'f32',
  firstPassageTimes: 'f32',
  firstPassageCensored: 'u32',
  candidateOverflow: 'u32'
};

const OFFSET_POSITIONS = [...POSITIONS.slice(0, 10), 0, 0.75, 0, 0.75];
const OFFSET_DISTANCE = 1.25;

async function directCrossing(device: Device, positions: readonly number[], distance: number) {
  const graph = new GPUCommandGraph(device, {id: 'direct-crossing'});
  const buffers: Buffer[] = [];
  const inputs = <Format extends GPUVectorFormat>(
    name: string,
    values: Uint32Array | Float32Array,
    format: Format
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, format);
  };
  const results = new Map<string, {buffer: Buffer; format: 'float32' | 'uint32'}>();
  const destination = <Format extends 'float32' | 'uint32'>(name: string, format: Format) => {
    const buffer = createOutputBuffer(device, 1);
    buffers.push(buffer);
    results.set(name, {buffer, format});
    return importGraphBuffer(graph, name, buffer, format, 1);
  };
  try {
    graph.add(
      new GPUTrajectoryClosestApproach({
        ...ENCOUNTER_SETTINGS,
        spatialContext: SPATIAL_CONTEXT,
        temporalContext: TEMPORAL_CONTEXT,
        positions: inputs('positions', Float32Array.from(positions), 'float32x2'),
        timestamps: inputs('timestamps', Uint32Array.from(EXPECTED_TIMESTAMP_WORDS), 'uint32x2'),
        trackOffsets: inputs('trackOffsets', Uint32Array.from(TRACK_OFFSETS), 'uint32'),
        distance: inputs('distance', Float32Array.of(distance), 'float32'),
        output: {
          pairs: {
            ids: destination('pairTracks', 'uint32'),
            partners: destination('pairPartners', 'uint32'),
            firstTimes: destination('firstTimes', 'float32'),
            closestTimes: destination('closestTimes', 'float32'),
            durations: destination('durations', 'float32'),
            minimumDistances: destination('minimumDistances', 'float32'),
            status: {
              count: destination('pairCount', 'uint32'),
              requiredCount: destination('pairRequiredCount', 'uint32'),
              overflow: destination('pairOverflow', 'uint32')
            }
          },
          status: {
            entryOverflow: destination('entryOverflow', 'uint32'),
            hitOverflow: destination('hitOverflow', 'uint32'),
            candidateOverflow: destination('candidateOverflow', 'uint32')
          }
        }
      })
    );
    const compiled = await graph.compileAsync();
    try {
      submitGraph(device, compiled);
      const entries: [string, {values: number[]; words: number[]}][] = [];
      for (const [name, {buffer, format}] of results) {
        const words = await readUint32(buffer);
        const values = format === 'float32' ? await readFloat32(buffer) : words;
        entries.push([name, {values, words}]);
      }
      return Object.fromEntries(entries);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

async function captureScenario(
  device: Device,
  scenario: LensScenarioDescriptor,
  headline: string,
  positions: readonly number[] = POSITIONS
) {
  const encoded = await captureLensScenarioRecord(scenario, device);
  const {record, presentation} = fromRecordedLensFile(JSON.parse(JSON.stringify(encoded)));
  expect(
    record.captures?.snapshots.find(
      snapshot => snapshot.id === presentation?.primaryOutputCaptureId
    )
  ).toMatchObject({name: headline, role: 'output'});
  const loaded = await scenario.load();
  const structure = await loaded.describeStructure!(device);
  expect(getStructureSignature(structure, []).graphs).toEqual(
    getStructureSignature(record, []).graphs
  );
  expect(structure.axes).toEqual(record.axes);
  expect(structure.refs.formulas).toEqual(record.refs.formulas);
  expect(record.captures?.runId).toBe(record.runId);
  const capture = (name: string) => {
    const snapshot = record.captures?.snapshots.find(candidate => candidate.name === name);
    expect(snapshot?.provenance, name).toBe('gpu-readback');
    return snapshot!;
  };
  expect(capture('timestamps')).toMatchObject({
    keySpace: 'fix',
    role: 'input',
    elementType: 'u32',
    components: 2
  });
  expect(Array.from(capture('positions').values)).toEqual([...positions]);
  expect(Array.from(capture('trackOffsets').values)).toEqual([...TRACK_OFFSETS]);
  expect(Array.from(capture('timestamps').values)).toEqual([...EXPECTED_TIMESTAMP_WORDS]);
  return {record, capture};
}

test.each([
  {
    name: 'original crossing with two disjoint intervals and tied minima',
    scenario: CROSSING_ENCOUNTER_SCENARIO,
    positions: POSITIONS,
    distance: ENCOUNTER_SETTINGS.distance,
    reference: referenceCrossing
  },
  {
    name: 'offset crossing with delayed entry and positive minimum separation',
    scenario: {
      ...CROSSING_ENCOUNTER_SCENARIO,
      load: async () =>
        createCrossingScenario('encounters', {
          positions: OFFSET_POSITIONS,
          distance: OFFSET_DISTANCE,
          datasetVersion: 'synthetic-trajectory-offset-crossing/1'
        })
    },
    positions: OFFSET_POSITIONS,
    distance: OFFSET_DISTANCE,
    reference: referenceOffsetCrossing
  }
])('$name matches the direct contributor and crossing oracle', async ({
  scenario,
  positions,
  distance,
  reference
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {capture} = await captureScenario(device, scenario, 'durations', positions);
  expect(Array.from(capture('distance').values)).toEqual([distance]);
  const direct = await directCrossing(device, positions, distance);
  const {intervals, ...expected} = reference();
  // Two disjoint intervals contribute to one packed pair row.
  expect(intervals).toHaveLength(2);
  for (const [name, values] of Object.entries(expected)) {
    const snapshot = capture(name);
    const expectedType = ENCOUNTER_ELEMENT_TYPES[name];
    expect(snapshot.elementType, name).toBe(expectedType);
    const recording = Array.from(snapshot.values);
    expect(recording, name).toEqual(direct[name].values);
    if (expectedType === 'f32') {
      const floats = snapshot.values;
      if (!(floats instanceof Float32Array)) throw new Error(`${name} must decode to Float32Array`);
      const words = new Uint32Array(floats.buffer, floats.byteOffset, floats.length);
      expect(Array.from(words), name).toEqual(direct[name].words);
      expect(recording, name).toHaveLength(values.length);
      // One-metre-per-second collinear legs have simple analytic roots.
      for (const [row, value] of recording.entries()) {
        expect(Number.isFinite(value), name).toBe(true);
        expect(value, name).toBeCloseTo(values[row], 5);
      }
    } else {
      expect(snapshot.values, name).toBeInstanceOf(Uint32Array);
      expect(recording, name).toEqual(values);
    }
  }
  for (const name of ['pairTracks', 'pairPartners', 'firstTimes', 'closestTimes', 'durations']) {
    expect(capture(name)).toMatchObject({role: 'output', keySpace: 'pair'});
  }
});

test('the recorded recursions separate revisits, residence and censored first passage by fix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {record, capture} = await captureScenario(
    device,
    CROSSING_RECURSION_SCENARIO,
    'residenceTimes'
  );
  const expected = referenceRecursions();
  for (const [name, values] of Object.entries(expected)) {
    const snapshot = capture(name);
    const expectedType = RECURSION_ELEMENT_TYPES[name];
    expect(snapshot.elementType, name).toBe(expectedType);
    expect(snapshot.values, name).toBeInstanceOf(
      expectedType === 'f32' ? Float32Array : Uint32Array
    );
    if (name !== 'candidateOverflow') {
      expect(snapshot).toMatchObject({role: 'output', keySpace: 'fix'});
    }
    // The intervals here have exactly representable endpoints and lengths.
    expect(Array.from(snapshot.values), name).toEqual(values);
  }
  const formula = buildFormulaCardModel({
    record,
    bindings: {entity: 2},
    ground: 'light',
    idPrefix: 'trajectory-recursion-formula',
    reducedMotion: true,
    options: {formula: 's3.trajectory-recursions'}
  });
  expect(formula.symbols).toEqual(
    expect.arrayContaining([
      expect.objectContaining({
        id: 'residence',
        value: 4,
        provenance: 'readback',
        binding: expect.objectContaining({status: 'bound', target: 'residenceTimes'})
      }),
      expect.objectContaining({
        id: 'passage',
        value: 2,
        provenance: 'readback',
        binding: expect.objectContaining({status: 'bound', target: 'firstPassageTimes'})
      })
    ])
  );
  expect(formula.workedTex).toContain(String.raw`\term{residence}{4}`);
  expect(formula.workedTex).toContain(String.raw`\term{passage}{2}`);
});

test('the recording boundary refuses hit loss and a truncated recursion window on the same tracks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await expect(
    captureLensScenarioRecord(
      {
        ...CROSSING_ENCOUNTER_SCENARIO,
        load: async () => createCrossingScenario('encounters', {hitCapacity: 1})
      },
      device
    )
  ).rejects.toThrow(
    'hitOverflow must be a zero uint32 word to publish a complete trajectory result'
  );
  await expect(
    captureLensScenarioRecord(
      {
        ...CROSSING_RECURSION_SCENARIO,
        load: async () => createCrossingScenario('recursions', {maximumTrackSegments: 1})
      },
      device
    )
  ).rejects.toThrow(
    'candidateOverflow must be a zero uint32 word to publish a complete trajectory result'
  );
});
