// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {
  GPUSplatCollisionQuery,
  GPUSplatRelight,
  GPUSplatTrainingStep,
  GPUSplatWalkableSurface
} from '@luma-contributors/analysis/splat-analysis';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, it} from 'vitest';
import {
  destroyLensResources,
  submitLensGraph
} from '../../../src/computation-lenses/lens-view-snapshot';
import {
  fromRecordedLensFile,
  getLensScenario
} from '../../../src/computation-lenses/registry-implementation';
import {captureLensScenarioRecord} from '../../../src/computation-lenses/run-lens-scenario';
import {
  SPLAT_COLLISION_QUERY_SCENARIO_ID,
  SPLAT_RELIGHT_SCENARIO_ID,
  SPLAT_TRAINING_REFUSAL_SCENARIO_ID,
  SPLAT_TRAINING_STEP_SCENARIO_ID,
  SPLAT_WALKABLE_SURFACE_SCENARIO_ID
} from '../../../src/computation-lenses/scenarios/splat-analysis/index';
import {createSplatCollisionFixture} from '../../../src/computation-lenses/scenarios/splat-analysis/splat-collision-query.run';
import {SplatLensSession} from '../../../src/computation-lenses/scenarios/splat-analysis/splat-lens-session';
import {createSplatRelightFixture} from '../../../src/computation-lenses/scenarios/splat-analysis/splat-relight.run';
import {createSplatTrainingFixture} from '../../../src/computation-lenses/scenarios/splat-analysis/splat-training-step.run';
import {createSplatWalkableFixture} from '../../../src/computation-lenses/scenarios/splat-analysis/splat-walkable-surface.run';
import {buildFormulaCardModel} from '../../../src/computation-views/views/formula-card';
import {getObserverEffects} from '../../../src/computation-views/views/record-queries';
import {
  getCollisionOracle,
  getRelightOracle,
  getTrainingOracle,
  getTrainingStateBefore,
  getWalkableOracle
} from './splat-pack-oracle';

const CASES: readonly {
  id: string;
  operator: string;
  primaryCapture: string;
  build: (session: SplatLensSession) => GPUCommandNodeProducer;
  oracle: () => Record<string, number[]>;
}[] = [
  {
    id: SPLAT_RELIGHT_SCENARIO_ID,
    operator: 'GPUSplatRelight',
    primaryCapture: 'relitColors',
    build: session => new GPUSplatRelight(createSplatRelightFixture(session)),
    oracle: getRelightOracle
  },
  {
    id: SPLAT_WALKABLE_SURFACE_SCENARIO_ID,
    operator: 'GPUSplatWalkableSurface',
    primaryCapture: 'slowness',
    build: session => new GPUSplatWalkableSurface(createSplatWalkableFixture(session)),
    oracle: getWalkableOracle
  },
  {
    id: SPLAT_TRAINING_STEP_SCENARIO_ID,
    operator: 'GPUSplatTrainingStep',
    primaryCapture: 'loss',
    build: session => new GPUSplatTrainingStep(createSplatTrainingFixture(session, 2)),
    oracle: () => getTrainingOracle(false)
  },
  {
    id: SPLAT_TRAINING_REFUSAL_SCENARIO_ID,
    operator: 'GPUSplatTrainingStep',
    primaryCapture: 'candidateOverflow',
    build: session => new GPUSplatTrainingStep(createSplatTrainingFixture(session, 1)),
    oracle: () => getTrainingOracle(true)
  },
  {
    id: SPLAT_COLLISION_QUERY_SCENARIO_ID,
    operator: 'GPUSplatCollisionQuery',
    primaryCapture: 'nearestMargin',
    build: session => new GPUSplatCollisionQuery(createSplatCollisionFixture(session)),
    oracle: getCollisionOracle
  }
];

async function readDirect(
  device: Device,
  build: (session: SplatLensSession) => GPUCommandNodeProducer
) {
  const graph = new GPUCommandGraph<undefined>(device, {id: 'direct-splat-fixture'});
  const session = new SplatLensSession(graph);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(build(session));
    compiled = graph.compile();
    submitLensGraph(device, compiled, {parameters: undefined});
    const values = new Map<string, {role: string; values: number[]}>();
    // Read the caller buffers directly, with no observation copy node or record sidecar.
    for (const [name, column] of session.columns) {
      // Copy into an owned ArrayBuffer so either typed-array constructor accepts it.
      const bytes = (await column.buffer.readAsync()).slice();
      const TypedValues = column.view.format === 'uint32' ? Uint32Array : Float32Array;
      const data = new TypedValues(bytes.buffer, 0, bytes.byteLength / 4);
      values.set(name, {role: column.role, values: Array.from(data)});
    }
    return values;
  } finally {
    destroyLensResources(compiled ? [compiled, session] : [session]);
  }
}

it.each(CASES)('$id matches direct GPU reads and the independent fixture oracle', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenario = getLensScenario(fixture.id)!;
  const file = await captureLensScenarioRecord(scenario, device, {
    recordedAt: '2026-12-03T00:00:00.000Z'
  });
  const serialized = JSON.stringify(file);
  expect(new TextEncoder().encode(serialized).byteLength).toBeLessThanOrEqual(512 * 1024);
  const decoded = fromRecordedLensFile(JSON.parse(serialized));
  const result = decoded.record;
  expect(decoded.scenarioId).toBe(fixture.id);
  expect(result.id).toBe(fixture.id);
  expect(result.domains).toEqual(['splat-analysis']);
  expect(result.graphs).toHaveLength(1);
  const graph = result.graphs[0];
  expect(graph.nodes.some(node => (node.op ?? node.workload?.operation) === fixture.operator)).toBe(
    true
  );
  expect(result.captures!.runId).toBe(result.runId);
  expect(result.captures!.executionId).toBe(result.executionId);
  const snapshots = result.captures!.snapshots;
  const valuesOf = (name: string) => {
    const capture = snapshots.find(candidate => candidate.name === name);
    expect(capture, name).toBeDefined();
    return Array.from(capture!.values);
  };
  const primary = snapshots.find(
    capture => capture.id === decoded.presentation?.primaryOutputCaptureId
  );
  expect(primary).toMatchObject({name: fixture.primaryCapture, role: 'output'});
  const formulaPrefix = fixture.id.split('.').slice(0, 2).join('.') + '.';
  const formula = result.refs.formulas.find(reference => reference.id.startsWith(formulaPrefix));
  expect(formula?.derivation).toBe('curated');
  const [metrics] = result.metrics ?? [];
  expect(result.metrics).toHaveLength(1);
  expect(metrics).toMatchObject({
    graph: graph.id,
    runId: result.runId,
    executionId: result.executionId,
    encoding: {coalesced: false, taps: 1, lensTwin: true, timestamped: expect.any(Boolean)}
  });
  if (!metrics.encoding.timestamped) expect(metrics.nodes).toEqual({});
  expect(getObserverEffects(result)).toEqual(
    expect.arrayContaining(['1 observation tap inserted', 'lens twin: docs-sized data'])
  );

  const relight = fixture.id === SPLAT_RELIGHT_SCENARIO_ID;
  const training = fixture.operator === 'GPUSplatTrainingStep';
  const refusal = fixture.id === SPLAT_TRAINING_REFUSAL_SCENARIO_ID;
  if (relight || training) {
    const model = buildFormulaCardModel({
      record: result,
      bindings: {entity: relight ? 1 : 0},
      options: {formula: formula!.id},
      ground: 'light',
      idPrefix: fixture.id,
      reducedMotion: true
    });
    expect(model.formulaId).toBe(formula?.id);
    if (relight) {
      expect(model.symbols.find(symbol => symbol.id === 'base')).toMatchObject({
        value: Math.fround(0.77),
        provenance: 'readback',
        binding: {status: 'bound', kind: 'resource', target: 'albedo'}
      });
      expect(model.symbols.find(symbol => symbol.id === 'visibility')).toMatchObject({
        value: 0.5,
        provenance: 'readback',
        binding: {status: 'bound', kind: 'resource', target: 'solarExposure'}
      });
      expect(model.workedTex).toContain(String.raw`\term{visibility}{\left(0.5\right)}`);
      expect(valuesOf('positions')).toEqual([0, 0, 0, 0, 0, 0.5, 0, 0, 1, 0, 0, 1.5]);
    } else {
      expect(model.symbols.find(symbol => symbol.id === 'targetRed')).toMatchObject({
        value: 1,
        provenance: 'readback',
        binding: {status: 'bound', kind: 'resource', target: 'targetColors'}
      });
      expect(model.workedTex).toContain(String.raw`\sum_{p,k}\left|C_{pk}-Y_{pk}\right|`);
      expect(model.workedTex).toContain(String.raw`\term{renderedRed}{\left(0.5\right)}`);
      expect(model.workedTex).toContain(String.raw`\term{targetRed}{\left(1\right)}`);
      for (const [name, expected] of Object.entries(getTrainingStateBefore(refusal))) {
        const before = valuesOf(`${name}Before`);
        expect(before, `${name} before`).toEqual(expected);
        if (refusal && name !== 'optimizerInvalidCount') {
          expect(valuesOf(name), `${name} after refusal`).toEqual(before);
        }
      }
    }
  }
  if (fixture.id === SPLAT_COLLISION_QUERY_SCENARIO_ID) {
    const positions = valuesOf('queryPositions');
    expect(positions.filter((_, word) => word % 3 === 0)).toEqual([0, -2, -2 - 2 ** -15, 5, 0]);
    expect(valuesOf('nearestMargin')[2]).toBeGreaterThan(0);
    expect(valuesOf('nearestMargin')[2]).toBeLessThanOrEqual(1e-4);
  }

  const direct = await readDirect(device, fixture.build);
  expect(snapshots.map(capture => capture.name).sort()).toEqual([...direct.keys()].sort());
  const oracle = fixture.oracle();
  expect(
    snapshots
      .filter(capture => capture.role === 'output')
      .map(capture => capture.name)
      .sort()
  ).toEqual(Object.keys(oracle).sort());
  for (const capture of snapshots) {
    const live = direct.get(capture.name)!;
    expect(capture.graph, capture.name).toBe(graph.id);
    expect(capture.provenance, capture.name).toBe('gpu-readback');
    expect(capture.role, capture.name).toBe(live.role);
    const observed = Array.from(capture.values);
    expect(observed, capture.name).toEqual(live.values);
    if (capture.role !== 'output') continue;
    const expected = oracle[capture.name];
    if (capture.elementType === 'u32') {
      expect(observed, capture.name).toEqual(expected);
      continue;
    }
    expect(observed, capture.name).toHaveLength(expected.length);
    for (const [index, value] of expected.entries()) {
      const label = `${capture.name}[${index}]`;
      if (Number.isNaN(value)) {
        expect(observed[index], label).toBeNaN();
      } else {
        expect(Number.isFinite(observed[index]), label).toBe(true);
        expect(Math.abs(observed[index] - value), label).toBeLessThanOrEqual(2e-6);
      }
    }
  }
});
