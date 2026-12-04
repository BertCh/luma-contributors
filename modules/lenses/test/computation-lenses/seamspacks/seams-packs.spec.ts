// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, it} from 'vitest';
import {
  destroyLensResources,
  submitLensGraph
} from '../../../src/computation-lenses/lens-view-snapshot';
import {fromRecordedLensFile} from '../../../src/computation-lenses/registry-implementation';
import {captureLensScenarioRecord} from '../../../src/computation-lenses/run-lens-scenario';
import {addDatumGridFixture} from '../../../src/computation-lenses/scenarios/geospatial-analysis/datum-grid-transform.run';
import {DATUM_GRID_TRANSFORM_SCENARIO} from '../../../src/computation-lenses/scenarios/geospatial-analysis/scenario';
import {buildPointCloudSurfaceGraph} from '../../../src/computation-lenses/scenarios/pointcloud-analysis/point-cloud-surfaces-operation.run';
import {POINT_CLOUD_SURFACES_SCENARIO} from '../../../src/computation-lenses/scenarios/pointcloud-analysis/scenario';
import {
  SEAM_LENS_FLOAT_SENTINEL,
  SEAM_LENS_UINT_SENTINEL,
  SeamLensSession,
  type SeamLensGraph
} from '../../../src/computation-lenses/scenarios/seam-lens-session';
import {createViewContext} from '../../../src/computation-views/registry/view-registry';
import {findViewNodes, getViewNodeText} from '../../../src/computation-views/view-node';
import {buildFormulaCardModel} from '../../../src/computation-views/views/formula-card';
import {
  buildResultViewModel,
  renderResultView
} from '../../../src/computation-views/views/result-view';
import {getDatumGridTransformOracle, getPointCloudSurfaceOracle} from './seams-pack-oracle';

const CASES = [
  {
    id: POINT_CLOUD_SURFACES_SCENARIO.id,
    scenario: POINT_CLOUD_SURFACES_SCENARIO,
    domain: 'pointcloud-analysis',
    primary: 'canopy',
    components: 1,
    datum: 'cells',
    build: (session: SeamLensSession) => buildPointCloudSurfaceGraph(session, {observe: false}),
    oracle: getPointCloudSurfaceOracle
  },
  {
    id: DATUM_GRID_TRANSFORM_SCENARIO.id,
    scenario: DATUM_GRID_TRANSFORM_SCENARIO,
    domain: 'geospatial-analysis',
    primary: 'transformedPositions',
    components: 3,
    datum: 'points',
    build: (session: SeamLensSession) =>
      addDatumGridFixture(session, new GPUCommandGraph<undefined>(session.device)),
    oracle: getDatumGridTransformOracle
  }
];

async function readDirect(
  device: Device,
  build: (session: SeamLensSession) => Promise<SeamLensGraph>
) {
  const session = new SeamLensSession(device);
  let compiled: ReturnType<SeamLensGraph['graph']['compile']> | undefined;
  try {
    const {graph, views} = await build(session);
    const readColumn = async (name: string) => {
      const {buffer} = session.columns.get(name)!;
      const bytes = await buffer.readAsync();
      const {buffer: storage, byteOffset, byteLength} = bytes;
      const values =
        views[name].format === 'uint32'
          ? new Uint32Array(storage, byteOffset, byteLength / 4)
          : new Float32Array(storage, byteOffset, byteLength / 4);
      return Array.from(values);
    };
    for (const [name, {role}] of session.columns) {
      if (role !== 'output') continue;
      const view = views[name];
      const sentinel =
        view.format === 'uint32' ? SEAM_LENS_UINT_SENTINEL : SEAM_LENS_FLOAT_SENTINEL;
      expect(await readColumn(name), `prefill ${name}`).toEqual(
        new Array<number>((view.length * view.rowByteLength) / 4).fill(sentinel)
      );
    }
    compiled = graph.compile();
    submitLensGraph(device, compiled, {parameters: undefined});
    const readback = new Map<string, {values: number[]; role: string}>();
    for (const [name, {role}] of session.columns)
      readback.set(name, {values: await readColumn(name), role});
    return readback;
  } finally {
    destroyLensResources(compiled ? [compiled, session] : [session]);
  }
}

it.each(
  CASES
)('$id snapshots match direct GPU reads and the hand-derived result', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const file = await captureLensScenarioRecord(fixture.scenario, device, {
    recordedAt: '2026-12-03T00:00:00.000Z'
  });
  const serialised = JSON.stringify(file);
  expect(new TextEncoder().encode(serialised).byteLength).toBeLessThanOrEqual(512 * 1024);
  const decoded = fromRecordedLensFile(JSON.parse(serialised));
  const result = decoded.record;
  expect(decoded.scenarioId).toBe(fixture.id);
  expect(result.id).toBe(fixture.id);
  expect(result.domains).toEqual([fixture.domain]);
  expect(result.graphs).toHaveLength(1);
  const [graph] = result.graphs;
  expect(result.axes.axes.find(axis => axis.id === 'entity')?.keySpace).toBe(fixture.datum);
  expect(
    result.refs.formulas.find(formula => formula.id.startsWith(`${fixture.id}.`))
  ).toMatchObject({derivation: 'curated'});
  expect(result.metrics).toHaveLength(1);
  expect(result.metrics?.[0]).toMatchObject({
    graph: graph.id,
    runId: result.runId,
    executionId: result.executionId,
    encoding: {coalesced: false, lensTwin: true, taps: 1}
  });
  expect(result.captures).toMatchObject({runId: result.runId, executionId: result.executionId});
  const snapshots = result.captures!.snapshots;
  const primary = snapshots.find(
    capture => capture.id === decoded.presentation?.primaryOutputCaptureId
  );
  expect(primary).toMatchObject({name: fixture.primary, role: 'output', keySpace: fixture.datum});
  expect(primary?.components ?? 1).toBe(fixture.components);
  expect(primary?.geometry?.kind).toBe(fixture.datum === 'cells' ? 'raster' : 'points');
  if (fixture.datum === 'cells') {
    expect(primary?.geometry).toMatchObject({
      shape: [3, 2],
      affine: [2, 0, 10, 0, -2, 24],
      validityCapture: 'canopyValidity',
      valueUnit: 'm'
    });
    const readCell = (entity: number) => {
      const context = createViewContext(result, {
        bindings: {entity},
        options: {primaryOutputCaptureId: primary!.id}
      });
      const tree = renderResultView(buildResultViewModel(context), context);
      const labels = findViewNodes(tree, node => node.attributes['class'] === 'cv-selected-value');
      const formula = buildFormulaCardModel(context);
      const symbols = Object.fromEntries(formula.symbols.map(symbol => [symbol.id, symbol.value]));
      return {labels: labels.map(getViewNodeText), symbols};
    };
    expect(readCell(1)).toEqual({
      labels: ['canopy, cell 1: No data'],
      symbols: {canopy: undefined, surface: -3, terrain: undefined}
    });
    expect(readCell(3)).toEqual({
      labels: ['canopy, cell 3: 0 m'],
      symbols: {canopy: 0, surface: 5, terrain: 5}
    });

    const context = createViewContext(result, {options: {primaryOutputCaptureId: primary!.id}});
    const model = buildResultViewModel(context);
    // Keep the scale and stored canopy values fixed so only the validity bit can change a pixel.
    const canopyModel = {...model, panels: [model.output], frames: []};
    const canopyImage = (viewContext: typeof context) => {
      const tree = renderResultView(canopyModel, viewContext);
      const images = findViewNodes(tree, node => node.tag === 'image');
      expect(images).toHaveLength(1);
      return images[0].attributes['href'];
    };
    const unmaskedRecord = {
      ...result,
      captures: {
        ...result.captures!,
        snapshots: snapshots.map(capture =>
          capture.name === 'canopyValidity'
            ? {
                ...capture,
                values: Uint32Array.from(capture.values, (value, key) => (key === 1 ? 1 : value))
              }
            : capture
        )
      }
    };
    expect(canopyImage(context)).not.toBe(canopyImage({...context, record: unmaskedRecord}));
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
    const values = Array.from(capture.values);
    expect(capture).toMatchObject({graph: graph.id, provenance: 'gpu-readback', role: live.role});
    expect(values, capture.name).toEqual(live.values);
    // All fixture coordinates, shifts and elevations are exact binary fractions of modest size.
    if (capture.role === 'output') expect(values, capture.name).toEqual(oracle[capture.name]);
  }
});

it('weights all four datum-grid corners in the interior', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const readback = await readDirect(device, async session => {
    const fixture = await addDatumGridFixture(session, new GPUCommandGraph<undefined>(device));
    session.columns
      .get('samples')!
      .buffer.write(Float32Array.of(0, 0, 0, 0.25, -0.5, 4, 0.5, 0.25, 8, 1, -1, 16));
    return fixture;
  });
  // Interior fractions are (1/2, 1/4), giving weights (3/8, 3/8, 1/8, 1/8).
  expect(readback.get('transformedPositions')?.values).toEqual([
    10,
    20,
    7,
    11.28125,
    20.71875,
    17.5,
    13,
    23,
    14,
    NaN,
    NaN,
    NaN
  ]);
  expect(readback.get('status')?.values).toEqual([0, 0, 0, 2]);
});
