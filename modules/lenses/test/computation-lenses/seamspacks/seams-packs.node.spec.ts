// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUDatumGridTransform} from '@luma-contributors/analysis/geospatial-analysis';
import {createNullWebGPUDevice} from '@luma-contributors/analysis/testing';
import {expect, it} from 'vitest';
import {createDatumGridFixture} from '../../../src/computation-lenses/scenarios/geospatial-analysis/datum-grid-transform.run';
import {getGeospatialViewPack} from '../../../src/computation-lenses/scenarios/geospatial-analysis/pack';
import {DATUM_GRID_TRANSFORM_SCENARIO} from '../../../src/computation-lenses/scenarios/geospatial-analysis/scenario';
import {getPointCloudViewPack} from '../../../src/computation-lenses/scenarios/pointcloud-analysis/pack';
import {POINT_CLOUD_SURFACES_SCENARIO} from '../../../src/computation-lenses/scenarios/pointcloud-analysis/scenario';
import {SeamLensSession} from '../../../src/computation-lenses/scenarios/seam-lens-session';
import {createViewContext} from '../../../src/computation-views/registry/view-registry';
import {buildFormulaCardModel} from '../../../src/computation-views/views/formula-card';
import {buildScopeDiagramModel} from '../../../src/computation-views/views/scope-diagram';
import {declareLensScenario} from '../scenario-declaration.test-utils';
import {getDatumGridTransformOracle, getPointCloudSurfaceOracle} from './seams-pack-oracle';

it('declares the named classified-surface inputs, validity outputs and reduction kernel', async () => {
  const {record, captureNames} = await declareLensScenario(POINT_CLOUD_SURFACES_SCENARIO);
  expect(captureNames).toEqual([
    'canopy',
    'canopyValidity',
    'cloudClassifications',
    'cloudPositions',
    'coverage',
    'surface',
    'surfaceValidity',
    'terrain',
    'terrainValidity'
  ]);
  expect(Object.fromEntries(record.choices.map(({name, value}) => [name, value]))).toEqual({
    cellSize: 2,
    rowDirection: 'south',
    groundClass: 2
  });
  const [graph] = record.graphs;
  const reduction = graph.nodes.find(node => node.id === 'gpu-pointcloud-surfaces-reduce-extrema');
  expect(reduction?.source).toBeDefined();
  expect(reduction?.bindings).toEqual(
    expect.arrayContaining([
      expect.objectContaining({name: 'positions', resource: 'cloudPositions'}),
      expect.objectContaining({name: 'classifications', resource: 'cloudClassifications'})
    ])
  );
  expect(graph.nodes.flatMap(node => node.writes)).toEqual(
    expect.arrayContaining(Object.keys(getPointCloudSurfaceOracle()))
  );
  const validity = graph.nodes.find(
    node => node.id === 'gpu-pointcloud-surfaces-coverage-validity'
  );
  expect(
    Object.fromEntries(validity?.bindings?.map(({name, resource}) => [name, resource]) ?? [])
  ).toEqual({
    coverage: 'coverage',
    terrainValidity: 'terrainValidity',
    surfaceValidity: 'surfaceValidity',
    canopyValidity: 'canopyValidity'
  });
  expect(
    buildScopeDiagramModel(
      createViewContext(record, {
        bindings: {node: `${graph.id}:${reduction!.id}`},
        packs: [getPointCloudViewPack()]
      })
    )
  ).toMatchObject({
    op: 'GPUPointCloudSurfacesOperation',
    scope: 'zonal',
    reduction: 'select'
  });
  const packs = [getPointCloudViewPack()];
  const publisher = graph.nodes.find(node => node.writes.includes('canopy'))!;
  const scenarioFormula = buildFormulaCardModel(
    createViewContext(record, {bindings: {node: `${graph.id}:${publisher.id}`}, packs})
  );
  expect(scenarioFormula.formulaId).toBe(
    'pointcloud-analysis.point-cloud-surfaces-operation.canopy'
  );
  expect(scenarioFormula.tex).toContain('k_i=2');
  const genericFormula = buildFormulaCardModel(
    createViewContext(record, {bindings: {node: `${graph.id}:${reduction!.id}`}, packs})
  );
  expect(genericFormula.formulaId).toBe('pointcloud-analysis.classified-surfaces.canopy');
  expect(genericFormula.tex).toContain('k_i=g');
});

it('declares aligned datum position and status destinations', async () => {
  const {record, captureNames} = await declareLensScenario(DATUM_GRID_TRANSFORM_SCENARIO);
  expect(captureNames).toEqual(['mask', 'positions', 'samples', 'status', 'transformedPositions']);
  expect(Object.fromEntries(record.choices.map(({name, value}) => [name, value]))).toEqual({
    heightUnitMeters: 1,
    operation: 'combined',
    direction: 'forward'
  });
  const [graph] = record.graphs;
  const transform = graph.nodes.find(node => node.id === 'datum-grid-transform');
  expect(transform?.op ?? transform?.workload?.operation).toBe('GPUDatumGridTransform');
  expect(transform?.source).toBeDefined();
  expect(transform?.bindings).toEqual(
    expect.arrayContaining([
      expect.objectContaining({name: 'samples', resource: 'samples'}),
      expect.objectContaining({name: 'validity', resource: 'mask'}),
      expect.objectContaining({name: 'output', resource: 'transformedPositions'}),
      expect.objectContaining({name: 'status', resource: 'status'})
    ])
  );
  expect(
    buildScopeDiagramModel(
      createViewContext(record, {
        bindings: {node: `${graph.id}:${transform!.id}`},
        packs: [getGeospatialViewPack()]
      })
    )
  ).toMatchObject({
    op: 'GPUDatumGridTransform',
    scope: 'focal',
    reduction: 'weighted-mean'
  });
  const packs = [getGeospatialViewPack()];
  const scenarioFormula = buildFormulaCardModel(
    createViewContext(record, {bindings: {node: `${graph.id}:${transform!.id}`}, packs})
  );
  expect(scenarioFormula.formulaId).toBe('geospatial-analysis.datum-grid-transform.constant-shift');
  expect(scenarioFormula.tex).toContain(String.raw`\frac18`);
  const genericFormula = buildFormulaCardModel(
    createViewContext(record, {options: {op: 'GPUDatumGridTransform'}, packs})
  );
  expect(genericFormula.formulaId).toBe('geospatial-analysis.sampled-datum-transform');
  expect(genericFormula.tex).toContain('F^{-1}');
  expect(genericFormula.tex).not.toContain(String.raw`\frac18`);
});

it('distinguishes row order, negative heights, missing ground and valid zero', () => {
  expect(getPointCloudSurfaceOracle()).toEqual({
    terrain: [-2, 0, 0, 5, 0, 0],
    surface: [8, -3, 0, 5, 7, 0],
    canopy: [10, 0, 0, 0, 7, 0],
    coverage: [3, 1, 0, 3, 3, 0],
    terrainValidity: [1, 0, 0, 1, 1, 0],
    surfaceValidity: [1, 1, 0, 1, 1, 0],
    canopyValidity: [1, 0, 0, 1, 1, 0]
  });
});

it('distinguishes longitude, latitude and height shifts from a failed row', () => {
  expect(getDatumGridTransformOracle()).toEqual({
    transformedPositions: [10.125, 19.75, 13, 11.125, 20.75, 19, 12.125, 23.75, 4, NaN, NaN, NaN],
    status: [0, 0, 0, 2]
  });
});

it('preserves the surface operation refusals for invalid grid and named ports', async () => {
  const {GPUPointCloudSurfacesOperation} = await import(
    '@luma-contributors/analysis/pointcloud-analysis'
  );
  const {SURFACE_OPERATION_PROPS} = await import(
    '../../../src/computation-lenses/scenarios/pointcloud-analysis/point-cloud-surfaces-operation.run'
  );
  const props = SURFACE_OPERATION_PROPS;
  const operation = new GPUPointCloudSurfacesOperation(props);
  try {
    expect(operation.outputs['canopy']).toEqual({value: 'canopy', format: 'float32', length: 6});
    expect(
      () => new GPUPointCloudSurfacesOperation({...props, grid: {...props.grid, width: 0}})
    ).toThrow('gpu-pointcloud-surfaces grid.width must be an integer in [1, 16777216]');
    expect(() => new GPUPointCloudSurfacesOperation({...props, positions: ''})).toThrow(
      'gpu-pointcloud-surfaces inputs.positions must be a non-empty graph value name'
    );
    expect(
      () =>
        new GPUPointCloudSurfacesOperation({
          ...props,
          output: {...props.output, canopy: props.output.terrain}
        })
    ).toThrow(
      'gpu-pointcloud-surfaces outputs.canopy must name a graph value ("terrain") that no other port uses'
    );
    expect(
      () => new GPUPointCloudSurfacesOperation({...props, gridParameters: 'runtimeGrid'})
    ).toThrow(
      'gpu-pointcloud-surfaces output.validity requires a fixed grid without gridParameters'
    );
  } finally {
    operation.destroy();
  }
});

it('preserves datum construction refusals for mask, grid, status and vertical reference', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph<undefined>(device);
  const session = new SeamLensSession(device);
  try {
    const props = createDatumGridFixture(session, graph);
    expect(new GPUDatumGridTransform(props).id).toBe('datum-grid-transform');
    const short = createTransientView(graph, 'short', 'uint32', 3);
    expect(() => new GPUDatumGridTransform({...props, mask: short})).toThrow(
      'datum-grid-transform mask must have 4 rows'
    );
    expect(
      () => new GPUDatumGridTransform({...props, output: {...props.output, status: short}})
    ).toThrow('datum-grid-transform output.status must have 4 rows');
    expect(
      () => new GPUDatumGridTransform({...props, grids: [{...props.grids[0], width: 1}]})
    ).toThrow('datum-grid-transform grids[0].width must be an integer in [2, 4294967295]');
    expect(() => new GPUDatumGridTransform({...props, targetVerticalReference: undefined})).toThrow(
      'datum-grid-transform combined operation requires sourceVerticalReference and targetVerticalReference'
    );
  } finally {
    session.destroy();
    device.destroy();
  }
});
