// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';

it('keeps pending scenarios out of the archive-backed registry and discovers them individually', async () => {
  vi.resetModules();
  try {
    const {getLensScenario, listLensScenarios} = await import(
      '@luma-contributors/lenses/computation-lenses'
    );
    const cases = [
      {
        id: 'pointcloud-analysis.point-cloud-surfaces-operation',
        entry: 'pointcloud-analysis',
        element: 'GPUPointCloudSurfacesOperation',
        primary: 'canopy'
      },
      {
        id: 'geospatial-analysis.datum-grid-transform',
        entry: 'geospatial-analysis',
        element: 'GPUDatumGridTransform',
        primary: 'transformedPositions'
      }
    ];
    await import('@luma-contributors/lenses/computation-lenses/scenarios/index');
    for (const {id} of cases) expect(getLensScenario(id)).toBeUndefined();

    const {getPointCloudViewPack} = await import(
      '../../../src/computation-lenses/scenarios/pointcloud-analysis/index'
    );
    const {getGeospatialViewPack} = await import(
      '../../../src/computation-lenses/scenarios/geospatial-analysis/index'
    );
    const {createDefaultViewRegistry} = await import('@luma-contributors/lenses/computation-views');
    const registry = createDefaultViewRegistry();
    const packs = [getPointCloudViewPack(), getGeospatialViewPack()];
    for (const {id, entry, element, primary} of cases) {
      const scenario = getLensScenario(id);
      expect(listLensScenarios().filter(candidate => candidate.id === id)).toEqual([scenario]);
      expect(scenario).toMatchObject({
        id,
        entry,
        element,
        dataset: {licence: 'MIT'},
        rungs: ['result', 'datum', 'formula', 'kernel', 'graph', 'table'],
        presentation: {primaryOutputCaptureId: `${id}-snapshots-${primary}-0`}
      });
      const pack = packs.find(candidate => candidate.id === entry);
      expect(registry.getPack(entry)?.operators).toEqual(pack?.operators);
      expect(Object.keys(pack?.operators ?? {})).toEqual([element]);
      expect(pack?.formulas?.[element]).toMatchObject({derivation: 'curated'});
      await expect(scenario!.load()).resolves.toHaveProperty('run', expect.any(Function));
    }
  } finally {
    vi.resetModules();
  }
});

it('exports the asynchronous entry point required by the public example viewer', async () => {
  const surfaces = await import(
    '../../../src/computation-lenses/scenarios/pointcloud-analysis/point-cloud-surfaces-operation.example'
  );
  const datumGrid = await import(
    '../../../src/computation-lenses/scenarios/geospatial-analysis/datum-grid-transform.example'
  );
  expect(surfaces.runExample.constructor.name).toBe('AsyncFunction');
  expect(datumGrid.runExample.constructor.name).toBe('AsyncFunction');
});
