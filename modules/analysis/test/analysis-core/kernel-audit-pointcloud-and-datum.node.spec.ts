// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUAdaptiveS2PredicateFilter,
  type GPUAdaptiveS2PredicateFilterProps
} from '../../src/geospatial-analysis/index';
import {GPUDatumGridTileCache} from '../../src/geospatial-analysis/index';
import {POINTCLOUD_AND_DATUM_CASES} from './kernel-audit/cases-pointcloud-and-datum';
import {
  createKernelAuditContext,
  getDeclaredNodes,
  recordShaderModules
} from './kernel-audit/kernel-audit-context';
import {auditWGSLModule, getWGSLModuleUsage} from './kernel-audit/kernel-audit-wgsl';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('pointcloud-and-datum', POINTCLOUD_AND_DATUM_CASES);

it('refuses S2 crossing with a wrong layout, planar context or missing endpoint', () => {
  const {device, view} = createKernelAuditContext('adaptive-s2-predicate-filter');
  try {
    const props = {
      predicate: 'crossing',
      first: view('float32x3', 3),
      second: view('float32x3', 3),
      third: view('float32x3', 3),
      fourth: view('float32x3', 3),
      output: view('sint32', 3)
    } satisfies GPUAdaptiveS2PredicateFilterProps;
    const wrongLayout = view('uint32x3', 3) as unknown as typeof props.first;
    expect(() => new GPUAdaptiveS2PredicateFilter({...props, first: wrongLayout})).toThrow(
      /^adaptive-s2-predicate-filter first must be packed, uint32-aligned float32x3/
    );
    expect(
      () =>
        new GPUAdaptiveS2PredicateFilter({
          ...props,
          spatialContext: {coordinateSpace: 'planar', metric: 'native'}
        })
    ).toThrow(
      /^adaptive-s2-predicate-filter spatialContext.coordinateSpace must be 'longitude-latitude'/
    );
    expect(() => new GPUAdaptiveS2PredicateFilter({...props, fourth: undefined})).toThrow(
      /^adaptive-s2-predicate-filter fourth is required only for crossing/
    );
  } finally {
    device.destroy();
  }
});

it('audits the datum tile packers for a mixed static and velocity working set', async () => {
  const context = createKernelAuditContext('datum-tile-pack');
  const cache = new GPUDatumGridTileCache({
    device: context.device,
    grids: [
      {width: 2, height: 2, origin: [0, 0], spacing: [1, 1], referenceEpoch: 2010},
      {width: 2, height: 2, origin: [1, 0], spacing: [1, 1]}
    ],
    maximumResidentTiles: 2,
    maximumResidentBytes: 192,
    async readTile(tileIndex) {
      const base = {samples: new Float32Array(12), mask: new Uint32Array(4).fill(1)};
      return tileIndex === 0 ? {...base, velocity: base} : base;
    }
  });
  try {
    const pages = await cache.acquireTiles([0, 1]);
    try {
      pages.importToGraph(context.graph);
      const packers: string[] = [];
      recordShaderModules(getDeclaredNodes(context), module => {
        const {source, constants, declaredBindings} = module;
        expect(auditWGSLModule(source, constants, declaredBindings)).toEqual([]);
        expect(getWGSLModuleUsage(source, constants)).toMatchObject({
          storageBuffers: 3,
          uniformBuffers: 1
        });
        packers.push(module.nodeId);
      });
      expect(packers).toEqual([
        'datum-grid-transform-pages-pack-0',
        'datum-grid-transform-pages-pack-1'
      ]);
    } finally {
      pages.release();
    }
  } finally {
    cache.destroy();
    context.device.destroy();
  }
});
