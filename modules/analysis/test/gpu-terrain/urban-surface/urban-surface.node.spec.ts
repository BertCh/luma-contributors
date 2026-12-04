// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUUrbanSurface} from '../../../src/gpu-terrain/urban-surface/gpu-urban-surface';
import {addUrbanSurfaceRecipe} from '../../../src/gpu-terrain/urban-surface/index';
import {getGPUPolygonRasterizationParameterValues} from '../../../src/raster-analysis/polygon-rasterization/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeCenterSupport,
  computeRectangleSupport,
  computeUrbanSurfaceReference,
  ELEVATION,
  GDAL_CENTER_SUPPORT,
  GRID,
  MAXIMUM_FLOAT32,
  PROJECTED_GDAL_SUPPORT,
  PROJECTED_GRID,
  PROJECTED_ROOF
} from './urban-surface-oracle';

function fixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const floatView = (name: string, length = 24) =>
    createTransientView(graph, name, 'float32', length);
  const uintView = (name: string, length = 24) =>
    createTransientView(graph, name, 'uint32', length);
  const elevation = {
    id: 'dem',
    format: 'float32' as const,
    verticalDatum: 'EPSG:5703',
    storage: {kind: 'buffer' as const, values: floatView('elevation')},
    validity: uintView('elevation-validity')
  };
  const canopyHeight = {
    id: 'canopy',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: floatView('canopy')},
    validity: uintView('canopy-validity')
  };
  const footprints = {
    heightReference: 'absolute' as const,
    verticalDatum: ' epsg:5703 ',
    heights: floatView('height', 0),
    crossingCapacity: 32,
    parameters: floatView('extent', 4),
    polygons: {
      positions: createTransientView(graph, 'positions', 'float32x2', 0),
      featureOffsets: uintView('feature-offsets', 1),
      polygonOffsets: uintView('polygon-offsets', 1),
      ringOffsets: uintView('ring-offsets', 1)
    }
  };
  const output = {
    values: floatView('dsm'),
    validity: uintView('dsm-validity'),
    status: {complete: uintView('complete', 1), candidateOverflow: uintView('overflow', 1)}
  };
  return {
    graph,
    floatView,
    uintView,
    props: {grid: GRID, elevation, canopyHeight, footprints, output}
  };
}

it('uses GDAL center support and the hand-derived maximum on a sloping grid', () => {
  expect(computeCenterSupport()).toEqual(GDAL_CENTER_SUPPORT);
  const relative = computeUrbanSurfaceReference('ground');
  const absolute = computeUrbanSurfaceReference('absolute');
  expect(relative.values).toEqual([
    109.25,
    110.25,
    137,
    122.5,
    123.5,
    105,
    119.25,
    118,
    NaN,
    132.5,
    133.5,
    115,
    129.25,
    121,
    126,
    132.25,
    132,
    -3,
    139.25,
    140.25,
    141.25,
    142.25,
    139,
    NaN
  ]);
  expect(absolute.values).toEqual([
    117.25,
    117.25,
    137,
    136.5,
    136.5,
    105,
    117.25,
    118,
    NaN,
    136.5,
    136.5,
    115,
    129,
    121,
    126,
    123,
    132,
    -3,
    130,
    131,
    132,
    133,
    139,
    NaN
  ]);
  expect(relative.validity).toEqual([
    1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0
  ]);
  // The zero-height observation is valid. Missing and masked roofs, and the courtyard, are absent.
  expect(relative.burnValidity).toEqual([
    1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0
  ]);
});

it('checks the grid, input bands, height convention and the delegated crossing limit at declaration', () => {
  const {graph, props, floatView} = fixture();
  const declare = (changed: Partial<Parameters<typeof addUrbanSurfaceRecipe>[1]>) =>
    addUrbanSurfaceRecipe(graph, {...props, ...changed});
  expect(() => declare({grid: {...GRID, width: 0}})).toThrow(
    /urban-surface grid dimensions must be positive integers/
  );
  expect(() => declare({grid: {...GRID, affine: [1, 0, 10, 0.1, -1, 24]}})).toThrow(
    /urban-surface grid.affine must be axis-aligned with positive x step and nonzero y step/
  );
  expect(() => declare({grid: {...GRID, affine: [1, 0, 1e40, 0, -1, 24]}})).toThrow(
    /urban-surface grid.affine must pack to finite float32 placement/
  );
  expect(() => declare({grid: {...GRID, width: 65536, height: 32768}})).toThrow(
    /urban-surface grid cell count with canopyHeight.*2147483647/
  );
  expect(() =>
    declare({
      elevation: {
        ...props.elevation,
        storage: {...props.elevation.storage, values: floatView('short-elevation', 23)}
      }
    })
  ).toThrow(/urban-surface elevation .*values must contain exactly one sample per pixel/);
  expect(() => declare({canopyHeight: {...props.canopyHeight, scale: 1e40}})).toThrow(
    /urban-surface canopyHeight.scale must be a finite number/
  );
  expect(() =>
    declare({footprints: {...props.footprints, heightReference: 'mixed' as 'absolute'}})
  ).toThrow(/urban-surface footprints.heightReference must be ground or absolute/);
  expect(() => declare({footprints: {...props.footprints, verticalDatum: 'EPSG:5773'}})).toThrow(
    /urban-surface footprints heights are EPSG:5773 but elevation is EPSG:5703/
  );
  expect(() => declare({footprints: {...props.footprints, crossingCapacity: 1}})).toThrow(
    /urban-surface-internal-footprints source.crossingCapacity must be an integer in \[2, 2147483648\]/
  );
  expect(() =>
    declare({footprints: {...props.footprints, parameters: floatView('short-placement', 3)}})
  ).toThrow(/urban-surface-internal-footprints source.parameters must have at least 4 rows/);
});

it('refuses a projected grid when float32 packing moves a roof by two cells', () => {
  const {graph, props} = fixture();
  const placement = getGPUPolygonRasterizationParameterValues(PROJECTED_GRID);
  const roundedGrid = {...PROJECTED_GRID, affine: [0.25, 0, placement[0], 0, -1, 1] as const};
  expect(computeRectangleSupport(PROJECTED_GRID, PROJECTED_ROOF)).toEqual(
    PROJECTED_GDAL_SUPPORT.world
  );
  expect(computeRectangleSupport(roundedGrid, PROJECTED_ROOF)).toEqual(
    PROJECTED_GDAL_SUPPORT.rounded
  );
  expect(PROJECTED_GDAL_SUPPORT.world[2]).toBe(1);
  expect(PROJECTED_GDAL_SUPPORT.rounded[2]).toBe(0);
  expect(() => addUrbanSurfaceRecipe(graph, {...props, grid: PROJECTED_GRID})).toThrow(
    /urban-surface grid.affine polygon placement origin and steps must be exactly representable in float32/
  );
});

it('invalidates a binary64 elevation above the output range and preserves an in-range neighbor', () => {
  const elevation = ELEVATION.slice();
  elevation[0] = 2e38;
  elevation[1] = 1e38;
  elevation[4] = MAXIMUM_FLOAT32;
  elevation[5] = MAXIMUM_FLOAT32;
  const roofs = new Float32Array([2e38, 19.5, NaN, 0, 100]);
  const result = computeUrbanSurfaceReference('ground', roofs, false, elevation);
  expect(Number.isNaN(result.values[0])).toBe(true);
  expect(result.validity.slice(0, 2)).toEqual([0, 1]);
  expect(result.values[1]).toBe(elevation[1] + roofs[0]);
  expect(result.validity.slice(4, 6)).toEqual([0, 1]);
  expect(result.values[5]).toBe(MAXIMUM_FLOAT32);
});

it('requires caller-owned packed outputs and disallows aliases with every input and status', () => {
  const {graph, props, floatView, uintView} = fixture();
  const declare = (output: typeof props.output) => addUrbanSurfaceRecipe(graph, {...props, output});
  expect(() =>
    declare({
      ...props.output,
      values: uintView('wrong-format') as unknown as typeof props.output.values
    })
  ).toThrow(/urban-surface output.values must be packed, uint32-aligned float32 GPU data/);
  expect(() => declare({...props.output, values: floatView('short-values', 23)})).toThrow(
    /urban-surface output.values must have 24 rows/
  );
  expect(() => declare({...props.output, validity: uintView('short-validity', 23)})).toThrow(
    /urban-surface output.validity must have 24 rows/
  );
  expect(() =>
    declare({
      ...props.output,
      status: {...props.output.status, complete: uintView('two-certificates', 2)}
    })
  ).toThrow(/urban-surface output.status.complete must have 1 rows/);
  expect(() => declare({...props.output, validity: props.elevation.validity})).toThrow(
    /urban-surface outputs must not share buffers with inputs: output.validity conflicts with/
  );
  expect(() =>
    declare({
      ...props.output,
      status: {...props.output.status, candidateOverflow: props.output.status.complete}
    })
  ).toThrow(/urban-surface.*output.status.complete.*output.status.candidateOverflow/);
});

it('returns the caller band and named stages by identity with a snapshotted affine', () => {
  const {graph, props} = fixture();
  const affine: [number, number, number, number, number, number] = [1, 0, 10, 0, -1, 24];
  const result = addUrbanSurfaceRecipe(graph, {...props, grid: {...GRID, affine}});
  affine[2] = 123;
  expect(result.grid.affine).toEqual(GRID.affine);
  expect(result.outputs.band.storage.values).toBe(props.output.values);
  expect(result.outputs.band.validity).toBe(props.output.validity);
  expect(result.outputs.band.verticalDatum).toBe('EPSG:5703');
  expect(result.contributors).toHaveLength(2);
  expect(result.status.stages.map(({stage}) => stage)).toEqual(['footprint-burn', 'urban-surface']);
  expect(result.status.stages[1].status.complete).toBe(props.output.status.complete);
});

it('permits disjoint words shared across dispatches and enforces co-bound storage rules', () => {
  const {graph, props, floatView, uintView} = fixture();
  const shared = floatView('shared-dsm-overflow', 2).buffer;
  const values = graph.createDataView(shared, {format: 'float32', length: 1});
  const candidateOverflow = graph.createDataView(shared, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const base = {
    ...props,
    grid: {...GRID, width: 1, height: 1},
    elevation: {
      ...props.elevation,
      validity: undefined,
      storage: {...props.elevation.storage, values: floatView('single-elevation', 1)}
    },
    canopyHeight: undefined
  };
  const output = {
    values,
    validity: uintView('single-validity', 1),
    status: {...props.output.status, candidateOverflow}
  };
  const alias = graph.createDataView(shared, {format: 'uint32', length: 1});
  expect(() =>
    addUrbanSurfaceRecipe(graph, {
      ...base,
      output: {...output, status: {...output.status, candidateOverflow: alias}}
    })
  ).toThrow(/output.values.*output.status.candidateOverflow.*logical byte ranges must not overlap/);
  const completeStorage = uintView('complete-and-other-word', 2).buffer;
  const complete = graph.createDataView(completeStorage, {format: 'uint32', length: 1});
  const neighboringFlag = graph.createDataView(completeStorage, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  expect(() =>
    addUrbanSurfaceRecipe(graph, {
      ...base,
      output: {...output, status: {complete, candidateOverflow: neighboringFlag}}
    })
  ).toThrow(
    /output.status.complete.*output.status.candidateOverflow.*aligned binding byte ranges must not overlap/
  );
  expect(() =>
    addUrbanSurfaceRecipe(graph, {
      ...base,
      output: {...output, validity: neighboringFlag, status: {complete, candidateOverflow}}
    })
  ).toThrow(/output.validity must not share a buffer with read-only output.status.complete/);
  const result = addUrbanSurfaceRecipe(graph, {...base, output});
  expect(result.outputs.band.storage.values).toBe(values);
  expect(result.outputs.status.candidateOverflow).toBe(candidateOverflow);
});

it('uploads expected placement separately and emits identical WGSL for translated grids', () => {
  const getKernels = (originX: number) => {
    const {graph, props, floatView, uintView} = fixture();
    const grid = {...GRID, affine: [1, 0, originX, 0, -1, 24] as const};
    const surface = new GPUUrbanSurface({
      id: 'urban-surface',
      grid,
      elevation: props.elevation,
      canopy: props.canopyHeight,
      burn: {
        values: floatView('burn-values'),
        validity: uintView('burn-validity'),
        status: {
          complete: uintView('burn-complete', 1),
          candidateOverflow: uintView('burn-overflow', 1)
        }
      },
      heightReference: 'ground',
      parameters: props.footprints.parameters,
      expectedPlacement: getGPUPolygonRasterizationParameterValues(grid),
      output: props.output
    });
    const nodes = surface.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual([
      'urban-surface-internal-expected-placement-upload',
      'urban-surface-internal-prepare-canopy',
      'urban-surface-internal-publish-status',
      'urban-surface-internal-publish-surface'
    ]);
    expect(nodes.length).toBeLessThanOrEqual(surface.estimatedCommandNodeCount);
    return getGPUCommandNodeKernelSources(nodes.filter(node => node.type === 'compute'));
  };
  const kernels = getKernels(10);
  expect(getKernels(11).map(kernel => kernel.source)).toEqual(kernels.map(kernel => kernel.source));
  const [canopy, status, surface] = kernels;
  expect(canopy.source).toContain('groundAndCanopyOffset + 2u * index');
  expect(status.source).toContain(
    'rasterPlacement[rasterPlacementOffset + 3u] == expectedPlacement[expectedPlacementOffset + 3u]'
  );
  expect(surface.source).toContain('surfaceComplete[surfaceCompleteOffset] == 1u && groundIsValid');
  expect(surface.source).toContain('if (sumFitsSurface(terrainElevation, heightAboveGround))');
  expect(surface.source).toContain('max(heightAboveGround, roofHeight)');
  for (const kernel of [canopy, surface]) {
    expect(kernel.source).toContain('fn getNaN() -> f32');
    expect(kernel.source).not.toContain('bitcast<f32>(0x7fc00000u)');
  }
  for (const kernel of kernels) {
    expect(getStorageBindingCount(kernel.source)).toBeLessThanOrEqual(8);
  }
});
