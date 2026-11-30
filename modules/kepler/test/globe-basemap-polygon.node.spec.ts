// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {_GlobeViewport as GlobeViewport, WebMercatorViewport} from '@deck.gl/core';
import {SolidPolygonLayer} from '@deck.gl/layers';
import {ScenegraphLayer} from '@deck.gl/mesh-layers';
import {GPUVector} from '@luma.gl/graph/gpu-data';
import type {ShaderModule} from '@luma.gl/shaders';
import {Matrix4} from '@math.gl/core/matrix';
import {cutPolygonByGrid} from '@math.gl/geometry/polygon';
import {describe, expect, test, vi} from 'vitest';
import {GPUTripMarkerLayer} from '../../../examples/deck/kepler-compute/gpu-layers/layers/gpu-trip-marker-layer';
import {GlobeBasemapPolygonLayer} from '../../../examples/deck/kepler-compute/src/globe-basemap-polygon-layer';
import {ResidentScenegraphPointLayer} from '../../../examples/deck/kepler-compute/src/scenegraph-resident-layer';

vi.mock('@kepler.gl/layers', () => ({toCorsSafeGcsUrl: (url: string) => url}));

// Same linear units as deck's OSMTile512 descriptor. These are the fields its subdivision method
// reads; initialize just that CPU state, without constructing attributes or requiring a device.
const EARTH_RADIUS_METERS = 6378137;
const METERS_PER_TILE_UNIT = (2 * Math.PI * EARTH_RADIUS_METERS) / 512;
const TILE_CRS = {
  signature: 'OSMTile512',
  coordinateFrame: 'projected',
  ellipsoid: {semiMajorAxis: EARTH_RADIUS_METERS},
  xUnit: {metersPerUnit: METERS_PER_TILE_UNIT},
  yUnit: {metersPerUnit: METERS_PER_TILE_UNIT}
};

function createPolygonLayer(zoom: number) {
  const layer = new GlobeBasemapPolygonLayer({
    data: [],
    coordinateSystem: 'OSMTile512',
    modelMatrix: new Matrix4().scale([512 / 2 ** zoom, 512 / 2 ** zoom, 1])
  });
  Object.assign(layer, {
    context: {viewport: new GlobeViewport({width: 800, height: 600, zoom: 1.2, resolution: 72})},
    internalState: {sourceCrs: TILE_CRS}
  });
  return layer;
}

function getRingArea(positions: ArrayLike<number>, start: number, end: number): number {
  let twiceArea = 0;
  for (let index = start, previous = end - 3; index < end; previous = index, index += 3) {
    twiceArea +=
      positions[previous] * positions[index + 1] - positions[index] * positions[previous + 1];
  }
  return Math.abs(twiceArea) / 2;
}

function getCutArea(pieces: ReturnType<typeof cutPolygonByGrid>): number {
  return pieces.reduce((area, piece) => {
    const positions = piece.positions;
    const boundaries = [0, ...Array.from(piece.holeIndices ?? []), positions.length];
    let polygonArea = getRingArea(positions, boundaries[0], boundaries[1]);
    for (let hole = 1; hole < boundaries.length - 1; hole++) {
      polygonArea -= getRingArea(positions, boundaries[hole], boundaries[hole + 1]);
    }
    return area + polygonArea;
  }, 0);
}

test('cuts the full z0 water polygon into equal-area cells on the binary grid', () => {
  const layer = createPolygonLayer(0);
  const nativeStep = SolidPolygonLayer.prototype.getSubdivisionStep.call(layer);
  const positions = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0];
  expect(nativeStep).toBeCloseTo(1 / 72, 15);
  const nativePieces = cutPolygonByGrid(positions, null, {
    size: 3,
    gridResolution: nativeStep,
    edgeTypes: true
  });
  expect(getCutArea(nativePieces)).toBeCloseTo(1, 12);
  const step = layer.getSubdivisionStep();
  expect(step).toBe(1 / 128);
  const pieces = cutPolygonByGrid(positions, null, {
    size: 3,
    gridResolution: step,
    edgeTypes: true
  });
  expect(pieces).toHaveLength(128 * 128);
  expect(getCutArea(pieces)).toBe(1);
  for (const piece of pieces) {
    expect(getRingArea(piece.positions, 0, piece.positions.length)).toBe(step ** 2);
    expect(piece.edgeTypes).toHaveLength(piece.positions.length / 3);
    expect(Array.from(piece.positions).every(Number.isFinite)).toBe(true);
  }
});

test('preserves tile buffers and holes on the finer globe grid', () => {
  const outer = [
    -0.0625, -0.0625, 0, 1.0625, -0.0625, 0, 1.0625, 1.0625, 0, -0.0625, 1.0625, 0, -0.0625,
    -0.0625, 0
  ];
  const hole = [
    0.375, 0.375, 0, 0.375, 0.625, 0, 0.625, 0.625, 0, 0.625, 0.375, 0, 0.375, 0.375, 0
  ];
  const pieces = cutPolygonByGrid([...outer, ...hole], [outer.length], {
    size: 3,
    gridResolution: createPolygonLayer(0).getSubdivisionStep(),
    edgeTypes: true
  });
  expect(getCutArea(pieces)).toBe(1.125 ** 2 - 0.25 ** 2);
});

test.each([0, 1, 4, 9, 14])('tile zoom %s keeps at least the native globe resolution', zoom => {
  const layer = createPolygonLayer(zoom);
  const nativeStep = SolidPolygonLayer.prototype.getSubdivisionStep.call(layer);
  const step = layer.getSubdivisionStep();
  expect(Number.isInteger(Math.log2(step))).toBe(true);
  expect(step).toBeLessThanOrEqual(nativeStep);
  expect(step).toBeGreaterThanOrEqual(nativeStep / 2);
});

test('a planar viewport keeps subdivision disabled', () => {
  const layer = createPolygonLayer(0);
  Object.assign(layer, {
    context: {viewport: new WebMercatorViewport({width: 800, height: 600, zoom: 1.2})}
  });
  expect(layer.getSubdivisionStep()).toBe(0);
});

test('a native step immediately below a power of two is never rounded to a coarser grid', () => {
  const getNativeStep = vi
    .spyOn(SolidPolygonLayer.prototype, 'getSubdivisionStep')
    .mockReturnValue(1 - Number.EPSILON / 2);
  try {
    expect(createPolygonLayer(0).getSubdivisionStep()).toBe(0.5);
  } finally {
    getNativeStep.mockRestore();
  }
});

// Build the actual sublayers with an inert chunk so shader selection needs no device or glTF.
describe.each([
  {
    name: 'resident point scenegraph',
    createLayer: (lighting: 'flat' | 'pbr') =>
      new ResidentScenegraphPointLayer({
        positions: new GPUVector({type: 'data', name: 'positions', format: 'float32x2', data: []}),
        scenegraph: 'model.glb',
        sizeScale: 1,
        orientation: [0, 0, 0],
        color: [255, 255, 255, 255],
        lighting
      })
  },
  {
    name: 'resident trip marker',
    createLayer: (lighting: 'flat' | 'pbr') =>
      new GPUTripMarkerLayer({
        getPath: new GPUVector({
          type: 'data',
          name: 'path',
          format: 'vertex-list<float32x3>',
          data: []
        }),
        getTimestamps: new GPUVector({
          type: 'data',
          name: 'timestamps',
          format: 'vertex-list<float32>',
          data: []
        }),
        currentTime: 0,
        scenegraph: 'model.glb',
        lighting
      })
  }
])('$name shader dependencies', ({createLayer}) => {
  test.each([
    {backend: 'webgpu', lighting: 'pbr'},
    {backend: 'webgpu', lighting: 'flat'},
    {backend: 'webgl', lighting: 'pbr'}
  ] as const)('includes each PBR dependency once on $backend with $lighting lighting', ({
    backend,
    lighting
  }) => {
    const layer = createLayer(lighting);
    Object.assign(layer, {
      state: {chunks: [{chunkIndex: 0, rowIndexBase: 0, data: {length: 1, attributes: {}}}]}
    });
    const chunk = layer.renderLayers()[0];
    expect(chunk).toBeInstanceOf(ScenegraphLayer);
    Object.assign(chunk, {
      context: {
        device: {type: backend},
        viewport: new WebMercatorViewport(),
        defaultShaderModules: [],
        defaultShaderPlugins: []
      }
    });
    const {modules} = (chunk as ScenegraphLayer).getShaders() as {modules: ShaderModule[]};
    const material = modules.find(shaderModule => shaderModule.name === 'pbrMaterial');
    const dependencies = material?.dependencies?.map(dependency => dependency.name);
    for (const name of ['areaLighting', 'ibl', 'pbrScene']) {
      expect(
        dependencies?.filter(dependency => dependency === name),
        name
      ).toHaveLength(1);
    }
  });
});
