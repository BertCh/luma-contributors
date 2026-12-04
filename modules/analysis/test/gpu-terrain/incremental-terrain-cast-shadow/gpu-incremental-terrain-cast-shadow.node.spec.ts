// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUIncrementalTerrainCastShadow,
  type GPUIncrementalTerrainCastShadowProps
} from '../../../src/gpu-terrain/incremental-terrain-cast-shadow/index';
import {getGPUTerrainCastShadowParameterValues} from '../../../src/gpu-terrain/terrain-illumination/gpu-terrain-cast-shadow';
import {
  createInputBuffer,
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {recomputeShadowReference} from './incremental-terrain-cast-shadow-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function makeProps(graph: GPUCommandGraph, width = 10, height = 9) {
  const cellCount = width * height;
  const tileCount = Math.ceil(width / 8) * Math.ceil(height / 8);
  function imported<Format extends 'float32' | 'uint32'>(name: string, format: Format) {
    const buffer = graph.importBuffer({id: name, usage: Buffer.STORAGE, byteLength: cellCount * 4});
    return graph.createDataView(buffer, {format, length: cellCount});
  }
  return {
    grid: {width, height, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    elevation: {
      id: 'elevation',
      format: 'float32',
      storage: {kind: 'buffer', values: imported('elevation', 'float32')}
    },
    maximumRadius: 10,
    editBounds: createTransientView(graph, 'edit', 'uint32', 4),
    parameters: createTransientView(graph, 'solar-parameters', 'float32', 16),
    output: {
      sunVisibility: imported('sun-visibility', 'float32'),
      validity: imported('validity', 'uint32'),
      pixelBounds: createTransientView(graph, 'bounds', 'uint32', 4),
      tileMask: createTransientView(graph, 'tile-mask', 'uint32', tileCount),
      status: {
        count: createTransientView(graph, 'count', 'uint32', 1),
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)
      }
    }
  } satisfies GPUIncrementalTerrainCastShadowProps;
}

it('rejects unsupported grids, source metadata, and traversal budgets at construction', () => {
  const props = makeProps(new GPUCommandGraph(device));
  const {grid, elevation} = props;
  const construct = (changes: Partial<GPUIncrementalTerrainCastShadowProps>) =>
    new GPUIncrementalTerrainCastShadow({...props, ...changes});
  expect(() => construct({grid: {...grid, width: 32768}})).toThrow(
    /^incremental-terrain-cast-shadow grid.width must be an integer in \[1, 32767\]/
  );
  expect(() => construct({grid: {...grid, height: 0}})).toThrow(
    /^incremental-terrain-cast-shadow grid.height must be an integer in \[1, 32767\]/
  );
  expect(() => construct({grid: {...grid, width: 8192, height: 8192}})).toThrow(
    /^incremental-terrain-cast-shadow grid cell count must be at most 33554432/
  );
  expect(() => construct({grid: undefined as unknown as typeof grid})).toThrow(
    /^incremental-terrain-cast-shadow grid.affine must be six finite values/
  );
  expect(() => construct({grid: {...grid, affine: [1, 0, NaN, 0, -1, 0]}})).toThrow(
    /^incremental-terrain-cast-shadow grid affine must be six finite values/
  );
  expect(() => construct({grid: {...grid, affine: [-1, 0, 0, 0, -1, 0]}})).toThrow(
    /^incremental-terrain-cast-shadow grid.affine must be axis-aligned with columns advancing east/
  );
  expect(() => construct({grid: {...grid, affine: [1, 0, 0, 0, 0, 0]}})).toThrow(
    /^incremental-terrain-cast-shadow grid.affine pixel-axis lengths must be positive and finite/
  );
  expect(() => construct({cellSizeMode: 'geographic' as unknown as 'uniform'})).toThrow(
    /^incremental-terrain-cast-shadow cellSizeMode must be uniform/
  );
  for (const coordinateReferenceSystem of [
    {authority: 'EPSG:4326'},
    {projectionJson: {type: 'GeographicCRS'}}
  ]) {
    expect(() =>
      construct({
        grid: {...grid, affine: [0.001, 0, 0, 0, -0.001, 0], coordinateReferenceSystem}
      })
    ).toThrow(
      /^incremental-terrain-cast-shadow grid.coordinateReferenceSystem declares angular coordinates/
    );
  }
  expect(() =>
    construct({grid: {...grid, coordinateReferenceSystem: {authority: 'EPSG:3857'}}})
  ).not.toThrow();
  for (const maximumRadius of [0, 2.5, 257]) {
    expect(() => construct({maximumRadius})).toThrow(
      /^incremental-terrain-cast-shadow maximumRadius must be an integer in \[1, 256\]/
    );
  }
  expect(() => construct({elevation: undefined as unknown as typeof elevation})).toThrow(
    /^incremental-terrain-cast-shadow elevation must supply a float32 buffer band/
  );
  expect(() =>
    construct({elevation: {...elevation, format: 'uint32' as unknown as 'float32'}})
  ).toThrow(/^incremental-terrain-cast-shadow elevation must be a float32 buffer band/);
  expect(() => construct({elevation: {...elevation, id: ''}})).toThrow(
    /^incremental-terrain-cast-shadow elevation.id must be a nonempty band identifier/
  );
  expect(() => construct({elevation: {...elevation, scale: 1e80}})).toThrow(
    /^incremental-terrain-cast-shadow elevation.scale and elevation.offset must be finite as float32/
  );
  expect(() => construct({elevation: {...elevation, noDataValue: Infinity}})).toThrow(
    /^incremental-terrain-cast-shadow elevation.noDataValue must be finite as float32 or NaN/
  );
});

it('rejects projected feet before evaluating an adjacent obstruction against a metre cutoff', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph, 2, 1);
  const elevation = Float32Array.of(0, 5);
  const settings = {
    azimuthDegrees: 90,
    altitudeDegrees: 20,
    angularRadiusDegrees: 0,
    maximumDistance: 5
  };
  const metresPerFoot = 0.3048;
  const foot = {type: 'LinearUnit', name: 'foot', conversion_factor: metresPerFoot};
  const footGrid = {
    ...props.grid,
    affine: [10, 0, 0, 0, -10, 0] as const,
    coordinateReferenceSystem: {
      projectionJson: {
        type: 'ProjectedCRS',
        coordinate_system: {
          axis: [{unit: foot}, {unit: foot}]
        }
      }
    }
  };
  const separationMetres = 10 * metresPerFoot;
  const metreGrid = {
    ...props.grid,
    affine: [separationMetres, 0, 0, 0, -separationMetres, 0] as const,
    coordinateReferenceSystem: {authority: 'EPSG:3857'}
  };
  const buffers: Buffer[] = [];
  function input(name: string, values: Float32Array) {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, 'float32');
  }

  try {
    const elevationView = input('obstruction', elevation);
    const construct = (name: string, grid: GPUIncrementalTerrainCastShadowProps['grid']) =>
      new GPUIncrementalTerrainCastShadow({
        ...props,
        grid,
        maximumRadius: 1,
        elevation: {...props.elevation, storage: {kind: 'buffer', values: elevationView}},
        parameters: input(name, getGPUTerrainCastShadowParameterValues(settings, grid))
      });

    // The east neighbor is 3.048 m away and blocks the 20-degree sun. Treating the raw
    // spacing of 10 as metres would exclude it at the 5 m cutoff.
    const reference = recomputeShadowReference({
      width: 2,
      height: 1,
      cellSize: [separationMetres, separationMetres],
      majorAxis: 'column',
      slope: 0,
      travelSign: 1,
      maximumRadius: 1,
      maximumDistance: settings.maximumDistance,
      altitudeDegrees: settings.altitudeDegrees,
      elevation
    });
    expect(Array.from(reference.sunVisibility)).toEqual([0, 1]);
    expect(() => construct('foot-parameters', footGrid)).toThrow(
      /^incremental-terrain-cast-shadow grid.coordinateReferenceSystem horizontal units must agree with spatialContext/
    );
    expect(() => construct('metre-parameters', metreGrid)).not.toThrow();
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});

it('rejects wrong view shapes, unsupported statuses, transient caches, and aliases', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const {elevation, output} = props;
  const construct = (changes: Partial<GPUIncrementalTerrainCastShadowProps>) =>
    new GPUIncrementalTerrainCastShadow({...props, ...changes});
  const transientFloat = createTransientView(graph, 'transient-float', 'float32', 90);
  const transientWord = createTransientView(graph, 'transient-word', 'uint32', 90);
  const badStatus = {...output.status, approximation: output.status.count};
  expect(() =>
    construct({
      elevation: {...elevation, storage: {...elevation.storage, values: props.parameters}}
    })
  ).toThrow(/^incremental-terrain-cast-shadow elevation.storage.values must have 90 rows/);
  expect(() => construct({elevation: {...elevation, validity: props.editBounds}})).toThrow(
    /^incremental-terrain-cast-shadow elevation.validity must have 90 rows/
  );
  expect(() => construct({editBounds: output.status.count})).toThrow(
    /^incremental-terrain-cast-shadow editBounds must have 4 rows/
  );
  expect(() =>
    construct({parameters: props.editBounds as unknown as typeof props.parameters})
  ).toThrow(/^incremental-terrain-cast-shadow parameters must be packed, uint32-aligned float32/);
  expect(() => construct({parameters: transientFloat})).toThrow(
    /^incremental-terrain-cast-shadow parameters must have 16 rows/
  );
  expect(() => construct({output: undefined as unknown as typeof output})).toThrow(
    /^incremental-terrain-cast-shadow output must supply caches, bounds, mask and status/
  );
  expect(() =>
    construct({output: {...output, status: undefined as unknown as typeof output.status}})
  ).toThrow(
    /^incremental-terrain-cast-shadow output.status must supply complete, invalidCount and count/
  );
  expect(() => construct({output: {...output, status: badStatus}})).toThrow(
    /^incremental-terrain-cast-shadow output.status.approximation/
  );
  for (const name of ['count', 'complete', 'invalidCount'] as const) {
    expect(() =>
      construct({output: {...output, status: {...output.status, [name]: props.editBounds}}})
    ).toThrow(`incremental-terrain-cast-shadow output.status.${name} must have 1 rows`);
  }
  expect(() => construct({output: {...output, sunVisibility: props.parameters}})).toThrow(
    /^incremental-terrain-cast-shadow output.sunVisibility must have 90 rows/
  );
  expect(() => construct({output: {...output, validity: props.editBounds}})).toThrow(
    /^incremental-terrain-cast-shadow output.validity must have 90 rows/
  );
  expect(() => construct({output: {...output, pixelBounds: output.status.count}})).toThrow(
    /^incremental-terrain-cast-shadow output.pixelBounds must have 4 rows/
  );
  expect(() => construct({output: {...output, tileMask: output.status.count}})).toThrow(
    /^incremental-terrain-cast-shadow output.tileMask must have 4 rows/
  );
  expect(() =>
    construct({output: {...output, sunVisibility: transientFloat, validity: transientWord}})
  ).toThrow(
    /^incremental-terrain-cast-shadow output.sunVisibility and output.validity must use imported/
  );
  expect(() => construct({output: {...output, sunVisibility: elevation.storage.values}})).toThrow(
    /^incremental-terrain-cast-shadow outputs must not share buffers with inputs: output.sunVisibility/
  );
  expect(() => construct({output: {...output, tileMask: output.pixelBounds}})).toThrow(
    /^incremental-terrain-cast-shadow .*output.pixelBounds.*output.tileMask.*logical byte ranges/
  );
});

it('refuses shared cache and planning storage and retries graph declaration after preflight', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const sharedBuffer = graph.importBuffer({
    id: 'aliased-cache-and-count',
    usage: Buffer.STORAGE,
    byteLength: 1024
  });
  const sunVisibility = graph.createDataView(sharedBuffer, {format: 'float32', length: 90});
  const count = graph.createDataView(sharedBuffer, {format: 'uint32', length: 1, byteOffset: 512});
  expect(
    () =>
      new GPUIncrementalTerrainCastShadow({
        ...props,
        output: {...props.output, sunVisibility, status: {...props.output.status, count}}
      })
  ).toThrow(
    /^incremental-terrain-cast-shadow outputs must not share buffers with inputs: output.status.count conflicts with output.sunVisibility/
  );
  const corrected = new GPUIncrementalTerrainCastShadow({
    ...props,
    output: {...props.output, sunVisibility}
  });
  const originalLimit = device.limits.maxStorageBuffersPerShaderStage;
  try {
    Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 5});
    expect(() => corrected.getCommandNodes(graph)).toThrow(
      /^incremental-terrain-cast-shadow dirty tile storage bindings must be at most 5/
    );
  } finally {
    Object.assign(device.limits, {maxStorageBuffersPerShaderStage: originalLimit});
  }
  expect(corrected.getCommandNodes(graph)).toHaveLength(corrected.estimatedCommandNodeCount);
});

it('captures topology and emits a bounded footprint followed by dirty indirect dispatch', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const contributor = new GPUIncrementalTerrainCastShadow(props);
  props.grid.width = 1;
  props.grid.affine[4] = 1;
  props.maximumRadius = 1;
  props.elevation.storage.values = props.parameters;
  props.output.validity = props.output.status.count;

  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  const kernels = getParsedKernelSources(nodes);
  const footprint = kernels.configurations.find(kernel => kernel.id.endsWith('-footprint'));
  expect(footprint?.constants).toMatchObject({
    SHADOW_WIDTH: 10,
    SHADOW_HEIGHT: 9,
    ROWS_ADVANCE_NORTH: 0,
    MAXIMUM_RADIUS: 10
  });
  expect(footprint?.source).toContain('let majorReach = -travelSign * i32(maximumMajorSteps)');
  const recompute = [...kernels].find(([name]) => name.endsWith('-recompute'))?.[1];
  expect(recompute).toContain('recomputeDirtyCell(cell.x, cell.y, cell.y * RASTER_WIDTH + cell.x)');
  expect(recompute).toContain('if (rayMajor < 0 || rayMajor >= majorExtent) { break; }');
  expect(recompute).toContain('validityValues[validityValuesOffset + cellIndex] = 0u');
  expect(recompute).toContain(
    'isTerrainSweepTangentGreater(candidateRise, candidateSteps, bestRise, bestSteps)'
  );
  expect(recompute).toContain('return candidateRise * bestSteps > bestRise * candidateSteps;');
  expect(recompute).toContain(
    'getTerrainSweepHorizonAngle(bestElevation, centerElevation, zFactor,'
  );
  expect(nodes.at(-1)?.id).toMatch(/-dirty-region-stage-0-recompute$/);
});

it('checks the dense oracle on horizontal, diagonal, and invalid cells', () => {
  const settings = {
    width: 5,
    height: 1,
    cellSize: [1, 1],
    majorAxis: 'column',
    slope: 0,
    travelSign: 1,
    maximumRadius: 2,
    maximumDistance: 0,
    altitudeDegrees: 30,
    elevation: Float32Array.of(0, 0, -9999, 4, 0),
    noDataValue: -9999
  } as const;
  const raised = recomputeShadowReference(settings);
  // Observer 1 sees the wall two steps away through a missing cell. Observer 0 cannot reach it.
  expect(Array.from(raised.sunVisibility)).toEqual([1, 0, NaN, 1, 1]);
  expect(Array.from(raised.validity)).toEqual([1, 1, 0, 1, 1]);
  settings.elevation[3] = 0;
  expect(Array.from(recomputeShadowReference(settings).sunVisibility)).toEqual([1, 1, NaN, 1, 1]);

  const diagonal = recomputeShadowReference({
    ...settings,
    width: 3,
    height: 3,
    majorAxis: 'row',
    slope: 0.5,
    elevation: Float32Array.of(0, 0, 0, 0, 4, 0, 0, 0, 0)
  });
  // The line through (0,0) contains (1,1). The one through (1,0) instead contains (2,1).
  expect(Array.from(diagonal.sunVisibility)).toEqual([0, 1, 1, 1, 1, 1, 1, 1, 1]);
});

it('rounds raw nodata and calibrated elevation before the independent angle calculation', () => {
  const settings = {
    width: 1,
    height: 1,
    cellSize: [1, 1],
    majorAxis: 'column',
    slope: 0,
    travelSign: 1,
    maximumRadius: 1,
    maximumDistance: 0,
    altitudeDegrees: 0.03
  } as const;
  const noData = recomputeShadowReference({
    ...settings,
    elevation: Float32Array.of(0.1),
    noDataValue: 0.1
  });
  expect(Array.from(noData.validity)).toEqual([0]);
  expect(Array.from(noData.sunVisibility)).toEqual([NaN]);

  const calibrated = recomputeShadowReference({
    ...settings,
    width: 2,
    elevation: Float32Array.of(0, 1),
    scale: 0.001,
    offset: 100000
  });
  // A millimeter at 1 m subtends about 0.057 degrees, but 100000.001 rounds to 100000.
  expect(Array.from(calibrated.validity)).toEqual([1, 1]);
  expect(Array.from(calibrated.sunVisibility)).toEqual([1, 1]);
});
