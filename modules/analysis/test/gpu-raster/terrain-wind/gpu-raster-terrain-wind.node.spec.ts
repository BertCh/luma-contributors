// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  GPURasterTerrainWind,
  type GPURasterTerrainWindProps
} from '../../../src/raster-analysis/terrain-wind/gpu-raster-terrain-wind';
import {getGPURasterTerrainWindParameterValues} from '../../../src/raster-analysis/terrain-wind/terrain-wind-parameters';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  makeAnisotropicTerrainWindInput,
  makeTerrainWindManufacturedInput,
  solveTerrainWindOnCPU
} from './terrain-wind-oracle';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(format: Format, length = 8) =>
    createTransientView(graph, `fixture-${serial++}`, format, length);
  const props: GPURasterTerrainWindProps = {
    id: 'wind-test',
    grid: makeGPURasterMetadata({width: 4, height: 2}),
    elevation: {
      id: 'dem',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32')},
      validity: view('uint32')
    },
    velocity: view('float32x2'),
    parameters: view('float32', 1),
    output: {
      depth: view('float32'),
      velocity: view('float32x2'),
      faceDischargeX: view('float32', 10),
      faceDischargeY: view('float32', 12),
      validity: view('uint32'),
      status: {complete: view('uint32', 1), invalidCount: view('uint32', 1)}
    }
  };
  return {device, graph, props, view};
}

it('packs the lid elevation and rejects nonfinite float32 values without touching the destination', () => {
  const destination = Float32Array.of(99, 17);
  expect(getGPURasterTerrainWindParameterValues({upperSurfaceElevation: -23}, destination)).toBe(
    destination
  );
  expect([...destination]).toEqual([-23, 17]);
  for (const upperSurfaceElevation of [NaN, Infinity, 1e40, 2 ** 31]) {
    expect(() =>
      getGPURasterTerrainWindParameterValues({upperSurfaceElevation}, destination)
    ).toThrow(
      /^getGPURasterTerrainWindParameterValues upperSurfaceElevation must be a finite number/
    );
    expect([...destination]).toEqual([-23, 17]);
  }
  expect(() =>
    getGPURasterTerrainWindParameterValues({upperSurfaceElevation: 2}, new Float32Array(0))
  ).toThrow(/^getGPURasterTerrainWindParameterValues target must hold 1/);
});

it('refuses malformed construction props with the contributor ID and relevant limit', () => {
  const {device, props, view} = createFixture();
  const wrongVelocity = view('float32') as unknown as GPURasterTerrainWindProps['velocity'];
  const output = props.output;
  const cases: [Partial<GPURasterTerrainWindProps>, string][] = [
    [{cellSizeMode: 'geographic' as 'uniform'}, "cellSizeMode must be 'uniform'"],
    [{grid: undefined}, 'grid must supply raster metadata'],
    [{grid: {...props.grid, affine: undefined!}}, 'grid.affine must be six finite values'],
    [
      {grid: {...props.grid, affine: [1, 0, Infinity, 0, 1, 0]}},
      'grid affine must be six finite values'
    ],
    [{grid: {...props.grid, width: 3}}, 'grid.width must be a power of two in [2, 2048]'],
    [{grid: {...props.grid, height: 4096}}, 'grid.height must be a power of two in [2, 2048]'],
    [
      {grid: {...props.grid, affine: [1, 1, 0, 0, 1, 0]}},
      'grid.affine must have orthogonal pixel axes'
    ],
    [
      {grid: {...props.grid, affine: [0, 0, 0, 0, 1, 0]}},
      'grid.affine pixel-axis lengths must be positive and finite'
    ],
    [
      {grid: {...props.grid, affine: [2 ** -21, 0, 0, 0, 1, 0]}},
      'grid.affine column spacing in metres must be a finite number in'
    ],
    [
      {grid: {...props.grid, pixelInterpretation: 'invalid' as 'area'}},
      "grid.pixelInterpretation must be 'area' or 'point'"
    ],
    [
      {grid: {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:4326'}}},
      'grid.coordinateReferenceSystem must identify planar linear coordinates'
    ],
    [
      {grid: {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:2263'}}},
      'grid.coordinateReferenceSystem.authority must resolve to metres or supply a metric'
    ],
    [
      {
        grid: {
          ...props.grid,
          coordinateReferenceSystem: {authority: '+proj=utm +zone=10 +datum=WGS84 +units=us-ft'}
        }
      },
      'grid.coordinateReferenceSystem.authority must describe planar coordinates in metres'
    ],
    [{elevation: undefined}, 'elevation must supply a float32 band'],
    [
      {elevation: {...props.elevation, storage: undefined!}},
      'elevation.storage must supply a buffer'
    ],
    [
      {elevation: {...props.elevation, format: 'uint32' as 'float32'}},
      "elevation.format must be 'float32'"
    ],
    [
      {
        elevation: {
          ...props.elevation,
          storage: {...props.elevation.storage, kind: 'texture' as 'buffer'}
        }
      },
      "elevation.storage.kind must be 'buffer'"
    ],
    [{elevation: {...props.elevation, id: ''}}, 'elevation.id must be a nonempty band identifier'],
    [{elevation: {...props.elevation, scale: 1e40}}, 'elevation.scale must be a finite number'],
    [
      {elevation: {...props.elevation, offset: Infinity}},
      'elevation.offset must be a finite number'
    ],
    [
      {elevation: {...props.elevation, noDataValue: Infinity}},
      'elevation.noDataValue must be a finite number'
    ],
    [
      {elevation: {...props.elevation, storage: {kind: 'buffer', values: view('float32', 7)}}},
      'elevation.storage.values must have 8 rows'
    ],
    [
      {elevation: {...props.elevation, validity: view('uint32', 7)}},
      'elevation.validity must have 8 rows'
    ],
    [{velocity: wrongVelocity}, 'velocity must be packed, uint32-aligned float32x2 GPU data'],
    [{velocity: view('float32x2', 7)}, 'velocity must have 8 rows'],
    [{parameters: view('float32', 2)}, 'parameters must have 1 rows'],
    [{output: undefined}, 'output must supply projected raster views'],
    [
      {output: {...output, status: undefined!}},
      'output.status must supply complete and invalidCount views'
    ],
    [
      {
        output: {...output, status: Object.assign({}, output.status, {overflow: view('uint32', 1)})}
      },
      'output.status accepts only complete and invalidCount'
    ],
    [{output: {...output, depth: view('float32', 7)}}, 'output.depth must have 8 rows'],
    [{output: {...output, velocity: view('float32x2', 7)}}, 'output.velocity must have 8 rows'],
    [
      {output: {...output, faceDischargeX: view('float32', 9)}},
      'output.faceDischargeX must have 10 rows'
    ],
    [
      {output: {...output, faceDischargeY: view('float32', 10)}},
      'output.faceDischargeY must have 12 rows'
    ],
    [{output: {...output, validity: view('uint32', 7)}}, 'output.validity must have 8 rows'],
    [
      {output: {...output, status: {...output.status, complete: view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    ],
    [
      {output: {...output, status: {...output.status, invalidCount: view('uint32', 2)}}},
      'output.status.invalidCount must have 1 rows'
    ],
    [
      {output: {...output, depth: props.elevation.storage.values}},
      'outputs must not share buffers with inputs: output.depth conflicts with elevation.storage.values'
    ],
    [
      {output: {...output, status: {...output.status, invalidCount: output.status.complete}}},
      'outputs must not share buffers with inputs: output.status.complete conflicts with output.status.invalidCount'
    ]
  ];
  try {
    for (const [changes, message] of cases) {
      expect(() => new GPURasterTerrainWind({...props, ...changes}), message).toThrow(
        `wind-test ${message}`
      );
    }
  } finally {
    device.destroy();
  }
});

it('accepts a recognized metric authority and resolves the units of explicit WKT', () => {
  const {device, props} = createFixture();
  const geographicWkt =
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]';
  const projectedWkt = (unitDefinition: string) =>
    `PROJCS["Local projected grid",${geographicWkt},PROJECTION["Transverse_Mercator"],${unitDefinition}]`;
  const construct = (coordinateReferenceSystem: typeof props.grid.coordinateReferenceSystem) =>
    new GPURasterTerrainWind({...props, grid: {...props.grid, coordinateReferenceSystem}});
  try {
    expect(() => construct({authority: 'EPSG:32610'})).not.toThrow();
    expect(() =>
      construct({
        authority: 'LOCAL:UnregisteredMetreGrid',
        wellKnownText: projectedWkt('UNIT["metre",1]')
      })
    ).not.toThrow();
    expect(() =>
      construct({authority: 'EPSG:2263', wellKnownText: projectedWkt('UNIT["foot",0.3048]')})
    ).toThrow(
      'wind-test grid.coordinateReferenceSystem.wellKnownText must describe planar coordinates in metres'
    );
  } finally {
    device.destroy();
  }
});

it('refuses an unsupported Poisson workgroup before reserving scratch IDs', () => {
  const {device, graph, props} = createFixture();
  const contributor = new GPURasterTerrainWind(props);
  try {
    Object.defineProperty(device.limits, 'maxComputeInvocationsPerWorkgroup', {
      value: 128,
      configurable: true
    });
    expect(() => graph.add(contributor)).toThrow(
      'wind-test grid reduction requires 256 invocations in a 1D workgroup'
    );
    Object.defineProperty(device.limits, 'maxComputeInvocationsPerWorkgroup', {value: 256});
    // Retrying with the same ID and graph recovers every scratch ID.
    expect(() => graph.add(contributor)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('snapshots the construction fields and declares a bounded periodic solve before publication', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const originalComplete = props.output.status.complete;
    const contributor = new GPURasterTerrainWind(props);
    props.grid.width = 3;
    props.elevation.validity = undefined;
    props.output.status.complete = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes).configurations;
    const forcing = sources.find(({id}) => id === 'wind-test-forcing');
    const project = sources.find(({id}) => id === 'wind-test-project');
    expect(forcing?.source).toContain('const WIDTH: u32 = 4u');
    expect(forcing?.source).toContain('const CELL_COUNT: u32 = 8u'); // The captured 4 × 2 grid.
    expect(forcing?.source).toContain(
      '-(columnDifference / columnSpacing + rowDifference / rowSpacing)'
    );
    expect(sources.find(({id}) => id === 'wind-test-prepare')?.source).toContain(
      'elevationValidity'
    );
    expect(project?.source).toContain(
      'getColumnFaceFlux(index) - (neighborPotential.x - centerPotential)'
    );
    const statusNode = nodes.find(({id}) => id === 'wind-test-status');
    expect(
      statusNode?.resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === originalComplete &&
          resource.usage === 'storage-read-write'
      )
    ).toBe(true);
    const residualIndex = nodes.findIndex(({id}) => id === 'wind-test-check-divergence');
    expect(residualIndex).toBeGreaterThan(nodes.findIndex(({id}) => id === 'wind-test-project'));
    expect(residualIndex).toBeLessThan(nodes.indexOf(statusNode!));
    expect(
      nodes.findIndex(({id}) => id === 'wind-test-internal-poisson-diagnostics')
    ).toBeGreaterThan(nodes.findIndex(({id}) => id === 'wind-test-forcing'));
    expect(nodes.at(-1)?.id).toBe('wind-test-publish');
    for (const {id, source, constants} of sources) {
      if (id.startsWith('wind-test-internal-')) continue;
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('eliminates both modes of the anisotropic pure-gradient fixture in binary64', () => {
  const {grid, elevation, velocity, upperSurface} = makeAnisotropicTerrainWindInput();
  const result = solveTerrainWindOnCPU(grid, elevation, velocity, upperSurface);
  for (const field of [result.faceDischargeX, result.faceDischargeY]) {
    field.forEach(discharge => expect(Math.abs(discharge)).toBeLessThan(1e-6));
  }
});

it('recovers the hand-derived constant projected flux from a gradient plus uniform flow', () => {
  const {grid, elevation, depth, velocity, upperSurface} = makeTerrainWindManufacturedInput();
  const result = solveTerrainWindOnCPU(grid, elevation, velocity, upperSurface);
  expect([...result.depth]).toEqual([...depth]);
  result.faceDischargeX.forEach(discharge => expect(discharge).toBeCloseTo(24, 11));
  result.faceDischargeY.forEach(discharge => expect(discharge).toBeCloseTo(-8, 11));
  for (let index = 0; index < depth.length; index++) {
    expect(result.velocity[index * 2]).toBeCloseTo(8 / depth[index], 11);
    expect(result.velocity[index * 2 + 1]).toBeCloseTo(-4 / depth[index], 11);
  }
});

it('preserves a flat-ground uniform flow on a reflected grid with two-column wrapping', () => {
  const result = solveTerrainWindOnCPU(
    {width: 2, height: 4, columnStep: [0, 2], rowStep: [-3, 0]},
    new Float64Array(8).fill(7),
    Float64Array.from({length: 16}, (_, index) => (index % 2 === 0 ? 4 : -2)),
    12
  );
  result.faceDischargeX.forEach(discharge => expect(discharge).toBeCloseTo(-30, 11));
  result.faceDischargeY.forEach(discharge => expect(discharge).toBeCloseTo(-40, 11));
  result.velocity.forEach((value, index) =>
    expect(value).toBeCloseTo(index % 2 === 0 ? 4 : -2, 11)
  );
});
