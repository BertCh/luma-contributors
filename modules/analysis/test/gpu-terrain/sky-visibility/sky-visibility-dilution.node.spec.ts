// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUSkyVisibilityDilution,
  type GPUSkyVisibilityDilutionProps
} from '../../../src/gpu-terrain/sky-visibility/gpu-sky-visibility-dilution';
import {GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS} from '../../../src/gpu-terrain/sky-visibility/sky-visibility-dilution-kernels';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUSkyVisibilityDilutionParameterValues,
  getSkyVisibilitySectorBoundaries
} from '../../../src/gpu-terrain/sky-visibility/sky-visibility-dilution-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  createNullWebGPUDevice,
  createOutputBuffer,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  ANALYTIC_DILUTION,
  ANALYTIC_DIRECTIONS,
  bracketFloat32,
  getHighElevationFrames,
  getPropagatedDirectionFixture,
  HIGH_ELEVATION_DIRECTIONS
} from './sky-visibility-dilution-fixtures';
import {referenceSkyVisibility, type SatelliteDirection} from './sky-visibility-dilution-oracle';

function makeProps(
  graph: GPUCommandGraph,
  grid = makeGPURasterMetadata({width: 3, height: 2}),
  directionCount = 5
) {
  const cellCount = grid.width * grid.height;
  return {
    grid,
    terrain: {
      kind: 'horizon' as const,
      directionCount,
      horizon: createTransientView(graph, 'horizon', 'float32', cellCount * directionCount),
      validity: createTransientView(graph, 'horizon-validity', 'uint32', cellCount)
    },
    satelliteDirections: createTransientView(graph, 'directions', 'float32x2', 4),
    parameters: createTransientView(graph, 'settings', 'float32', 1),
    output: {
      visibleSatelliteCount: createTransientView(graph, 'count', 'uint32', cellCount),
      dilution: createTransientView(graph, 'dilution', 'float32x4', cellCount),
      validity: createTransientView(graph, 'validity', 'uint32', cellCount),
      cellFlags: createTransientView(graph, 'cell-flags', 'uint32', cellCount),
      status: {approximation: createTransientView(graph, 'approximation', 'uint32', 1)}
    }
  } satisfies GPUSkyVisibilityDilutionProps;
}

function makeDEMTerrain(graph: GPUCommandGraph, props: ReturnType<typeof makeProps>) {
  return {
    kind: 'dem',
    directionCount: props.terrain.directionCount,
    horizon: props.terrain.horizon,
    elevation: {
      id: 'dem',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: createTransientView(
          graph,
          'elevation',
          'float32',
          props.grid.width * props.grid.height
        )
      }
    },
    parameters: createTransientView(graph, 'horizon-settings', 'float32', 8),
    maximumRadius: 1
  } satisfies GPUSkyVisibilityDilutionProps['terrain'];
}

it('validates the grid, direction and horizon layout, satellite table and mask binding', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const verify = (changes: Partial<GPUSkyVisibilityDilutionProps>, message: string) =>
      expect(() => new GPUSkyVisibilityDilution({...props, ...changes})).toThrow(
        new RegExp(`^sky-visibility-dilution ${message}`)
      );
    verify({grid: {...props.grid, width: 0}}, 'grid dimensions must be positive integers');
    verify(
      {grid: {...props.grid, affine: [1, 0, 0, 0, NaN, 0]}},
      'grid affine must be six finite values'
    );
    verify(
      {grid: {...props.grid, width: 1_000_000_000}},
      'grid cell count times terrain.directionCount must be at most'
    );
    verify(
      {terrain: {...props.terrain, directionCount: 3}},
      'terrain.directionCount must be an integer in'
    );
    verify(
      {terrain: {...props.terrain, directionCount: 65}},
      'terrain.directionCount must be an integer in'
    );
    verify(
      {
        terrain: {
          ...props.terrain,
          kind: 'unknown'
        } as unknown as GPUSkyVisibilityDilutionProps['terrain']
      },
      'terrain.kind must be horizon or dem'
    );
    verify(
      {terrain: {...props.terrain, horizonFormat: 'wrong' as 'float32'}},
      'terrain.horizonFormat must be float32 or unorm16'
    );
    verify(
      {terrain: {...props.terrain, sectorFrame: 'wrong' as 'compass'}},
      'terrain.sectorFrame must be terrain-grid or compass'
    );
    const reversedGrid = makeGPURasterMetadata({width: 3, height: 2, cellSize: [-1, 1]});
    verify({grid: reversedGrid}, 'terrain.sectorFrame terrain-grid requires grid.affine');
    expect(
      () =>
        new GPUSkyVisibilityDilution({
          ...props,
          grid: reversedGrid,
          terrain: {...props.terrain, sectorFrame: 'compass'}
        })
    ).not.toThrow();
    verify(
      {terrain: {...props.terrain, horizonFormat: 'unorm16'}},
      'terrain.horizon must be packed, uint32-aligned uint32'
    );
    verify({terrain: {...props.terrain, directionCount: 4}}, 'terrain.horizon must have 24 rows');
    verify(
      {
        terrain: {
          ...props.terrain,
          validity: createTransientView(graph, 'short-validity', 'uint32', 5)
        }
      },
      'terrain.validity must have 6 rows'
    );
    verify(
      {
        terrain: {
          ...props.terrain,
          validity: props.parameters as unknown as GraphDataView<'uint32'>
        }
      },
      'terrain.validity must be packed, uint32-aligned uint32'
    );
    verify(
      {satelliteDirections: createTransientView(graph, 'too-many-directions', 'float32x2', 129)},
      'satelliteDirections.length must be an integer in \\[0, 128\\]'
    );
    verify(
      {
        satelliteDirections: createTransientView(
          graph,
          'wrong-directions',
          'uint32x2',
          4
        ) as unknown as GraphDataView<'float32x2'>
      },
      'satelliteDirections must be packed, uint32-aligned float32x2'
    );
    verify(
      {
        parameters: createTransientView(
          graph,
          'wrong-mask',
          'uint32',
          1
        ) as unknown as GraphDataView<'float32'>
      },
      'parameters must be packed, uint32-aligned float32'
    );
    verify(
      {parameters: createTransientView(graph, 'long-mask', 'float32', 2)},
      'parameters must have 1 rows'
    );
    verify(
      {
        terrain: {
          kind: 'dem',
          directionCount: 5,
          horizon: props.terrain.horizon,
          elevation: {
            id: 'dem',
            format: 'float32',
            storage: {kind: 'buffer', values: props.terrain.horizon}
          },
          parameters: createTransientView(graph, 'horizon-settings', 'float32', 8),
          maximumRadius: 0
        }
      },
      'output.*logical byte ranges must not overlap'
    );
    const elevation = createTransientView(graph, 'dem-values', 'float32', 6);
    const dem = {
      kind: 'dem' as const,
      directionCount: 5,
      horizon: props.terrain.horizon,
      elevation: {
        id: 'dem',
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values: elevation}
      },
      parameters: createTransientView(graph, 'valid-horizon-settings', 'float32', 8),
      maximumRadius: 0
    };
    verify({terrain: dem}, 'terrain maximumRadius must be an integer in');
    verify(
      {terrain: {...dem, maximumRadius: 2, parameters: props.parameters}},
      'terrain parameters must contain at least 8 values'
    );
    verify(
      {
        terrain: {...dem, maximumRadius: 2},
        grid: {...props.grid, affine: [0, 1, 0, 1, 0, 0]}
      },
      'terrain.kind dem requires grid.affine to have axis-aligned, east-increasing columns and nonzero rows'
    );
    verify(
      {
        terrain: {
          ...dem,
          maximumRadius: 2,
          elevation: {...dem.elevation, storage: {kind: 'buffer', values: props.parameters}}
        }
      },
      'terrain.elevation dem values must contain exactly one sample per pixel'
    );
    const demContributor = new GPUSkyVisibilityDilution({
      ...props,
      terrain: {...dem, maximumRadius: 2}
    });
    const demNodes = demContributor.getCommandNodes(graph);
    expect(demNodes.length).toBeGreaterThan(2);
    expect(demNodes.length).toBeLessThanOrEqual(demContributor.estimatedCommandNodeCount);
    for (const field of ['scale', 'offset'] as const) {
      verify(
        {terrain: {...dem, maximumRadius: 2, elevation: {...dem.elevation, [field]: 1e100}}},
        `terrain.elevation.${field} must be a finite number`
      );
    }
  } finally {
    device.destroy();
  }
});

it.each([
  ['EPSG:4326', 0.01, 'geographic'],
  ['CRS:84', 0.01, 'geographic'],
  ['EPSG:3857', 1000, 'web-mercator']
] as const)('infers the DEM distance mode for %s and rejects an incompatible mode', (authority, cellSize, mode) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const grid = {
      ...makeGPURasterMetadata({width: 3, height: 2, cellSize}),
      coordinateReferenceSystem: {authority}
    };
    const props = makeProps(graph, grid);
    const terrain = makeDEMTerrain(graph, props);
    const producer = new GPUSkyVisibilityDilution({...props, terrain});
    expect(
      () => new GPUSkyVisibilityDilution({...props, terrain: {...terrain, cellSizeMode: mode}})
    ).not.toThrow();
    expect(
      () => new GPUSkyVisibilityDilution({...props, terrain: {...terrain, cellSizeMode: 'uniform'}})
    ).toThrow(
      `sky-visibility-dilution terrain.cellSizeMode must be ${mode} for grid.coordinateReferenceSystem`
    );
    expect(producer.getCommandNodes(graph).map(node => node.workload?.variant)).toContain(
      `march-fused-${mode}`
    );
  } finally {
    device.destroy();
  }
});

it('requires a compass-aligned CRS for DEM and grid-relative horizons', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    // At 45° east in EPSG:3413 the meridian runs along the projected x axis.
    const grid = {
      ...makeGPURasterMetadata({width: 3, height: 2, origin: [1_000_000, 0]}),
      coordinateReferenceSystem: {authority: 'EPSG:3413'}
    };
    const props = makeProps(graph, grid);
    const dem = makeDEMTerrain(graph, props);
    for (const terrain of [dem, {...dem, cellSizeMode: 'uniform'} as const, props.terrain]) {
      expect(() => new GPUSkyVisibilityDilution({...props, terrain})).toThrow(
        'grid.coordinateReferenceSystem must identify a supported compass-aligned CRS'
      );
    }
    expect(
      () =>
        new GPUSkyVisibilityDilution({
          ...props,
          terrain: {...props.terrain, sectorFrame: 'compass'}
        })
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it.each([
  [524_281, 1],
  [1, 524_281]
])('checks DEM conversion dispatches before reserving graph resources (%i × %i)', (width, height) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph, makeGPURasterMetadata({width, height}), 4);
    const producer = new GPUSkyVisibilityDilution({
      ...props,
      terrain: makeDEMTerrain(graph, props)
    });
    for (let attempt = 0; attempt < 2; attempt++) {
      expect(() => graph.add(producer)).toThrow(
        /sky-visibility-dilution terrain\.elevation.*dispatch/
      );
    }
    // An independently supplied horizon for the same tile still fits the graph's 1D dispatch.
    expect(() => graph.add(new GPUSkyVisibilityDilution(props))).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('accepts disjoint mask and count slices in different passes and rejects overlapping slices', () => {
  const device = createNullWebGPUDevice();
  const shared = createOutputBuffer(device, 70);
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const parameters = importGraphBuffer(graph, 'aliased-storage', shared, 'float32', 1);
    const countAt = (byteOffset: number) =>
      graph.createDataView(parameters.buffer, {format: 'uint32', length: 6, byteOffset});
    const accepted = new GPUSkyVisibilityDilution({
      ...props,
      parameters,
      output: {...props.output, visibleSatelliteCount: countAt(256)}
    });
    graph.add(accepted);
    expect(
      () =>
        new GPUSkyVisibilityDilution({
          ...props,
          parameters,
          output: {...props.output, visibleSatelliteCount: countAt(0)}
        })
    ).toThrow(/^sky-visibility-dilution output.*logical byte ranges must not overlap/);
  } finally {
    shared.destroy();
    device.destroy();
  }
});

it('refuses incorrect output layouts, unsupported status words, and writable aliases', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const correctFormat = {
      visibleSatelliteCount: 'uint32',
      dilution: 'float32x4',
      validity: 'uint32',
      cellFlags: 'uint32'
    } as const;
    const verify = (output: GPUSkyVisibilityDilutionProps['output'], message: string) =>
      expect(() => new GPUSkyVisibilityDilution({...props, output})).toThrow(
        new RegExp(`^sky-visibility-dilution ${message}`)
      );
    for (const field of ['visibleSatelliteCount', 'dilution', 'validity', 'cellFlags'] as const) {
      verify(
        {
          ...props.output,
          [field]: createTransientView(graph, `short-${field}`, correctFormat[field], 5)
        },
        `output.${field} must have 6 rows`
      );
      verify(
        {...props.output, [field]: createTransientView(graph, `wrong-${field}`, 'float32', 6)},
        `output.${field} must be packed, uint32-aligned ${correctFormat[field]}`
      );
    }
    verify(
      {...props.output, status: {approximation: props.output.validity}},
      'output.status.approximation must have 1 rows'
    );
    verify(
      {
        ...props.output,
        status: {approximation: props.parameters as unknown as GraphDataView<'uint32'>}
      },
      'output.status.approximation must be packed, uint32-aligned uint32'
    );
    verify(
      {
        ...props.output,
        status: {
          approximation: props.output.status.approximation,
          complete: props.output.status.approximation
        } as typeof props.output.status
      },
      'output.status.complete is unsupported; only approximation is writable'
    );
    verify(
      {...props.output, validity: props.output.cellFlags},
      'output.*logical byte ranges must not overlap'
    );
    verify(
      {...props.output, validity: props.terrain.validity},
      'output.*logical byte ranges must not overlap'
    );
  } finally {
    device.destroy();
  }
});

it('packs the mask into a caller target and rejects invalid angles and short targets', () => {
  const target = new Float32Array([0, 99]);
  expect(getGPUSkyVisibilityDilutionParameterValues({elevationMaskDegrees: 12.25}, target)).toBe(
    target
  );
  expect(Array.from(target)).toEqual([12.25, 99]);
  for (const elevationMaskDegrees of [-0.01, 90.01, Infinity, NaN]) {
    expect(() => getGPUSkyVisibilityDilutionParameterValues({elevationMaskDegrees})).toThrow(
      'getGPUSkyVisibilityDilutionParameterValues elevationMaskDegrees must be finite and in [0, 90]'
    );
  }
  expect(() =>
    getGPUSkyVisibilityDilutionParameterValues({elevationMaskDegrees: 90}, new Float32Array(0))
  ).toThrow('getGPUSkyVisibilityDilutionParameterValues target must hold 1 values');
});

it('captures nested bindings and emits bounded, parsable kernels for a valid, empty and maximum table', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const contributor = new GPUSkyVisibilityDilution(props);
    props.terrain.directionCount = 40;
    props.output.dilution = createTransientView(graph, 'mutated-output', 'float32x4', 1);
    props.output.status.approximation = props.output.validity;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(2);
    expect(contributor.estimatedCommandNodeCount).toBe(nodes.length);
    const [, measurement] = getGPUCommandNodeKernelSources(nodes);
    expect(measurement.constants['DIRECTION_COUNT']).toBe(5);
    expect(measurement.source).toContain('2.0 * geometric');
    expect(measurement.source).toContain('satellite < 128u');
    expect(measurement.source).toContain('if (satellite >= SATELLITE_COUNT) { break; }');
    expect(new WgslReflect(measurement.source).storage).toHaveLength(8);
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'sky-visibility-dilution views must belong to the target graph'
    );
    for (const count of [0, 128]) {
      const otherGraph = new GPUCommandGraph(device);
      const base = makeProps(otherGraph);
      const packed = new GPUSkyVisibilityDilution({
        ...base,
        satelliteDirections: createTransientView(
          otherGraph,
          'other-directions',
          'float32x2',
          count
        ),
        terrain: {
          ...base.terrain,
          horizonFormat: 'unorm16',
          horizon: createTransientView(otherGraph, 'packed-horizon', 'uint32', 15)
        }
      });
      const sources = getGPUCommandNodeKernelSources(packed.getCommandNodes(otherGraph));
      expect(sources).toHaveLength(2);
      expect(sources[1].constants['SATELLITE_COUNT']).toBe(count);
      expect(sources[1].source).toContain('0xffffu');
      for (const kernel of sources) expect(() => new WgslReflect(kernel.source)).not.toThrow();
      expect(new WgslReflect(sources[0].source).storage).toHaveLength(count === 0 ? 2 : 3);
    }
  } finally {
    device.destroy();
  }
});

it('brackets every sector threshold in the uploaded float32 domain', () => {
  for (let directionCount = 4; directionCount <= 64; directionCount++) {
    const thresholds = getSkyVisibilitySectorBoundaries(directionCount);
    for (const [sector, cutoff] of thresholds.entries()) {
      const exact = (180 + 360 * sector) / directionCount;
      const [below, atOrAbove] = bracketFloat32(exact);
      expect(cutoff).toBe(atOrAbove);
      expect(below * directionCount).toBeLessThan(180 + 360 * sector);
      expect(cutoff * directionCount).toBeGreaterThanOrEqual(180 + 360 * sector);
    }
  }
  expect(getSkyVisibilitySectorBoundaries(7)[0]).toBe(25.71428680419922);
  expect(getSkyVisibilitySectorBoundaries(4)[0]).toBe(45);
});

it('checks the accepted high-elevation geometry against the repeated-row analytic scaling', () => {
  const baseline = referenceSkyVisibility(HIGH_ELEVATION_DIRECTIONS, 0);
  expect(baseline.reason).toBe('available');
  for (const directions of getHighElevationFrames()) {
    const reference = referenceSkyVisibility(directions, 0);
    expect(reference.reason).toBe('available');
    expect(reference.visibleCount).toBe(128);
    for (const [channel, value] of reference.dilution!.entries()) {
      expect(value * Math.sqrt(32)).toBeCloseTo(baseline.dilution![channel], 9);
    }
  }
});

it('executes the sector, packed-code and conditioned DOP kernels on small conformance cases', () => {
  const device = createNullWebGPUDevice();
  try {
    const run = (
      directions: readonly SatelliteDirection[],
      stored: Float32Array | Uint32Array,
      directionCount: number
    ) => {
      const graph = new GPUCommandGraph(device);
      const base = makeProps(graph);
      const packed = stored instanceof Uint32Array;
      const horizon = createTransientView(
        graph,
        'input-horizon',
        packed ? 'uint32' : 'float32',
        stored.length
      );
      const satelliteDirections = createTransientView(
        graph,
        'input-directions',
        'float32x2',
        directions.length
      );
      const producer = new GPUSkyVisibilityDilution({
        ...base,
        satelliteDirections,
        terrain: {
          ...base.terrain,
          horizon,
          directionCount,
          horizonFormat: packed ? 'unorm16' : 'float32'
        }
      });
      const memory = createCPUGraphMemory();
      memory.write(horizon, stored);
      memory.write(base.terrain.validity, new Uint32Array(6).fill(1));
      memory.write(satelliteDirections, Float32Array.from(directions.flat()));
      executeCommandNodesOnCPU(producer.getCommandNodes(graph), memory);
      return {
        count: memory.readUint32(base.output.visibleSatelliteCount)[0],
        validity: memory.readUint32(base.output.validity)[0],
        flags: memory.readUint32(base.output.cellFlags)[0],
        dilution: memory.readFloat32(base.output.dilution, 4)
      };
    };
    const [beforeBoundary, afterBoundary] = bracketFloat32(180 / 7);
    const sectors = new Float32Array(42);
    sectors[1] = 60;
    expect(run([[beforeBoundary, 30]], sectors, 7).count).toBe(1);
    expect(run([[afterBoundary, 30]], sectors, 7).count).toBe(0);

    const codes = new Uint32Array(12).fill(0x80008000);
    codes[0] = 0x80008001;
    const [below, above] = bracketFloat32(180 / 65534);
    expect(run([[0, 0.00274658203125]], codes, 4).count).toBe(0);
    expect(run([[0, below]], codes, 4).count).toBe(0);
    expect(run([[0, above]], codes, 4).count).toBe(1);

    for (const [elevation, referenceReason, accepted] of [
      [44.83719253540039, 'singular', false], // Float64 condition bound 10,000.06194.
      [Math.fround(44.85), 'available', false], // Just below 10,000, inside the float32 guard.
      [45.5, 'available', true] // Away from the guard, still a relatively ill-conditioned sky.
    ] as const) {
      const directions: readonly SatelliteDirection[] = [
        [244, 42],
        [58, 0],
        [241, elevation],
        [56, 3]
      ];
      for (const permutation of [
        directions,
        [directions[0], directions[1], directions[3], directions[2]],
        [...directions].reverse()
      ]) {
        const reference = referenceSkyVisibility(permutation, 0);
        expect(reference.reason).toBe(referenceReason);
        const result = run(permutation, new Float32Array(24), 4);
        expect(result.count).toBe(reference.visibleCount);
        expect(result.validity).toBe(Number(accepted));
        expect(result.flags).toBe(
          accepted ? 0 : GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS.SINGULAR_GEOMETRY
        );
        if (accepted) {
          for (const [channel, value] of result.dilution.entries()) {
            expect(Math.abs(value / reference.dilution![channel] - 1)).toBeLessThan(1e-3);
          }
        } else {
          expect(result.dilution.every(Number.isNaN)).toBe(true);
        }
      }
    }

    for (const directions of getHighElevationFrames()) {
      const reference = referenceSkyVisibility(directions, 0);
      const result = run(directions, new Float32Array(24), 4);
      expect(result.count).toBe(128);
      expect(result.validity).toBe(1);
      for (const [channel, value] of result.dilution.entries()) {
        expect(Math.abs(value - reference.dilution![channel])).toBeLessThan(
          2e-5 + 2e-5 * Math.abs(reference.dilution![channel])
        );
      }
    }
  } finally {
    device.destroy();
  }
});

it('matches the four-satellite analytic DOP and retains an exact visibility count for singular geometry', () => {
  const expected = referenceSkyVisibility(ANALYTIC_DIRECTIONS, 30);
  expect(expected.reason).toBe('available');
  expect(expected.visibleCount).toBe(4);
  expect(expected.dilution).not.toBeNull();
  expected.dilution!.forEach((value, channel) => {
    expect(Number.isFinite(value)).toBe(true);
    expect(value).toBeCloseTo(ANALYTIC_DILUTION[channel], 12);
  });
  expect(referenceSkyVisibility(ANALYTIC_DIRECTIONS, 30, new Float64Array(5))).toEqual(expected);
  expect(referenceSkyVisibility(ANALYTIC_DIRECTIONS, 30.01)).toEqual({
    visibleCount: 1,
    dilution: null,
    reason: 'insufficient'
  });
  const ring = [0, 90, 180, 270].map(azimuth => [azimuth, 30] as const);
  const repeated = Array.from({length: 4}, () => [123, 42] as const);
  for (const directions of [ring, [...ring.slice(0, 3), [270, 30.01]] as const, repeated]) {
    expect(referenceSkyVisibility(directions, 0)).toEqual({
      visibleCount: 4,
      dilution: null,
      reason: 'singular'
    });
  }
});

it('checks circular nearest-sector selection, ties and propagation fixture provenance numerically', () => {
  const horizon = [45, 30, 30, 30, 30];
  const directions: SatelliteDirection[] = [
    [359, 30],
    [36, 30],
    [324, 30],
    [360, 30]
  ];
  expect(referenceSkyVisibility(directions, 0, horizon)).toEqual({
    visibleCount: 1,
    dilution: null,
    reason: 'insufficient'
  });
  expect(referenceSkyVisibility(directions, 0, [NaN, 30, 30, 30, 30]).reason).toBe('incomplete');
  const [azimuth, elevation] = getPropagatedDirectionFixture();
  expect(azimuth).toBeCloseTo(139.353534, 5);
  expect(elevation).toBeCloseTo(39.73701, 5);
});
