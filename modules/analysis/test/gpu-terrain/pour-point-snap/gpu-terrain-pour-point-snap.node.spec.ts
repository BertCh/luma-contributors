// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUTerrainPourPointSnap,
  type GPUTerrainPourPointSnapProps
} from '../../../src/gpu-terrain/hydrology/pour-point-snap/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createShearedPourPointSnapCase,
  enumeratePourPointSnaps,
  POUR_POINT_SNAP_BOUNDARY_CASES
} from './pour-point-snap-oracle';

function createFixture(outletCount = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `fixture-${nextView++}`, format, length);
  const props: GPUTerrainPourPointSnapProps = {
    grid: {width: 80, height: 80, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    searchDistance: 1,
    accumulation: {
      id: 'accumulation',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', 6400)},
      validity: view('uint32', 6400)
    },
    accumulationConverged: view('uint32', 1),
    pourPoints: view('uint32', outletCount),
    pourPointIds: view('uint32', outletCount),
    output: {
      pourPoints: view('uint32', outletCount),
      pourPointIds: view('uint32', outletCount),
      distance: view('float32', outletCount),
      validity: view('uint32', outletCount),
      status: {unresolvedCount: view('uint32', 1)}
    }
  };
  return {device, graph, props, view};
}

type InvalidCase = [message: RegExp, change: (fixture: ReturnType<typeof createFixture>) => void];

const INVALID_CASES: InvalidCase[] = [
  [
    /cellSizeMode must be uniform/,
    ({props}) => {
      props.cellSizeMode = 'geographic';
    }
  ],
  [
    /grid\.coordinateReferenceSystem must identify planar linear coordinates/,
    ({props}) => {
      props.grid.coordinateReferenceSystem = {authority: 'EPSG:4326'};
      props.grid.affine = [0.01, 0, 0, 0, -0.01, 60];
    }
  ],
  [
    /grid\.coordinateReferenceSystem must identify planar linear coordinates/,
    ({props}) => {
      props.grid.coordinateReferenceSystem = {
        wellKnownText:
          'GEOGCS["Local geographic CRS",DATUM["Local datum",SPHEROID["Sphere",6371000,0]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]'
      };
    }
  ],
  [
    /grid\.coordinateReferenceSystem must identify planar linear coordinates/,
    ({props}) => {
      props.grid.coordinateReferenceSystem = {
        projectionJson: {
          type: 'GeographicCRS',
          coordinate_system: {subtype: 'ellipsoidal', axis: [{unit: 'degree'}, {unit: 'degree'}]}
        }
      };
    }
  ],
  [
    /grid dimensions must be positive integers/,
    ({props}) => {
      props.grid.width = 0;
    }
  ],
  [
    /grid cell count.*must be at most/,
    ({props}) => {
      props.grid.width = 2 ** 32;
    }
  ],
  [
    /grid affine must be six finite values/,
    ({props}) => {
      props.grid.affine = [1, 0, Infinity, 0, -1, 0];
    }
  ],
  [
    /grid\.affine largest linear coefficient magnitude must be in/,
    ({props}) => {
      props.grid.affine = [0, 0, 0, 0, 0, 0];
    }
  ],
  [
    /grid\.affine normalized determinant magnitude must be at least/,
    ({props}) => {
      props.grid.affine = [1, 2, 0, 2, 4, 0];
    }
  ],
  [
    /searchDistance must be a finite number in/,
    ({props}) => {
      props.searchDistance = -1;
    }
  ],
  [
    /searchDistance must be a finite number in/,
    ({props}) => {
      props.searchDistance = Infinity;
    }
  ],
  [
    /searchDistance column radius in pixels must be at most 32/,
    ({props}) => {
      props.searchDistance = 33;
    }
  ],
  [
    /searchDistance row radius in pixels must be at most 32/,
    ({props}) => {
      props.searchDistance = 33;
      props.grid.affine = [2, 0, 0, 0, -1, 0];
    }
  ],
  [
    /accumulation must be a buffer-backed float32 raster band/,
    ({props}) => {
      Object.assign(props.accumulation, {storage: {kind: 'texture'}});
    }
  ],
  [
    /accumulation\.scale must be a finite number/,
    ({props}) => {
      props.accumulation.scale = Infinity;
    }
  ],
  [
    /accumulation\.offset must be a finite number/,
    ({props}) => {
      props.accumulation.offset = NaN;
    }
  ],
  [
    /accumulation\.noDataValue must be a number/,
    ({props}) => {
      Object.assign(props.accumulation, {noDataValue: 'missing'});
    }
  ],
  [
    /accumulation\.noDataValue must be a finite number/,
    ({props}) => {
      props.accumulation.noDataValue = Number.MAX_VALUE;
    }
  ],
  [
    /accumulation\.noDataValue must be a finite number/,
    ({props}) => {
      props.accumulation.noDataValue = Infinity;
    }
  ],
  [
    /accumulation\.noDataValue must be a finite number/,
    ({props}) => {
      props.accumulation.noDataValue = -Infinity;
    }
  ],
  [
    /accumulation\.storage\.values must have 6400 rows/,
    ({props, view}) => {
      props.accumulation.storage.values = view('float32', 6399);
    }
  ],
  [
    /accumulation\.storage\.values must be packed.*float32/,
    ({props, view}) => {
      Object.assign(props.accumulation.storage, {values: view('uint32', 6400)});
    }
  ],
  [
    /accumulation\.validity must have 6400 rows/,
    ({props, view}) => {
      props.accumulation.validity = view('uint32', 6399);
    }
  ],
  [
    /accumulationConverged must have 1 rows/,
    ({props, view}) => {
      props.accumulationConverged = view('uint32', 2);
    }
  ],
  [
    /pourPoints must be packed.*uint32/,
    ({props, view}) => {
      Object.assign(props, {pourPoints: view('float32', 2)});
    }
  ],
  [
    /pourPointIds must have 2 rows/,
    ({props, view}) => {
      props.pourPointIds = view('uint32', 1);
    }
  ],
  [
    /output\.pourPoints must have 2 rows/,
    ({props, view}) => {
      props.output.pourPoints = view('uint32', 1);
    }
  ],
  [
    /output\.pourPointIds must have 2 rows/,
    ({props, view}) => {
      props.output.pourPointIds = view('uint32', 1);
    }
  ],
  [
    /output\.distance must have 2 rows/,
    ({props, view}) => {
      props.output.distance = view('float32', 1);
    }
  ],
  [
    /output\.distance must be packed.*float32/,
    ({props, view}) => {
      Object.assign(props.output, {distance: view('uint32', 2)});
    }
  ],
  [
    /output\.validity must have 2 rows/,
    ({props, view}) => {
      props.output.validity = view('uint32', 1);
    }
  ],
  [
    /output\.status must provide the unresolvedCount/,
    ({props}) => {
      Object.assign(props.output, {status: undefined});
    }
  ],
  [
    /output\.status\.unresolvedCount must be a packed uint32 view/,
    ({props}) => {
      Object.assign(props.output.status, {unresolvedCount: undefined});
    }
  ],
  [
    /output\.status\.unresolvedCount must have 1 rows/,
    ({props, view}) => {
      props.output.status.unresolvedCount = view('uint32', 2);
    }
  ],
  [
    /output\.status\.complete is unsupported/,
    ({props, view}) => {
      Object.assign(props.output.status, {complete: view('uint32', 1)});
    }
  ],
  [
    /outputs must not share buffers with inputs: output\.pourPoints conflicts with pourPoints/,
    ({props}) => {
      props.output.pourPoints = props.pourPoints;
    }
  ],
  [
    /output\.pourPoints.*output\.validity.*aligned binding byte ranges must not overlap/,
    ({props}) => {
      props.output.validity = props.output.pourPoints;
    }
  ]
];

it.each(INVALID_CASES)('rejects malformed construction with %s', (message, change) => {
  const fixture = createFixture();
  try {
    change(fixture);
    expect(() => new GPUTerrainPourPointSnap(fixture.props)).toThrowError(
      new RegExp(`^terrain-pour-point-snap ${message.source}`)
    );
  } finally {
    fixture.device.destroy();
  }
});

it('captures nested bindings and geometry and emits a bounded search plus status sum', () => {
  const {device, graph, props, view} = createFixture(257);
  try {
    recordWGSLKernelNodes(graph);
    const originalAccumulation = props.accumulation.storage.values;
    const originalStatus = props.output.status.unresolvedCount;
    const snapper = new GPUTerrainPourPointSnap(props);
    props.grid.width = 40;
    props.grid.affine = [2, 0, 0, 0, -2, 0];
    props.searchDistance = 0;
    props.accumulation.storage.values = view('float32', 3200);
    props.accumulation.validity = undefined;
    props.output.status.unresolvedCount = view('uint32', 1);
    const nodes = snapper.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(snapper.estimatedCommandNodeCount);
    expect(nodes.map(node => node.id)).toContain('terrain-pour-point-snap-reduce-validity-level-1');
    const snap = getWGSLKernelNodeRecord(graph, 'terrain-pour-point-snap-snap');
    expect(snap?.constants).toMatchObject({WIDTH: 80, HEIGHT: 80, OFFSET_COUNT: 5});
    expect(snap?.bindings).toHaveLength(8);
    expect(snap?.bindings.find(binding => binding.name === 'sourceAccumulation')?.view).toBe(
      originalAccumulation
    );
    expect(snap?.source).toContain('const MAXIMUM_OFFSET_COUNT: u32 = 4225u;');
    expect(snap?.bindings.find(binding => binding.name === 'parameters')?.view.length).toBe(15);
    expect(snap?.body).toContain('bestDistanceBits = parameters[word + 1u]');
    const status = getWGSLKernelNodeRecord(
      graph,
      'terrain-pour-point-snap-publish-unresolved-count'
    );
    expect(status?.bindings.find(binding => binding.name === 'unresolvedCount')?.view).toBe(
      originalStatus
    );
  } finally {
    device.destroy();
  }
});

it('declares only the status writer for an empty outlet slice at the end of a buffer', () => {
  const {device, graph, props, view} = createFixture(0);
  try {
    const backing = view('uint32', 1);
    props.pourPoints = graph.createDataView(backing.buffer, {
      format: 'uint32',
      length: 0,
      byteOffset: backing.rowByteLength
    });
    const snapper = new GPUTerrainPourPointSnap(props);
    expect(snapper.getCommandNodes(graph).map(node => node.id)).toEqual([
      'terrain-pour-point-snap-publish-unresolved-count'
    ]);
    expect(snapper.estimatedCommandNodeCount).toBe(1);
  } finally {
    device.destroy();
  }
});

it('rejects an empty snap status that aliases a nonempty input', () => {
  const {device, graph, props, view} = createFixture(0);
  try {
    const validity = view('uint32', 6400);
    const convergence = view('uint32', 1);
    props.accumulation.validity = validity;
    props.accumulationConverged = convergence;
    for (const [name, input] of [
      ['accumulation.storage.values', props.accumulation.storage.values],
      ['accumulation.validity', validity],
      ['accumulationConverged', convergence]
    ] as const) {
      props.output.status.unresolvedCount = graph.createDataView(input.buffer, {
        format: 'uint32',
        length: 1
      });
      expect(() => new GPUTerrainPourPointSnap(props)).toThrowError(
        `terrain-pour-point-snap outputs must not share buffers with inputs: output.status.unresolvedCount conflicts with ${name}`
      );
    }
  } finally {
    device.destroy();
  }
});

it.each(POUR_POINT_SNAP_BOUNDARY_CASES)('exhaustive enumeration $name', ({
  input,
  winner,
  distance,
  unresolvedCount
}) => {
  const result = enumeratePourPointSnaps(input);
  expect(result.pourPoints).toEqual([winner]);
  expect(result.distance).toEqual([distance]);
  expect(result.unresolvedCount).toBe(unresolvedCount);
});

it('enumerates the sheared fixture by accumulation, distance and cell index', () => {
  const input = createShearedPourPointSnapCase();
  const result = enumeratePourPointSnaps(input);
  expect(result.pourPoints).toEqual([
    10, 10, 10, 0xffffffff, 33, 0xffffffff, 0xffffffff, 0xffffffff
  ]);
  expect(result.pourPointIds).toEqual([901, 17, 44, 7, 1234, 77, 0, 0xffffffff]);
  expect(result.validity).toEqual([1, 1, 1, 0, 1, 0, 0, 0]);
  expect(result.distance).toEqual([Math.SQRT2, Math.SQRT2, Math.SQRT2, NaN, 0, NaN, NaN, NaN]);
  expect(result.unresolvedCount).toBe(4);
  const zeroRadius = enumeratePourPointSnaps({...input, searchDistance: 0});
  expect(zeroRadius.pourPoints).toEqual([
    16, 16, 0xffffffff, 0xffffffff, 33, 0xffffffff, 0xffffffff, 0xffffffff
  ]);
  expect(zeroRadius.unresolvedCount).toBe(5);
});
