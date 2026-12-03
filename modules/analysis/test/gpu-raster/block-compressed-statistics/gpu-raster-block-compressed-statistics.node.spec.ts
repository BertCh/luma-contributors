// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  GPUGraph,
  GPUGraphCompiler,
  GPUUploadOperation,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import {
  getGPURasterBlockCompressedStatisticsParameterValues,
  GPURasterBlockCompressedStatistics,
  GPURasterBlockCompressedStatisticsOperation,
  type GPURasterBlockCompressedBilinearProps,
  type GPURasterBlockCompressedBilinearOperationProps,
  type GPURasterBlockCompressedFocalProps,
  type GPURasterBlockCompressedStatisticsProps,
  type GPURasterBlockCompressedZonalProps
} from '../../../src/raster-analysis/block-compressed-statistics/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  decodeDenseRaster,
  getDenseBilinearSamples,
  getDenseFocalStatistics,
  getDenseZonalStatistics,
  getWorldPositions
} from './block-compressed-statistics-oracle';

const GRID: GPURasterMetadata = {
  width: 5,
  height: 2,
  affine: [2, 1, 100, 0, -2, 200],
  pixelInterpretation: 'area'
};

it('derives statistics and bilinear NoData behavior from hand-packed neighboring blocks', () => {
  // [-2, 0, 12, 2; 4, 6, 8, 10] in the first block, [30; NoData] in the partial block.
  const words = [
    0xc0000000,
    0x41400000,
    0o76543120,
    0,
    0x41a00000,
    0x41f00000,
    (7 << 12) | 1,
    0x10000
  ];
  const raster = decodeDenseRaster(GRID, words, [1, 3]);
  expect(raster.values).toEqual([-2, 0, 12, 2, 30, 4, 6, 8, 10, NaN]);
  const empty = {
    minimum: NaN,
    maximum: NaN,
    mean: NaN,
    maximumError: NaN,
    validCount: 0,
    validity: 0
  };
  const firstZone = {
    minimum: 0,
    maximum: 30,
    mean: 10,
    maximumError: 3,
    validCount: 3,
    validity: 1
  };
  const secondZone = {
    minimum: -2,
    maximum: 10,
    mean: 4,
    maximumError: 1,
    validCount: 2,
    validity: 1
  };
  const offsets = Uint32Array.of(0, 5, 7, 7, 2, 9);
  const cells = Uint32Array.of(4, 1, 1, 9, 0xffffffff, 8, 0);
  expect(getDenseZonalStatistics(raster, offsets, cells)).toEqual([
    firstZone,
    secondZone,
    empty,
    empty,
    empty
  ]);
  const focal = getDenseFocalStatistics(raster, 1);
  expect(focal[0]).toEqual({
    minimum: -2,
    maximum: 6,
    mean: 2,
    maximumError: 1,
    validCount: 4,
    validity: 1
  });
  expect(focal[4]).toEqual({
    minimum: 2,
    maximum: 30,
    mean: 14,
    maximumError: 3,
    validCount: 3,
    validity: 1
  });
  expect(focal[9]).toEqual(focal[4]);
  expect(getDenseFocalStatistics(raster, 0)[9]).toEqual(empty);
  const positions = getWorldPositions(GRID, [
    [3.5, 0],
    [3.5, 0.5],
    [3, 0.5],
    [4, 0],
    [4.25, 0],
    [4.625, 0]
  ]);
  expect(getDenseBilinearSamples(raster, positions)).toEqual([
    {values: 16, maximumError: 3, validity: 1},
    {values: NaN, maximumError: NaN, validity: 0},
    {values: 6, maximumError: 1, validity: 1},
    {values: 30, maximumError: 3, validity: 1},
    {values: 30, maximumError: 3, validity: 1},
    {values: NaN, maximumError: NaN, validity: 0}
  ]);
});

function makeConstructionFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let next = 0;
  const view = <Format extends 'float32' | 'uint32' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${next++}`, format, length);
  const summary = (length: number) => ({
    minimum: view('float32', length),
    maximum: view('float32', length),
    mean: view('float32', length),
    maximumError: view('float32', length),
    validCount: view('uint32', length),
    validity: view('uint32', length),
    status: {approximation: view('uint32', 1)}
  });
  const common = {grid: GRID, compressed: view('uint32', 8), maximumError: view('float32', 2)};
  const focal: GPURasterBlockCompressedFocalProps = {
    ...common,
    id: 'focal-check',
    mode: 'focal',
    radius: 1,
    output: summary(10)
  };
  const zonal: GPURasterBlockCompressedZonalProps = {
    ...common,
    id: 'zonal-check',
    mode: 'zonal',
    zoneOffsets: view('uint32', 3),
    cellIndices: view('uint32', 117),
    output: summary(2)
  };
  const bilinear: GPURasterBlockCompressedBilinearProps = {
    ...common,
    id: 'bilinear-check',
    mode: 'bilinear',
    positions: view('float32x2', 2),
    output: {
      values: view('float32', 2),
      maximumError: view('float32', 2),
      validity: view('uint32', 2)
    }
  };
  return {device, graph, view, focal, zonal, bilinear};
}

it('refuses invalid layouts, limits and writable aliases at construction with named messages', () => {
  const {device, view, focal, zonal, bilinear} = makeConstructionFixture();
  const refuse = (props: GPURasterBlockCompressedStatisticsProps, message: string) => {
    expect(() => new GPURasterBlockCompressedStatistics(props)).toThrow(`${props.id} ${message}`);
  };
  try {
    refuse(
      {...focal, mode: 'unknown'} as unknown as GPURasterBlockCompressedStatisticsProps,
      'mode must be zonal, focal or bilinear'
    );
    refuse({...focal, grid: {...GRID, width: 0}}, 'grid.width must be an integer in [1,');
    refuse({...focal, grid: {...GRID, height: 0}}, 'grid.height must be an integer in [1,');
    refuse(
      {...focal, grid: {...GRID, width: 65536, height: 65536}},
      'grid cell count must be at most 1073741823'
    );
    refuse(
      {...focal, grid: {...GRID, affine: [2, 1, Infinity, 0, -2, 200]}},
      'grid.affine must contain six finite numbers'
    );
    refuse(
      {...focal, grid: {...GRID, pixelInterpretation: 'unknown'} as unknown as GPURasterMetadata},
      'grid.pixelInterpretation must be area or point'
    );
    refuse(
      {...focal, compressed: view('uint32', 7)},
      'compressed length must be an integer in [8,'
    );
    refuse(
      {...focal, maximumError: view('float32', 1)},
      'maximumError length must be an integer in [2,'
    );
    refuse({...focal, radius: 9}, 'radius must be an integer in [0, 8]');
    refuse(
      {...focal, output: {...focal.output, maximum: view('float32', 9)}},
      'output.maximum length must be an integer in [10,'
    );
    refuse(
      {
        ...focal,
        output: {
          ...focal.output,
          validCount: view('float32', 10) as unknown as GraphDataView<'uint32'>
        }
      },
      'output.validCount must be packed, uint32-aligned uint32 GPU data'
    );
    refuse(
      {...focal, output: {...focal.output, mean: focal.output.maximum}},
      'output.maximum chunk 0 and output.mean chunk 0 aligned binding byte ranges must not overlap'
    );
    refuse(
      {...focal, maximumError: focal.output.mean},
      'outputs must not share buffers with inputs: output.mean conflicts with maximumError'
    );
    refuse(
      {...focal, output: {...focal.output, status: {approximation: view('uint32', 2)}}},
      'output.status.approximation must have 1 rows'
    );
    const status = {...focal.output.status, complete: view('uint32', 1)};
    refuse(
      {...focal, output: {...focal.output, status}},
      'output.status.complete has no writer; supported fields: approximation'
    );
    refuse(
      {...zonal, zoneOffsets: view('uint32', 1)},
      'zoneOffsets length must be an integer in [2,'
    );
    refuse(
      {...zonal, cellIndices: view('uint32', 0x1000001)},
      'cellIndices length must be an integer in [0, 16777216]'
    );
    refuse(
      {...bilinear, positions: view('float32x2', 0)},
      'positions length must be an integer in [1,'
    );
    refuse(
      {...bilinear, positions: view('float32', 2) as unknown as GraphDataView<'float32x2'>},
      'positions must be packed, uint32-aligned float32x2 GPU data'
    );
    refuse({...bilinear, parameters: view('float32', 7)}, 'parameters must have 8 rows');
    refuse(
      {...bilinear, spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      'spatialContext does not support longitude-latitude coordinates'
    );
    refuse(
      {...bilinear, grid: {...GRID, affine: [2, 4, 100, 1, 2, 200]}},
      'grid.affine must be invertible'
    );
  } finally {
    device.destroy();
  }
});

it('packs the affine and snapshots validated shapes and port maps before declaring nodes', () => {
  const {device, graph, view, focal, zonal, bilinear} = makeConstructionFixture();
  try {
    expect(Array.from(getGPURasterBlockCompressedStatisticsParameterValues(GRID))).toEqual([
      100, 200, 2, 1, 0, -2, -4, 0
    ]);
    const focalContributor = new GPURasterBlockCompressedStatistics(focal);
    const zonalContributor = new GPURasterBlockCompressedStatistics(zonal);
    const bilinearContributor = new GPURasterBlockCompressedStatistics(bilinear);
    const originalMinimum = focal.output.minimum;
    focal.radius = 42;
    focal.output.minimum = view('float32', 1);
    zonal.cellIndices = view('uint32', 1);
    bilinear.positions = view('float32x2', 1);
    const focalNodes = focalContributor.getCommandNodes(graph);
    const zoneNodes = zonalContributor.getCommandNodes(graph);
    const bilinearNodes = bilinearContributor.getCommandNodes(graph);
    expect(focalNodes).toHaveLength(focalContributor.estimatedCommandNodeCount);
    expect(
      focalNodes[0].resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === originalMinimum &&
          resource.usage === 'storage-read-write'
      )
    ).toBe(true);
    expect(
      focalNodes[0].resources?.some(
        resource => 'buffer' in resource && resource.buffer === focal.output.minimum
      )
    ).toBe(false);
    expect(zoneNodes).toHaveLength(zonalContributor.estimatedCommandNodeCount);
    expect(bilinearNodes).toHaveLength(bilinearContributor.estimatedCommandNodeCount);
    expect(zoneNodes.map(node => node.id)).toEqual([
      'zonal-check-leaves',
      'zonal-check-level-1',
      'zonal-check-level-2',
      'zonal-check-ranges',
      'zonal-check-outputs',
      'zonal-check-approximation'
    ]);
    const [focalKernel] = getGPUCommandNodeKernelSources(focalNodes);
    expect(focalKernel.constants).toMatchObject({RADIUS: 1, INVOCATION_COUNT: 10});
    expect(focalKernel.source).toContain('sampleRasterBlockCodec');
    expect(getStorageBindingCount(focalKernel.source)).toBe(8);
    const zoneKernels = getGPUCommandNodeKernelSources(zoneNodes);
    expect(zoneKernels[2].constants).toMatchObject({CHILD_OFFSET: 7, PARENT_OFFSET: 10});
    expect(zoneKernels[3].source).toContain('summarizeMembershipEdge');
    expect(zoneKernels[3].constants).toMatchObject({MEMBERSHIP_COUNT: 117, LEAF_COUNT: 7});
    const [bilinearKernel] = getGPUCommandNodeKernelSources(bilinearNodes);
    expect(bilinearKernel.constants).toMatchObject({PIXEL_CENTER_SHIFT: 0.5, INVOCATION_COUNT: 2});
    expect(bilinearKernel.source).toContain('if (fraction.y == 0.0) { return first; }');
  } finally {
    device.destroy();
  }
});

it('rejects a raster and planar query frame with conflicting CRS identities', () => {
  const {device, bilinear} = makeConstructionFixture();
  const spatialContext: GPUSpatialContext = {
    coordinateSpace: 'planar',
    metric: 'native',
    frame: {id: 'query-utm-zone', kind: 'crs', crs: 'EPSG:32632'}
  };
  try {
    for (const coordinateReferenceSystem of [
      {authority: 'EPSG:32633'},
      {projectionJson: {type: 'ProjectedCRS', id: {authority: 'EPSG', code: 32633}}}
    ]) {
      const grid = {...GRID, coordinateReferenceSystem};
      const message =
        'grid.coordinateReferenceSystem (EPSG:32633) must match spatialContext.frame.crs';
      expect(
        () => new GPURasterBlockCompressedStatistics({...bilinear, grid, spatialContext})
      ).toThrow(`bilinear-check ${message}`);
      expect(() =>
        getGPURasterBlockCompressedStatisticsParameterValues(grid, spatialContext)
      ).toThrow(`raster-block-compressed-statistics ${message}`);
    }
    const grid = {...GRID, coordinateReferenceSystem: {authority: 'EPSG:32632'}};
    expect(
      () => new GPURasterBlockCompressedStatistics({...bilinear, grid, spatialContext})
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('rejects named status destinations introduced by reading an approximation getter', () => {
  const {device, view, focal} = makeConstructionFixture();
  const approximation = view('uint32', 1);
  const complete = view('uint32', 1);
  const status: {approximation: GraphDataView<'uint32'>; complete?: GraphDataView<'uint32'>} = {
    get approximation() {
      status.complete = complete;
      return approximation;
    }
  };
  try {
    expect(
      () =>
        new GPURasterBlockCompressedStatistics({
          ...focal,
          output: {...focal.output, status}
        })
    ).toThrow(
      'focal-check output.status.complete was added or removed while output.status was being read'
    );
  } finally {
    device.destroy();
  }
});

it('accepts an empty zonal membership view at the end of its storage allocation', () => {
  const {device, graph, view, zonal} = makeConstructionFixture();
  try {
    const backing = view('uint32', 1);
    const cellIndices = graph.createDataView(backing.buffer, {
      format: 'uint32',
      length: 0,
      byteOffset: backing.buffer.byteLength
    });
    const contributor = new GPURasterBlockCompressedStatistics({
      ...zonal,
      zoneOffsets: view('uint32', 2),
      cellIndices
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(3);
    expect(
      nodes[0].resources?.some(resource => 'buffer' in resource && resource.buffer === cellIndices)
    ).toBe(false);
  } finally {
    device.destroy();
  }
});

it('refuses bilinear affine intermediates that may overflow on an in-footprint position', () => {
  const {device, bilinear} = makeConstructionFixture();
  const grid: GPURasterMetadata = {
    width: 5,
    height: 1,
    affine: [1, 0, 0, 0, 2 ** 126, 0],
    pixelInterpretation: 'point'
  };
  try {
    const message =
      'grid.affine must bound bilinear inverse intermediates by 2^127 over the raster footprint';
    expect(() => new GPURasterBlockCompressedStatistics({...bilinear, grid})).toThrow(
      `bilinear-check ${message}`
    );
    expect(() => getGPURasterBlockCompressedStatisticsParameterValues(grid)).toThrow(
      `raster-block-compressed-statistics ${message}`
    );
    const safeGrid: GPURasterMetadata = {...grid, affine: [1, 0, 0, 0, 2 ** 124, 0]};
    expect(
      () => new GPURasterBlockCompressedStatistics({...bilinear, grid: safeGrid})
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('preflights the named output shape, graph names and resolved bilinear inputs', () => {
  const device = createNullWebGPUDevice();
  const props: GPURasterBlockCompressedBilinearOperationProps = {
    id: 'named-sample',
    mode: 'bilinear',
    grid: GRID,
    compressed: 'blocks',
    maximumError: 'bound',
    positions: 'query',
    pointCount: 2,
    output: {values: 'result', validity: 'valid', maximumError: 'result-bound'}
  };
  const operation = new GPURasterBlockCompressedStatisticsOperation(props);
  try {
    expect(operation.getOutput('values')).toEqual({value: 'result', length: 2, format: 'float32'});
    expect(
      () => new GPURasterBlockCompressedStatisticsOperation({...props, pointCount: 0})
    ).toThrow('named-sample pointCount must be an integer in [1,');
    expect(
      () =>
        new GPURasterBlockCompressedStatisticsOperation({
          ...props,
          output: {...props.output, values: ''}
        })
    ).toThrow('named-sample outputs.values.value must be a non-empty graph value name');
    const makeProgram = (format: 'float32' | 'float32x2') =>
      new GPUGraph()
        .add(new GPUUploadOperation({output: 'blocks', format: 'uint32', data: new Uint32Array(8)}))
        .add(
          new GPUUploadOperation({output: 'bound', format: 'float32', data: new Float32Array(2)})
        )
        .add(new GPUUploadOperation({output: 'query', format, data: new Float32Array(2)}))
        .add(operation);
    const compiler = new GPUGraphCompiler(device);
    expect(() => compiler.compile(makeProgram('float32'))).toThrow(
      'named-sample port "positions" (graph value "query") must have format float32x2'
    );
    expect(() => compiler.compile(makeProgram('float32x2'))).toThrow(
      'named-sample positions must have 2 rows'
    );
  } finally {
    operation.destroy();
    device.destroy();
  }
});
