// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {
  getGPUPointCloudGridParameterValues,
  getGPUPointCloudSurfacesParameterValues,
  getRasterMetadataFromPointCloudGrid,
  GPU_POINT_CLOUD_COVERAGE_GROUND,
  GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH,
  GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH,
  GPUPointCloudCoverageValidity,
  GPUPointCloudHeight,
  GPUPointCloudSurfaces,
  type PointCloudRasterGrid
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  getGPURasterConditionalParameterValues,
  GPURasterConditional
} from '@luma-contributors/analysis/raster-analysis';
import type {ReactNode} from 'react';
import {type PipelineOptions, type PipelineState, usePipeline} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import {defineCommandPipeline, type CommandPipelineResult} from '../core/command-graph';

export type PointCloudSurfacesSetup = {
  pointCount: number;
  grid: PointCloudRasterGrid;
  /** Also sample the resulting terrain beneath each point to produce relative heights. */
  sampleHeights?: boolean;
  /** Defaults to 'nan'. Use 'coverage' to keep raw bands when only heights or coverage are needed. */
  surfaceNoData?: 'nan' | 'coverage';
};

export type PointCloudSurfacesInput = {
  /** Packed float32x3 XYZ, in the same local frame as grid.origin. */
  positions: Buffer;
  /** One uint32 LAS classification per point in the same order as positions. */
  classifications: Buffer;
  /** Defaults to LAS class 2. */
  groundClass?: number;
  /** Override the lower left corner and resolution of the fixed-size grid at runtime. */
  window?: Pick<PointCloudRasterGrid, 'origin' | 'cellSize'>;
  /** Advance after in-place device writes. */
  revision?: number;
};

export type PointCloudSurfacesOptions = PointCloudSurfacesSetup &
  Omit<PointCloudSurfacesInput, 'window'> &
  PipelineOptions;

export type PointCloudSurfacesResult = {
  grid: ReturnType<typeof getRasterMetadataFromPointCloudGrid>;
  width: number;
  height: number;
  bounds: readonly [number, number, number, number];
  flipY: boolean;
  /**
   * Ground minimum, all-point maximum and their difference. Unavailable values are NaN by default.
   * With `surfaceNoData: 'coverage'`, consult the flags because absent values contain zero.
   */
  terrain: Buffer;
  surface: Buffer;
  canopy: Buffer;
  /** Raw uint32 flags distinguishing empty, unclassified and overflowed cells. */
  coverage: Buffer;
  /** Optional per-point relative height and uint32 sampling status. Only status zero is valid. */
  samples?: {heights: Buffer; status: Buffer};
  revision: number;
  /** Whether the live buffers still belong to this layout and revision. */
  isCurrent(): boolean;
  /** Hold the output storage during rendering. The next run overwrites its contents. */
  retain(): () => void;
};

function rasterLayout(grid: PointCloudRasterGrid) {
  const metadata = getRasterMetadataFromPointCloudGrid(grid);
  const {width, height} = metadata;
  const [size, , west, , , top] = metadata.affine;
  const south = Math.fround(grid.origin[1]);
  const flipY = grid.rowDirection === 'north';
  return {
    grid: metadata,
    width,
    height,
    flipY,
    bounds: [west, south, west + width * size, flipY ? south + height * size : top] as const
  };
}

type SurfaceOutputs = Pick<
  PointCloudSurfacesResult,
  'terrain' | 'surface' | 'canopy' | 'coverage' | 'samples'
> & {
  layout: ReturnType<typeof rasterLayout>;
};

const surfaces = defineCommandPipeline<
  PointCloudSurfacesSetup,
  PointCloudSurfacesInput,
  SurfaceOutputs
>({
  id: 'pointcloud-surfaces',
  build({device, graph, own}, {pointCount, grid, sampleHeights, surfaceNoData = 'nan'}) {
    if (device.type !== 'webgpu') throw new Error('Point cloud surfaces require WebGPU');
    const maximum = Math.min(
      device.limits.maxBufferSize,
      device.limits.maxStorageBufferBindingSize
    );
    const cells = grid.width * grid.height;
    const layout = rasterLayout(grid);
    if (
      !Number.isSafeInteger(pointCount) ||
      pointCount < 1 ||
      pointCount * 12 > maximum ||
      cells * 4 > maximum
    ) {
      throw new RangeError(
        'Point cloud surfaces require a positive pointCount and grid within device storage limits'
      );
    }
    const owned = new Set<Buffer>();
    function allocate(id: string, length: number, usage = Buffer.COPY_SRC | Buffer.VERTEX) {
      const buffer = own(
        device.createBuffer({
          id: 'pointcloud-' + id,
          byteLength: 4 * length,
          usage: Buffer.STORAGE | usage
        })
      );
      owned.add(buffer);
      return buffer;
    }
    function bind<Format extends 'float32' | 'uint32'>(buffer: Buffer, format: Format) {
      const {id, byteLength, usage} = buffer;
      return graph.createDataView(graph.importBuffer({id, byteLength, usage}, buffer), {
        format,
        length: byteLength / 4
      });
    }
    const positions = graph.createDataView(
      graph.importBuffer({id: 'positions', byteLength: pointCount * 12, usage: Buffer.STORAGE}),
      {format: 'float32x3', length: pointCount}
    );
    const classifications = graph.createDataView(
      graph.importBuffer({
        id: 'classifications',
        byteLength: pointCount * 4,
        usage: Buffer.STORAGE
      }),
      {format: 'uint32', length: pointCount}
    );
    const gridControls = allocate('grid', GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH, Buffer.COPY_DST);
    const classControls = allocate(
      'ground-class',
      GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH,
      Buffer.COPY_DST
    );
    const gridParameters = bind(gridControls, 'float32');
    const outputs: SurfaceOutputs = {
      layout,
      terrain: allocate('terrain', cells),
      surface: allocate('surface', cells),
      canopy: allocate('canopy', cells),
      coverage: allocate('coverage', cells)
    };
    const bands = {
      terrain: bind(outputs.terrain, 'float32'),
      surface: bind(outputs.surface, 'float32'),
      canopy: bind(outputs.canopy, 'float32')
    };
    function sourceBand(name: keyof typeof bands) {
      return surfaceNoData === 'nan'
        ? createTransientView(graph, `pointcloud-raw-${name}`, 'float32', cells)
        : bands[name];
    }
    const output = {
      terrain: sourceBand('terrain'),
      surface: sourceBand('surface'),
      canopy: sourceBand('canopy'),
      coverage: bind(outputs.coverage, 'uint32')
    };
    graph.add(
      new GPUPointCloudSurfaces({
        positions,
        classifications,
        grid,
        gridParameters,
        parameters: bind(classControls, 'uint32'),
        output
      })
    );
    if (sampleHeights) {
      outputs.samples = {
        heights: allocate('heights', pointCount),
        status: allocate('status', pointCount)
      };
      graph.add(
        new GPUPointCloudHeight({
          positions,
          grid,
          gridParameters,
          terrain: output.terrain,
          coverage: output.coverage,
          coverageBit: GPU_POINT_CLOUD_COVERAGE_GROUND,
          output: {
            heights: bind(outputs.samples.heights, 'float32'),
            status: bind(outputs.samples.status, 'uint32')
          }
        })
      );
    }
    if (surfaceNoData === 'nan') {
      const validity = {
        terrainValidity: createTransientView(graph, 'pointcloud-terrain-validity', 'uint32', cells),
        surfaceValidity: createTransientView(graph, 'pointcloud-surface-validity', 'uint32', cells),
        canopyValidity: createTransientView(graph, 'pointcloud-canopy-validity', 'uint32', cells)
      };
      graph.add(new GPUPointCloudCoverageValidity({coverage: output.coverage, output: validity}));
      const noDataControls = own(
        device.createBuffer({
          id: 'pointcloud-no-data',
          usage: Buffer.STORAGE | Buffer.COPY_DST,
          data: getGPURasterConditionalParameterValues({constantB: NaN})
        })
      );
      const parameters = bind(noDataControls, 'float32');
      for (const name of ['terrain', 'surface', 'canopy'] as const) {
        graph.add(
          new GPURasterConditional({
            id: `pointcloud-publish-${name}`,
            cellCount: cells,
            mask: validity[`${name}Validity`],
            a: output[name],
            parameters,
            output: {values: bands[name]}
          })
        );
      }
    }
    function checkBuffer(buffer: Buffer, name: string, length: number) {
      if (
        buffer.device !== device ||
        buffer.destroyed ||
        !(buffer.usage & Buffer.STORAGE) ||
        buffer.byteLength < length
      ) {
        throw new Error(
          `Point cloud ${name} requires a live STORAGE buffer of at least ${length} bytes on the same device`
        );
      }
      for (const target of owned) {
        if (buffer.handle === target.handle)
          throw new Error(`Point cloud ${name} must not alias session buffers`);
      }
    }
    let previousGround: number | undefined;
    let previousGrid: Float32Array | undefined;
    return {
      outputs,
      bind({positions, classifications, groundClass = 2, window = grid}) {
        checkBuffer(positions, 'positions', pointCount * 12);
        checkBuffer(classifications, 'classifications', pointCount * 4);
        const {origin, cellSize} = window;
        if (
          !previousGrid ||
          Math.fround(origin[0]) !== previousGrid[0] ||
          Math.fround(origin[1]) !== previousGrid[1] ||
          Math.fround(cellSize) !== previousGrid[3]
        ) {
          const next = rasterLayout({...grid, origin, cellSize});
          const packed = getGPUPointCloudGridParameterValues({origin, cellSize});
          previousGrid = undefined;
          gridControls.write(packed);
          outputs.layout = next;
          previousGrid = packed;
        }
        if (previousGround !== groundClass) {
          const packed = getGPUPointCloudSurfacesParameterValues({groundClass});
          previousGround = undefined;
          classControls.write(packed);
          previousGround = groundClass;
        }
        return {parameters: undefined, buffers: {positions, classifications}};
      }
    };
  }
});

function snapshot({
  outputs,
  revision,
  isCurrent,
  retain
}: CommandPipelineResult<SurfaceOutputs>): PointCloudSurfacesResult {
  const {layout, ...buffers} = outputs;
  return {...layout, ...buffers, revision, isCurrent, retain};
}

/** One fixed-capacity GPU analysis. Submit a borrowed encoder before reusing the session. */
export async function createPointCloudSurfacesSession(
  device: Device,
  setup: PointCloudSurfacesSetup
) {
  const grid = {...setup.grid, origin: [...setup.grid.origin] as const};
  const session = await surfaces.create(device, {...setup, grid});
  return {
    run: (input: PointCloudSurfacesInput) => snapshot(session.run(input)),
    encode: (encoder: CommandEncoder, input: PointCloudSurfacesInput) =>
      snapshot(session.encode(encoder, input)),
    destroy: session.destroy
  };
}

export const pointCloudSurfacesPipeline = definePipeline<
  PointCloudSurfacesSetup,
  PointCloudSurfacesInput,
  PointCloudSurfacesResult
>({
  setupKey: ({pointCount, grid, sampleHeights, surfaceNoData = 'nan'}) => [
    pointCount,
    grid.width,
    grid.height,
    grid.rowDirection ?? 'south',
    grid.cellMembership ?? 'rounded',
    ...grid.origin,
    grid.cellSize,
    Boolean(sampleHeights),
    surfaceNoData
  ],
  inputKey: ({positions, classifications, groundClass, window, revision}) => [
    positions,
    classifications,
    groundClass ?? 2,
    window?.origin[0],
    window?.origin[1],
    window?.cellSize,
    revision
  ],
  create: createPointCloudSurfacesSession
});

/** The grid window is a runtime parameter. Changing its extent reuses the index workspace. */
export function usePointCloudSurfaces({
  pointCount,
  grid,
  sampleHeights,
  surfaceNoData,
  positions,
  classifications,
  groundClass,
  revision,
  ...options
}: PointCloudSurfacesOptions) {
  const {width, height, rowDirection, cellMembership, origin, cellSize} = grid;
  return usePipeline(
    pointCloudSurfacesPipeline,
    {
      pointCount,
      grid: {width, height, rowDirection, cellMembership, origin: [0, 0], cellSize: 1},
      sampleHeights,
      surfaceNoData
    },
    {positions, classifications, groundClass, revision, window: {origin, cellSize}},
    options
  );
}

export type PointCloudSurfacesProps = PointCloudSurfacesOptions & {
  children: (state: PipelineState<PointCloudSurfacesResult>) => ReactNode;
};

/** Subscribe above a set of linked raster layers and controls. */
export function PointCloudSurfaces({children, ...options}: PointCloudSurfacesProps) {
  return children(usePointCloudSurfaces(options));
}
