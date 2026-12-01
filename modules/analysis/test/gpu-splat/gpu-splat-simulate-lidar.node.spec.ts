// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatSimulateLiDAR,
  getGPUSplatLiDARRayCount,
  getGPUSplatSimulateLiDARParameterValues,
  getSplatLiDARRayOnCPU,
  GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
  GPU_SPLAT_MAXIMUM_CELL_RESPONSES,
  GPU_SPLAT_MAXIMUM_CELL_SPLATS,
  GPU_SPLAT_MAXIMUM_RAY_CELLS,
  GPU_SPLAT_MAXIMUM_RAY_COUNT,
  GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS,
  GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH,
  GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH,
  validateSplatRayGridQueryCompatibility,
  type GPUSplatSimulateLiDARProps,
  type GPUSplatSimulateLiDARStatus,
  type SplatLiDARRay
} from '@luma-contributors/analysis/splat-analysis';
import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {Function as WGSLFunction, WgslParser} from 'wgsl_reflect';
import {PHILOX_PURPOSES} from '../../src/analysis-core/kernels/philox-random';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getParsedKernelSources
} from '../utils/gpu-contributor-test-utils';

const POSE = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 2, 3, 4, 1];
const SPINNING = {
  pattern: 'spinning',
  sensorToSceneMatrix: POSE,
  channelCount: 3,
  azimuthStepCount: 2,
  minimumElevationDegrees: -30,
  maximumElevationDegrees: 30,
  azimuthStartDegrees: 15,
  azimuthEndDegrees: 75
} as const;

function makeLidar(rayCount = 6, rowCount = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props = {
    pattern: 'directions' as const,
    directions: view('input-directions', 'float32x3', rayCount),
    scene: {
      positions: view('scene-positions', 'float32x3', rowCount),
      scales: view('scales', 'float32x3', rowCount),
      rotations: view('rotations', 'float32x4', rowCount),
      opacities: view('opacities', 'float32', rowCount)
    },
    rayGrid: {
      dimensions: [2, 2, 2] as [number, number, number],
      rowCount,
      parameters: view('grid-parameters', 'float32', GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH),
      cellOffsets: view('offsets', 'uint32', 9),
      sceneRows: view('pairs', 'uint32', 8),
      status: {
        count: view('pair-count', 'uint32', 1),
        requiredCount: view('required-pairs', 'uint32', 1),
        overflow: view('grid-overflow', 'uint32', 1)
      }
    },
    parameters: view('parameters', 'float32', GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH),
    maximumRayCells: 6,
    maximumCellSplats: 8,
    maximumCellResponses: 4,
    output: {
      ranges: view('ranges', 'float32', rayCount),
      positions: view('positions', 'float32x3', rayCount),
      intensities: view('intensities', 'float32', rayCount),
      returnCounts: view('return-counts', 'uint32', rayCount),
      validity: view('validity', 'uint32', rayCount),
      lastRanges: view('last-ranges', 'float32', rayCount),
      lastPositions: view('last-positions', 'float32x3', rayCount),
      status: {
        firstReturnCount: view('first-return-count', 'uint32', 1),
        candidateOverflow: view('ray-overflow', 'uint32', 1)
      }
    }
  } satisfies GPUSplatSimulateLiDARProps;
  return {graph, view, props};
}

it('validates inherited walk capacities and every scan axis and product', () => {
  const {props} = makeLidar();
  for (const [name, maximum] of [
    ['maximumRayCells', GPU_SPLAT_MAXIMUM_RAY_CELLS],
    ['maximumCellSplats', GPU_SPLAT_MAXIMUM_CELL_SPLATS],
    ['maximumCellResponses', GPU_SPLAT_MAXIMUM_CELL_RESPONSES]
  ] as const) {
    expect(() => new GPUSplatSimulateLiDAR({...props, [name]: maximum})).not.toThrow();
    expect(() => new GPUSplatSimulateLiDAR({...props, [name]: maximum + 1})).toThrow(
      `gpu-splat-simulate-lidar ${name} must be an integer in [1, ${maximum}]`
    );
  }
  expect(() => new GPUSplatSimulateLiDAR(makeLidar(GPU_SPLAT_MAXIMUM_RAY_COUNT + 1).props)).toThrow(
    /^gpu-splat-simulate-lidar ray count must be an integer in \[0, 2097152\]/
  );
  expect(
    () => new GPUSplatSimulateLiDAR(makeLidar(6, GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS + 1).props)
  ).toThrow(/^gpu-splat-simulate-lidar scene row count must be an integer in \[0, 2097152\]/);
  expect(() =>
    validateSplatRayGridQueryCompatibility(GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS)
  ).not.toThrow();
  expect(() =>
    validateSplatRayGridQueryCompatibility(GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS + 1)
  ).toThrow(/scene row count for ray queries must be an integer in \[0, 2097152\]/);
  for (const [shape, field] of [
    [{pattern: 'spinning', channelCount: 1, azimuthStepCount: 1}, 'channelCount'],
    [{pattern: 'spinning', channelCount: 1, azimuthStepCount: 1}, 'azimuthStepCount'],
    [{pattern: 'raster', width: 1, height: 1}, 'width'],
    [{pattern: 'raster', width: 1, height: 1}, 'height']
  ] as const) {
    expect(() =>
      getGPUSplatLiDARRayCount({...shape, [field]: GPU_SPLAT_MAXIMUM_RAY_COUNT + 1})
    ).toThrow(
      `gpu-splat-simulate-lidar ${field} must be an integer in [1, ${GPU_SPLAT_MAXIMUM_RAY_COUNT}]`
    );
  }
  expect(() => getGPUSplatLiDARRayCount({pattern: 'raster', width: 3, height: 699051})).toThrow(
    /^gpu-splat-simulate-lidar ray count must be an integer in \[0, 2097152\]/
  );
  expect(
    getGPUSplatLiDARRayCount({pattern: 'spinning', channelCount: 2048, azimuthStepCount: 1024})
  ).toBe(GPU_SPLAT_MAXIMUM_RAY_COUNT);
});

it('checks packed format, lengths, disjoint buffers and the writable status contract', () => {
  const {graph, props, view} = makeLidar();
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        directions: view('bad-directions', 'float32', 6)
      } as unknown as GPUSplatSimulateLiDARProps)
  ).toThrow(/^gpu-splat-simulate-lidar directions.*float32x3/);
  expect(
    () => new GPUSplatSimulateLiDAR({...props, parameters: view('short', 'float32', 32)})
  ).toThrow(/^gpu-splat-simulate-lidar parameters must have 33 rows/);
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        output: {...props.output, ranges: view('short-ranges', 'float32', 5)}
      })
  ).toThrow(/^gpu-splat-simulate-lidar output.ranges must have 6 rows/);
  const status = props.output.status;
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        output: {...props.output, status: {...status, firstReturnCount: props.output.validity}}
      })
  ).toThrow(/^gpu-splat-simulate-lidar output.status.firstReturnCount must have 1 rows?/);
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        output: {...props.output, positions: props.directions}
      })
  ).toThrow(/^gpu-splat-simulate-lidar outputs must not share buffers with inputs/);
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        output: {...props.output, lastRanges: props.output.ranges}
      })
  ).toThrow(
    /^gpu-splat-simulate-lidar output.lastRanges must not share a buffer with output.ranges/
  );
  const countAliasingValidity = graph.createDataView(props.output.validity.buffer, {
    format: 'uint32',
    length: 1
  });
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        output: {...props.output, status: {...status, firstReturnCount: countAliasingValidity}}
      })
  ).toThrow(
    /^gpu-splat-simulate-lidar outputs must not share buffers with inputs: output.status.firstReturnCount conflicts with validity/
  );
  const countAliasingScene = graph.createDataView(props.scene.positions.buffer, {
    format: 'uint32',
    length: 1
  });
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        output: {...props.output, status: {...status, firstReturnCount: countAliasingScene}}
      })
  ).toThrow(
    /^gpu-splat-simulate-lidar outputs must not share buffers with inputs: output.status.firstReturnCount conflicts with scene.positions/
  );
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        output: {...props.output, status: {...status, complete: status.firstReturnCount}}
      } as GPUSplatSimulateLiDARProps)
  ).toThrow(/^gpu-splat-simulate-lidar output.status.complete is unsupported/);
});

it('packs the full seed and generates documented spinning and raster beam zero in float64', () => {
  const packed = getGPUSplatSimulateLiDARParameterValues({...SPINNING, seed: 0xfedcba98});
  expect(packed).toHaveLength(GPU_SPLAT_SIMULATE_LIDAR_PARAMETER_LENGTH);
  expect(Array.from(packed.slice(0, 16))).toEqual(POSE);
  expect(packed[23]).toBe(GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY);
  expect(
    getGPUSplatSimulateLiDARParameterValues({...SPINNING, firstSurfaceOpacity: 0.25})[23]
  ).toBe(0.25);
  expect(Array.from(packed.slice(31))).toEqual([0xba98, 0xfedc]);
  expect(() => getGPUSplatSimulateLiDARParameterValues({...SPINNING, seed: 0x100000000})).toThrow(
    /^gpu-splat-simulate-lidar seed.*4294967295/
  );
  expect(() =>
    getGPUSplatSimulateLiDARParameterValues({...SPINNING, minimumRange: 5, maximumRange: 4})
  ).toThrow(/^gpu-splat-simulate-lidar minimumRange must be at most maximumRange/);
  expect(() =>
    getGPUSplatSimulateLiDARParameterValues({...SPINNING, sensorToSceneMatrix: POSE.map(Math.abs)})
  ).toThrow(/^gpu-splat-simulate-lidar sensorToSceneMatrix must be a rigid transform/);

  const beam: SplatLiDARRay | null = getSplatLiDARRayOnCPU(SPINNING, 0);
  expect(beam?.origin).toEqual([2, 3, 4]);
  expect((Math.atan2(beam!.direction[1], beam!.direction[0]) * 180) / Math.PI).toBeCloseTo(105, 11);
  expect((Math.asin(beam!.direction[2]) * 180) / Math.PI).toBeCloseTo(-30, 11);
  const lastStep = getSplatLiDARRayOnCPU(SPINNING, 3);
  expect((Math.atan2(lastStep!.direction[1], lastStep!.direction[0]) * 180) / Math.PI).toBeCloseTo(
    135,
    11
  );
  const raster = getSplatLiDARRayOnCPU(
    {
      pattern: 'raster',
      sensorToSceneMatrix: POSE,
      width: 2,
      height: 2,
      horizontalFieldOfViewDegrees: 90,
      verticalFieldOfViewDegrees: 90
    },
    0
  );
  expect(raster!.direction[0] / raster!.direction[1]).toBeCloseTo(-0.5, 13);
  expect(raster!.direction[2] / raster!.direction[1]).toBeCloseTo(0.5, 13);
  expect(
    getSplatLiDARRayOnCPU(
      {pattern: 'directions', sensorToSceneMatrix: POSE, directions: [0, 0, 0]},
      0
    )
  ).toBeNull();
});

it('keeps quarter-turn azimuths and elevation poles exact while packing radians', () => {
  const facing = {
    pattern: 'spinning',
    sensorToSceneMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    channelCount: 1,
    azimuthStepCount: 1,
    minimumElevationDegrees: 0,
    maximumElevationDegrees: 0,
    azimuthStartDegrees: 90,
    azimuthEndDegrees: 180
  } as const;
  expect(getGPUSplatSimulateLiDARParameterValues(facing)[18]).toBe(Math.fround(Math.PI / 2));
  expect(getSplatLiDARRayOnCPU(facing, 0)?.direction).toEqual([0, 1, 0]);
  const sweep = {...facing, azimuthStepCount: 4, azimuthStartDegrees: 0, azimuthEndDegrees: 360};
  expect([0, 1, 2, 3].map(beam => getSplatLiDARRayOnCPU(sweep, beam)?.direction)).toEqual([
    [1, 0, 0],
    [0, 1, 0],
    [-1, 0, 0],
    [0, -1, 0]
  ]);
  const poles = {
    ...sweep,
    channelCount: 2,
    minimumElevationDegrees: -90,
    maximumElevationDegrees: 90
  };
  expect(getSplatLiDARRayOnCPU(poles, 3)?.direction).toEqual([0, 0, 1]);
  expect(getSplatLiDARRayOnCPU(poles, 4)?.direction).toEqual([0, 0, -1]);
});

it('validates source-row views and can publish last provenance without last ranges or positions', () => {
  const {graph, props, view} = makeLidar();
  const lastSourceRows = view('last-source-rows', 'uint32', props.directions.length);
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        output: {...props.output, sourceRows: props.output.ranges}
      } as unknown as GPUSplatSimulateLiDARProps)
  ).toThrow(/^gpu-splat-simulate-lidar output.sourceRows.*uint32/);
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        output: {...props.output, sourceRows: view('short-source-rows', 'uint32', 1)}
      })
  ).toThrow(/^gpu-splat-simulate-lidar output.sourceRows must have 6 rows/);
  const contributor = new GPUSplatSimulateLiDAR({
    ...props,
    output: {...props.output, lastRanges: undefined, lastPositions: undefined, lastSourceRows}
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const walk = sources.get('gpu-splat-simulate-lidar-ray-walk');
  expect(walk).toContain('rayReachesOpacity(transparencyAfterResponse, lidarFirstSurfaceOpacity)');
  expect(walk).toContain('if (!(alpha >= minimumAlpha))');
  expect(walk).toContain('lastSourceRow = row;');
  expect(walk).toContain(
    'writeLastSourceRows(index, select(0xffffffffu, lastSourceRow, hasLast));'
  );
  expect(walk).not.toContain('writeLastRanges');
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('rejects live-prefix names, inherited certificates and non-enumerable writable status fields', () => {
  const {props, view} = makeLidar();
  const status = props.output.status;
  const withStatus = (nextStatus: GPUSplatSimulateLiDARStatus) =>
    new GPUSplatSimulateLiDAR({...props, output: {...props.output, status: nextStatus}});
  const withRequiredCount: GPUSplatSimulateLiDARStatus = {
    ...status,
    // @ts-expect-error LiDAR does not publish requiredCount.
    requiredCount: view('required-count', 'uint32', 1)
  };
  expect(() => withStatus(withRequiredCount)).toThrow('output.status.requiredCount is unsupported');
  const withCount: GPUSplatSimulateLiDARStatus = {
    ...status,
    // @ts-expect-error Use firstReturnCount for this fixed-layout tally.
    count: view('legacy-count', 'uint32', 1)
  };
  expect(() => withStatus(withCount)).toThrow('output.status.count is unsupported');
  const complete = view('certificate', 'uint32', 1);
  let getterCalls = 0;
  const inheritedComplete = Object.setPrototypeOf(
    {...status},
    {
      get complete() {
        getterCalls++;
        return complete;
      }
    }
  );
  expect(() => withStatus(inheritedComplete)).toThrow('output.status.complete is unsupported');
  expect(getterCalls).toBe(0);
  const hiddenComplete = Object.defineProperty({...status}, 'complete', {value: complete});
  expect(() => withStatus(hiddenComplete)).toThrow('output.status.complete is unsupported');
});

it('validates the original grid status before snapshotting the supported evidence', () => {
  const {props, view} = makeLidar();
  const {rayGrid} = props;
  const {status} = rayGrid;
  const withStatus = (nextStatus: GPUSplatSimulateLiDARProps['rayGrid']['status']) =>
    new GPUSplatSimulateLiDAR({...props, rayGrid: {...rayGrid, status: nextStatus}});

  const inheritedStatus = Object.assign(
    Object.create({
      get approximation() {
        return status.overflow;
      }
    }),
    status
  );
  expect(() => withStatus(inheritedStatus)).toThrow(
    /^gpu-splat-simulate-lidar rayGrid.status.approximation is unsupported/
  );

  for (const name of [
    'candidateOverflow',
    'unresolvedCount',
    'complete',
    'invalidCount'
  ] as const) {
    expect(() => withStatus({...status, [name]: view(name, 'uint32', 2)})).toThrow(
      `gpu-splat-simulate-lidar rayGrid.status.${name} must have 1 row`
    );
  }
});

it('snapshots nested ports and beam dimensions and audits the bounded generated WGSL', () => {
  const {graph, props, view} = makeLidar();
  const spinning = {...props, pattern: 'spinning' as const, channelCount: 3, azimuthStepCount: 2};
  const contributor = new GPUSplatSimulateLiDAR(spinning);
  spinning.channelCount = 12;
  spinning.maximumCellResponses = 2;
  spinning.rayGrid.dimensions[0] = 1;
  spinning.rayGrid.status.overflow = spinning.rayGrid.status.count;
  spinning.scene.positions = view('late-scene', 'float32x3', 0);
  spinning.output.status.firstReturnCount = view('late-count', 'uint32', 1);
  spinning.output.lastPositions = view('late-positions', 'float32x3', 0);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const walk = sources.get('gpu-splat-simulate-lidar-ray-walk');
  expect(walk).toContain('index % 3u');
  expect(walk).toContain('var sortedRows: array<u32, 4>');
  expect(walk).toContain('vec3i(2, 2, 2)');
  expect(walk).toContain('writeLastPositions(index,');
  expect(walk).not.toContain('philox4x32');
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it.each([false, true])('declares each WGSL function once with noise %s', noise => {
  for (const shape of [
    {pattern: 'spinning', channelCount: 3, azimuthStepCount: 2},
    {pattern: 'raster', width: 3, height: 2},
    {pattern: 'directions'}
  ] as const) {
    const {graph, props} = makeLidar();
    const contributor = new GPUSplatSimulateLiDAR({...props, ...shape, noise});
    const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    expect(
      kernels.some(kernel => kernel.id.endsWith('-ray-walk')),
      shape.pattern
    ).toBe(true);
    for (const {id, source} of kernels) {
      const names = new Set<string>();
      for (const declaration of new WgslParser().parse(source)) {
        if (declaration instanceof WGSLFunction) {
          expect(
            names.has(declaration.name),
            `${shape.pattern}: ${id} declares ${declaration.name} twice`
          ).toBe(false);
          names.add(declaration.name);
        }
      }
      if (id.endsWith('-ray-walk')) {
        expect(names.has('getAdditionRoundingError'), shape.pattern).toBe(true);
        if (shape.pattern !== 'directions') {
          expect(source, shape.pattern).toContain('* getSplatUnitVector(sensorDirection)');
        }
      }
    }
  }
});

it('declares a status-only route for zero beams and a diagnostic route for an empty scene', () => {
  for (const [rays, rows] of [
    [0, 2],
    [6, 0]
  ]) {
    const {graph, props} = makeLidar(rays, rows);
    const contributor = new GPUSplatSimulateLiDAR(props);
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    expect(sources.has('gpu-splat-simulate-lidar-pack-scene')).toBe(false);
    expect(sources.has('gpu-splat-simulate-lidar-ray-walk')).toBe(rays > 0);
    expect(sources.has('gpu-splat-simulate-lidar-grid-loss')).toBe(rays === 0);
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  }
});

it('checks inactive validity view ownership and format without requiring storage usage', () => {
  const {graph, props} = makeLidar(0);
  const placeholder = graph.createTransientBuffer({
    id: 'inactive-validity-placeholder',
    byteLength: 4,
    usage: Buffer.COPY_DST
  });
  const validity = graph.createDataView(placeholder, {format: 'uint32', length: 0});
  const contributor = new GPUSplatSimulateLiDAR({...props, output: {...props.output, validity}});
  expect(contributor.getCommandNodes(graph)).toHaveLength(2);

  const foreign = makeLidar(0);
  expect(() =>
    new GPUSplatSimulateLiDAR({
      ...props,
      output: {...props.output, validity: foreign.props.output.validity}
    }).getCommandNodes(graph)
  ).toThrow('views must belong to the target graph');
  const wrongFormat = graph.createDataView(placeholder, {format: 'float32', length: 0});
  expect(
    () =>
      new GPUSplatSimulateLiDAR({
        ...props,
        output: {...props.output, validity: wrongFormat as unknown as typeof validity}
      })
  ).toThrow(/output.validity.*uint32/);
});

it('audits the seeded noise kernel with a registered key purpose', () => {
  const {graph, props} = makeLidar();
  const contributor = new GPUSplatSimulateLiDAR({...props, noise: true});
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const walk = sources.get('gpu-splat-simulate-lidar-ray-walk');
  expect(walk).toContain('u32(lidarSeedLow) | (u32(lidarSeedHigh) << 16u)');
  const purpose = PHILOX_PURPOSES.splatSimulateLiDAR;
  expect(purpose.word).toBe('key');
  expect(walk).toContain(`vec4u(index, 0u, 0u, 0u), vec2u(seed, ${purpose.id}u)`);
  expect(walk).toContain('philoxUnitFloat(words.z) < lidarDropout');
  expect(walk).toContain('radius * sin(angle)');
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});
