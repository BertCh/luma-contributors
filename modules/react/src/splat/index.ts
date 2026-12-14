// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUSplatFrame,
  GPUSplatCoverage,
  GPUSplatCrossSection,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_DEFAULT_TILE_SIZE,
  GPU_SPLAT_FRAME_PARAMETER_LENGTH,
  GPU_SPLAT_COVERAGE_PARAMETER_LENGTH,
  GPU_SPLAT_CROSS_SECTION_PARAMETER_LENGTH,
  getGPUSplatFrameCapacityPlan,
  getGPUSplatCameraParameterValues,
  getGPUSplatFrameParameterValues,
  getGPUSplatCoverageParameterValues,
  getGPUSplatCrossSectionParameterValues,
  type GPUSplatCamera,
  type GPUSplatCameraKind,
  type GPUSplatCoverageSettings,
  type GPUSplatFrameSettings,
  type GPUSplatFramePort
} from '@luma-contributors/analysis/splat-analysis';
import {type PipelineOptions, usePipeline} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import {createLeases, destroyResources, rollbackResources} from '../core/resources';
import {readScalars} from '../statistics/commands';

/** Packed, borrowed, local-Cartesian Gaussian columns. All start at byte zero. */
export type SplatScene = {
  rowCount: number;
  positions: Buffer;
  scales: Buffer;
  rotations: Buffer;
  opacities: Buffer;
  mask?: Buffer;
};

export type SplatRasterSetup = {
  rowCount: number;
  width: number;
  height: number;
  cameraKind: GPUSplatCameraKind;
  masked?: boolean;
  tileSize?: number;
  pairCapacity?: number;
  maximumTileSplats?: number;
};

export type SplatRasterInput = GPUSplatFrameSettings &
  GPUSplatCoverageSettings & {
    scene: SplatScene;
    camera: GPUSplatCamera;
    /** Increment after mutating an input buffer in place. */
    revision?: number;
  };

export type SplatRasterOptions = PipelineOptions &
  SplatRasterInput &
  Omit<SplatRasterSetup, 'rowCount' | 'cameraKind' | 'masked'>;

export type SplatRasterStatus = Readonly<{
  writtenPairs: number;
  requiredPairs: number;
  pairOverflow: boolean;
  precisionCullCount: number;
  invalidCount: number;
  candidateOverflow: boolean;
}>;

export type SplatRasterResult = {
  width: number;
  height: number;
  cameraKind: GPUSplatCameraKind;
  /** Float32 coverage opacity, or occupancy on a slice. */
  opacity: Buffer;
  /** Float32 capped alpha sum for projections, uncapped field density for slices. */
  density: Buffer;
  /** One uint32 count and validity flag per pixel. */
  count: Buffer;
  validity: Buffer;
  /** Resident diagnostics. Loss means the rasters may be partial. */
  status: Readonly<Record<keyof SplatRasterStatus, Buffer>>;
  /** Increases only on reprojection. */
  frameRevision: number;
  revision: number;
  /** Whether this result can still be inspected, independent of retained storage. */
  isCurrent(): boolean;
  retain(): () => void;
  /** Explicit, memoized six-word read after submitting this result. */
  readStatus(): Promise<SplatRasterStatus>;
};

function frameKey(input: SplatRasterInput) {
  const {camera, scene, revision, lowPassVariance, supportSigma} = input;
  return [
    scene.positions,
    scene.scales,
    scene.rotations,
    scene.opacities,
    scene.mask,
    revision,
    camera.kind,
    ...camera.viewMatrix,
    ...camera.principalPoint,
    ...(camera.kind === 'perspective' ? camera.focalLength : camera.pixelSize),
    ...(camera.kind === 'slice' ? [] : [camera.near, camera.far]),
    camera.kind === 'orthographic' ? camera.nadirBottomElevation : undefined,
    lowPassVariance,
    supportSigma
  ];
}

function equalValues(left: ArrayLike<unknown> | undefined, right: ArrayLike<unknown>) {
  if (!left || left.length !== right.length) return false;
  for (let index = 0; index < right.length; index++) {
    if (!Object.is(left[index], right[index])) return false;
  }
  return true;
}

/**
 * Project and composite on one encoder. Threshold-only updates via run() reuse tiled frame
 * buffers. encode() always projects because its caller owns submission.
 */
export async function createSplatRasterSession(device: Device, setup: SplatRasterSetup) {
  if (device.type !== 'webgpu') throw new Error('Splat raster requires WebGPU');
  const {
    width,
    height,
    rowCount,
    cameraKind,
    tileSize = GPU_SPLAT_DEFAULT_TILE_SIZE,
    masked = false,
    maximumTileSplats
  } = setup;
  const plan = getGPUSplatFrameCapacityPlan({
    ...setup,
    tileSize,
    callerParameters: true,
    invalidCount: true,
    precisionCullCount: true
  });
  if (rowCount < 1 || plan.capacity < 1)
    throw new RangeError('Splat raster requires positive rowCount and pairCapacity');
  const slice = cameraKind === 'slice';
  const owned: Buffer[] = [];
  const {retain, release} = createLeases('Splat raster', () =>
    destroyResources('Splat raster', owned.splice(0))
  );
  const compiled: CompiledGPUCommandGraph[] = [];
  let destroyed = false;
  let revision = 0;
  let frameRevision = 0;
  const maximumBytes = Math.min(
    device.limits.maxBufferSize,
    device.limits.maxStorageBufferBindingSize
  );
  function destroy() {
    if (destroyed) return;
    destroyed = true;
    destroyResources('Splat raster', [{destroy: release}, ...compiled.splice(0)]);
  }
  function allocate(name: string, byteLength = 4, controls = false) {
    if (byteLength > maximumBytes)
      throw new RangeError(`Splat raster ${name} exceeds the storage binding limit`);
    const buffer = device.createBuffer({
      id: `splat-raster-${name}`,
      byteLength,
      usage: Buffer.STORAGE | (controls ? Buffer.COPY_DST : Buffer.COPY_SRC)
    });
    owned.push(buffer);
    return buffer;
  }
  function bind<Format extends 'float32' | 'uint32'>(
    graph: GPUCommandGraph,
    buffer: Buffer,
    format: Format
  ) {
    const {id, byteLength, usage} = buffer;
    return graph.createDataView(graph.importBuffer({id, byteLength, usage}, buffer), {
      format,
      length: byteLength / 4
    });
  }
  try {
    const projection = new GPUCommandGraph(device, {id: 'splat-raster-projection'});
    const composite = new GPUCommandGraph(device, {id: 'splat-raster-composite'});
    const sizes = {positions: 12, scales: 12, rotations: 16, opacities: 4, mask: 4} as const;
    function column<Format extends 'float32' | 'uint32' | 'float32x3' | 'float32x4'>(
      id: keyof typeof sizes,
      format: Format
    ) {
      const byteLength = sizes[id] * rowCount;
      if (byteLength > maximumBytes)
        throw new RangeError(`Splat raster ${id} exceeds the storage binding limit`);
      return projection.createDataView(
        projection.importBuffer({id, byteLength, usage: Buffer.STORAGE}),
        {format, length: rowCount}
      );
    }
    const cameraParameters = allocate('camera', 4 * GPU_SPLAT_CAMERA_PARAMETER_LENGTH, true);
    const projectionParameters = allocate('projection', 4 * GPU_SPLAT_FRAME_PARAMETER_LENGTH, true);
    const thresholdParameters = allocate(
      'thresholds',
      4 * (slice ? GPU_SPLAT_CROSS_SECTION_PARAMETER_LENGTH : GPU_SPLAT_COVERAGE_PARAMETER_LENGTH),
      true
    );
    const status = {
      writtenPairs: allocate('written-pairs'),
      requiredPairs: allocate('required-pairs'),
      pairOverflow: allocate('pair-overflow'),
      precisionCullCount: allocate('precision-culls'),
      invalidCount: allocate('invalid-count'),
      candidateOverflow: allocate('candidate-overflow')
    };
    const records = allocate('records', plan.recordsByteLength);
    const tileOffsets = allocate('tile-offsets', plan.tileOffsetsByteLength);
    const sceneRows = allocate('scene-rows', plan.sceneRowsByteLength);
    // Import the same allocations on both graphs. The consumer can run independently
    // after a submitted projection without sorting or copying the tile lists again.
    function framePort(graph: GPUCommandGraph): GPUSplatFramePort {
      return {
        cameraKind,
        width,
        height,
        rowCount,
        tileSize,
        cameraParameters: bind(graph, cameraParameters, 'float32'),
        records: bind(graph, records, 'float32'),
        tileOffsets: bind(graph, tileOffsets, 'uint32'),
        sceneRows: bind(graph, sceneRows, 'uint32'),
        status: {
          count: bind(graph, status.writtenPairs, 'uint32'),
          requiredCount: bind(graph, status.requiredPairs, 'uint32'),
          overflow: bind(graph, status.pairOverflow, 'uint32'),
          precisionCullCount: bind(graph, status.precisionCullCount, 'uint32'),
          invalidCount: bind(graph, status.invalidCount, 'uint32')
        }
      };
    }
    const output = framePort(projection);
    projection.add(
      new GPUSplatFrame({
        scene: {
          positions: column('positions', 'float32x3'),
          scales: column('scales', 'float32x3'),
          rotations: column('rotations', 'float32x4'),
          opacities: column('opacities', 'float32'),
          mask: masked ? column('mask', 'uint32') : undefined
        },
        width,
        height,
        cameraKind,
        tileSize,
        cameraParameters: output.cameraParameters,
        parameters: bind(projection, projectionParameters, 'float32'),
        output
      })
    );
    const pixelBytes = width * height * 4;
    const opacity = allocate('opacity', pixelBytes);
    const density = allocate('density', pixelBytes);
    const validity = allocate('validity', pixelBytes);
    const count = allocate('count', pixelBytes);
    const props = {
      frame: framePort(composite),
      maximumTileSplats,
      parameters: bind(composite, thresholdParameters, 'float32')
    };
    const flags = {
      validity: bind(composite, validity, 'uint32'),
      status: {candidateOverflow: bind(composite, status.candidateOverflow, 'uint32')}
    };
    const opacityView = bind(composite, opacity, 'float32');
    const densityView = bind(composite, density, 'float32');
    const countView = bind(composite, count, 'uint32');
    composite.add(
      slice
        ? new GPUSplatCrossSection({
            ...props,
            output: {
              ...flags,
              occupancy: opacityView,
              fieldDensity: densityView,
              contributingCount: countView
            }
          })
        : new GPUSplatCoverage({
            ...props,
            output: {...flags, opacity: opacityView, alphaSum: densityView, count: countView}
          })
    );
    const project = await projection.compileAsync();
    compiled.push(project);
    const rasterize = await composite.compileAsync();
    compiled.push(rasterize);

    async function gatherStatus(): Promise<SplatRasterStatus> {
      const data = await readScalars(
        device,
        [
          status.writtenPairs,
          status.requiredPairs,
          status.pairOverflow,
          status.precisionCullCount,
          status.invalidCount,
          status.candidateOverflow
        ],
        0
      );
      return Object.freeze({
        writtenPairs: data.getUint32(0, true),
        requiredPairs: data.getUint32(4, true),
        pairOverflow: Boolean(data.getUint32(8, true)),
        precisionCullCount: data.getUint32(12, true),
        invalidCount: data.getUint32(16, true),
        candidateOverflow: Boolean(data.getUint32(20, true))
      });
    }

    let previousProjection: readonly unknown[] | undefined;
    let previousCamera: Float32Array | undefined;
    let previousSettings: Float32Array | undefined;
    let previousThresholds: Float32Array | undefined;
    function encode(
      encoder: CommandEncoder,
      input: SplatRasterInput,
      reuseFrame = false
    ): SplatRasterResult {
      if (destroyed || device.isLost || encoder.device !== device)
        throw new Error('Splat raster session unavailable on this encoder');
      const {scene, camera} = input;
      if (
        scene.rowCount !== rowCount ||
        Boolean(scene.mask) !== masked ||
        camera.kind !== cameraKind
      ) {
        throw new Error('Splat raster scene shape and camera kind must match setup');
      }
      const {positions, scales, rotations, opacities, mask} = scene;
      const bindings = {positions, scales, rotations, opacities, ...(mask && {mask})};
      for (const name of Object.keys(bindings) as (keyof typeof sizes)[]) {
        const buffer = bindings[name];
        if (
          !buffer ||
          buffer.destroyed ||
          buffer.device !== device ||
          !(buffer.usage & Buffer.STORAGE) ||
          buffer.byteLength < rowCount * sizes[name] ||
          owned.some(value => value.handle === buffer.handle)
        ) {
          throw new Error(
            `Splat raster ${name} requires live, non-aliasing STORAGE of at least ${rowCount * sizes[name]} bytes on the session device`
          );
        }
      }
      const thresholds = slice
        ? getGPUSplatCrossSectionParameterValues(input)
        : getGPUSplatCoverageParameterValues(input);
      const key = frameKey(input);
      const thresholdChange = !equalValues(previousThresholds, thresholds);
      // An explicit rerun with identical controls also refreshes in-place scene edits.
      const projectFrame = !reuseFrame || !thresholdChange || !equalValues(previousProjection, key);
      previousProjection = undefined;
      if (projectFrame) {
        const packedCamera = getGPUSplatCameraParameterValues(camera);
        const settings = getGPUSplatFrameParameterValues(input);
        try {
          if (!equalValues(previousCamera, packedCamera)) cameraParameters.write(packedCamera);
          if (!equalValues(previousSettings, settings)) projectionParameters.write(settings);
        } catch (error) {
          // A write can fail after the other buffer has already changed.
          previousCamera = undefined;
          previousSettings = undefined;
          throw error;
        }
        previousCamera = packedCamera;
        previousSettings = settings;
        project.encode(encoder, {parameters: undefined, buffers: bindings});
        frameRevision++;
      }
      if (thresholdChange) {
        previousThresholds = undefined;
        thresholdParameters.write(thresholds);
        previousThresholds = thresholds;
      }
      rasterize.encode(encoder, {parameters: undefined});
      if (reuseFrame) previousProjection = key;
      const current = ++revision;
      let pending: Promise<SplatRasterStatus> | undefined;
      function isCurrent() {
        return !destroyed && !device.isLost && current === revision;
      }
      function checkCurrent() {
        if (!isCurrent()) throw new Error('Splat raster result is no longer current');
      }
      return {
        width,
        height,
        cameraKind,
        opacity,
        density,
        count,
        validity,
        status,
        retain,
        frameRevision,
        revision,
        isCurrent,
        async readStatus() {
          checkCurrent();
          pending ??= gatherStatus().catch(error => {
            pending = undefined;
            throw error;
          });
          const result = await pending;
          checkCurrent();
          return result;
        }
      };
    }
    return {
      destroy,
      encode(encoder: CommandEncoder, input: SplatRasterInput) {
        return encode(encoder, input);
      },
      run(input: SplatRasterInput) {
        if (destroyed || device.isLost) throw new Error('Splat raster session unavailable');
        const encoder = device.createCommandEncoder();
        try {
          const result = encode(encoder, input, true);
          device.submit(encoder.finish());
          return result;
        } catch (error) {
          previousProjection = undefined;
          encoder.destroy();
          throw error;
        }
      }
    };
  } catch (error) {
    rollbackResources('Splat raster', [{destroy}], error);
  }
}

export const splatRasterPipeline = definePipeline<
  SplatRasterSetup,
  SplatRasterInput,
  SplatRasterResult
>({
  setupKey: ({
    width,
    height,
    rowCount,
    cameraKind,
    masked,
    tileSize,
    pairCapacity,
    maximumTileSplats
  }) => [
    width,
    height,
    rowCount,
    cameraKind,
    Boolean(masked),
    tileSize,
    pairCapacity,
    maximumTileSplats
  ],
  inputKey: input => [...frameKey(input), input.minimumAlpha, input.minimumOpacity],
  create: createSplatRasterSession
});

/** Subscribe to a resident projection or section. Styling a RasterMap leaves this pipeline alone. */
export function useSplatRaster({
  width,
  height,
  tileSize,
  pairCapacity,
  maximumTileSplats,
  mode,
  enabled,
  ...input
}: SplatRasterOptions) {
  const setup = {
    width,
    height,
    tileSize,
    pairCapacity,
    maximumTileSplats,
    cameraKind: input.camera.kind,
    rowCount: input.scene.rowCount,
    masked: Boolean(input.scene.mask)
  };
  return usePipeline(splatRasterPipeline, setup, input, {mode, enabled});
}
