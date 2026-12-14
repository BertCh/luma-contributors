// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {type CompiledGPUCommandGraph, GPUCommandGraph} from '@luma.gl/graph/api';
import {
  getGPUKrigingParameterValues,
  GPU_INVERSE_DISTANCE_WEIGHTING_PARAMETER_LENGTH,
  GPU_KRIGING_PARAMETER_LENGTH,
  GPUInverseDistanceWeighting,
  type GPUInverseDistanceWeightingProps,
  type GPUInverseDistanceWeightingSettings,
  GPUKriging,
  type GPUKrigingSettings
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
import {createLeases, destroyResources, rollbackResources} from '../core/resources';
import {validateGeographicInterpolationGrid} from '../raster/recipe';

type Bounds = readonly [number, number, number, number];

export type InterpolationSetup = {
  sampleCount: number;
  width: number;
  height: number;
  /** Outer cell edges, [west, south, east, north]. */
  bounds: Bounds;
  /** Inclusive sample index extent. Defaults to bounds. */
  indexBounds?: Bounds;
  indexGridSize?: readonly [number, number];
  maximumNeighborCount?: number;
  /** Use longitude/latitude degrees, wrapped great-circle distances in meters. */
  geographic?: boolean;
  /** Include a sample mask in the compiled bindings. */
  masked?: boolean;
  /** Kriging only. Compute leave-one-out predictions and variances at sample positions. */
  crossValidation?: boolean;
  /** Include raster invalid and unresolved counts as separate uint32 words. */
  diagnostics?: boolean;
};

type InterpolationInput<Settings> = {
  /** Tightly packed float32x2 sample positions and float32 observations. */
  positions: Buffer;
  values: Buffer;
  /** Tightly packed uint32, zero to exclude. Required only for masked sessions. */
  mask?: Buffer;
  settings: Omit<Settings, 'spatialContext'>;
  /** Increment after writing into an existing input to notify React. */
  revision?: number;
};
export type IDWInput = InterpolationInput<GPUInverseDistanceWeightingSettings>;
export type KrigingInput = InterpolationInput<GPUKrigingSettings>;

type InterpolationResult = {
  /** Immutable raster metadata for direct use by the terrain and raster pipelines. */
  grid: Readonly<ReturnType<typeof makeGPURasterMetadata>>;
  width: number;
  height: number;
  bounds: Bounds;
  /** North-up packed float32 raster. NaN marks missing predictions. */
  values: Buffer;
  revision: number;
  /** False once a newer binding starts or the session retires. */
  isCurrent(): boolean;
  /** Keep the buffers alive across layer replacement. The next run overwrites their contents. */
  retain(): () => void;
};
export type IDWResult = InterpolationResult & {counts: Buffer};
export type KrigingResult = InterpolationResult & {
  variance: Buffer;
  crossValidation?: {predictions: Buffer; variance: Buffer};
  status?: {invalidCount: Buffer; unresolvedCount: Buffer};
};

type InterpolationSession<Input, Result> = {
  run(input: Input): Result;
  /** Use once per submission. Submit before reusing the session or releasing bindings. */
  encode(encoder: CommandEncoder, input: Input): Result;
  destroy(): void;
};

type CommonProps = Omit<GPUInverseDistanceWeightingProps, 'output'>;
type Input = IDWInput | KrigingInput;

async function createSession<Frame extends Input, Auxiliary extends object>(
  device: Device,
  setup: InterpolationSetup,
  method: 'idw' | 'kriging',
  parameterLength: number,
  build: (
    graph: GPUCommandGraph,
    props: CommonProps,
    output: CommonProps['values'],
    auxiliary: Buffer,
    allocate: (id: string, length: number, usage: number) => Buffer,
    parameters: {target: Float32Array; write(): void}
  ) => {outputs: Auxiliary; updateParameters(settings: Frame['settings']): void}
): Promise<InterpolationSession<Frame, InterpolationResult & Auxiliary>> {
  if (device.type !== 'webgpu') throw new Error('Interpolation requires WebGPU');
  if (device.isLost) throw new Error('Interpolation session unavailable on this device');
  const {sampleCount, width, height, masked, geographic} = setup;
  const bounds: Bounds = Object.freeze([...setup.bounds] as const);
  const [west, south, east, north] = bounds;
  const cellCount = width * height;
  const maximumBytes = Math.min(
    device.limits.maxStorageBufferBindingSize,
    device.limits.maxBufferSize
  );
  if (
    ![sampleCount, width, height].every(value => Number.isSafeInteger(value) && value > 0) ||
    cellCount * 4 > maximumBytes ||
    sampleCount * 8 > maximumBytes
  ) {
    throw new RangeError(
      'Interpolation requires positive integer sampleCount, width and height within device storage limits'
    );
  }
  if (
    !bounds.every(Number.isFinite) ||
    !(west < east && south < north) ||
    (geographic && (west < -180 || east > 180 || south < -90 || north > 90))
  ) {
    throw new RangeError(
      'Interpolation requires ordered, finite bounds in the selected coordinate space'
    );
  }
  const grid = makeGPURasterMetadata({
    width,
    height,
    cellSize: [(east - west) / width, (north - south) / height],
    origin: [west, north],
    rowDirection: 'south'
  });
  if (geographic) validateGeographicInterpolationGrid(grid, method);
  Object.freeze(grid.affine);
  Object.freeze(grid);
  const graph = new GPUCommandGraph(device, {id: 'interpolation'});
  const owned: Buffer[] = [];
  const allocate = (id: string, length: number, usage: number) => {
    const buffer = device.createBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE | usage});
    owned.push(buffer);
    return buffer;
  };
  const input = <Format extends 'float32x2' | 'float32' | 'uint32'>(id: string, format: Format) => {
    const byteLength = sampleCount * (format === 'float32x2' ? 8 : 4);
    const slot = graph.importBuffer({id, byteLength, usage: Buffer.STORAGE});
    return graph.createDataView(slot, {format, length: sampleCount});
  };

  let compiled: CompiledGPUCommandGraph | undefined;
  let revision = 0;
  let valid = false;
  let destroyed = false;
  const {retain, release} = createLeases('Interpolation outputs', () =>
    destroyResources('Interpolation', owned)
  );
  function destroy() {
    if (destroyed) return;
    destroyed = true;
    destroyResources('Interpolation', [{destroy: release}, compiled ?? graph]);
  }

  try {
    const parameters = allocate('interpolation-settings', parameterLength, Buffer.COPY_DST);
    const target = new Float32Array(parameterLength);
    const previousParameters = new Float32Array(parameterLength);
    let parametersInitialized = false;
    function writeParameters() {
      if (
        !parametersInitialized ||
        target.some((value, index) => !Object.is(previousParameters[index], value))
      ) {
        // A failed upload may already have changed the device buffer.
        parametersInitialized = false;
        parameters.write(target);
        previousParameters.set(target);
        parametersInitialized = true;
      }
    }
    const values = allocate('interpolation-prediction', cellCount, Buffer.COPY_SRC | Buffer.VERTEX);
    const auxiliary = allocate(
      'interpolation-diagnostic',
      cellCount,
      Buffer.COPY_SRC | Buffer.VERTEX
    );
    const side = Math.ceil(Math.sqrt(sampleCount / 4));
    const {updateParameters, outputs} = build(
      graph,
      {
        grid,
        indexBounds: setup.indexBounds ?? bounds,
        indexGridSize: setup.indexGridSize ?? [side, side],
        maximumNeighborCount: setup.maximumNeighborCount,
        spatialContext: geographic
          ? {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
          : undefined,
        longitudeSearch: geographic ? 'wrapped' : 'clipped',
        positions: input('positions', 'float32x2'),
        values: input('values', 'float32'),
        mask: masked ? input('mask', 'uint32') : undefined,
        parameters: bind(graph, parameters, 'float32')
      },
      bind(graph, values, 'float32'),
      auxiliary,
      allocate,
      {target, write: writeParameters}
    );
    const executable = await graph.compileAsync();
    compiled = executable;
    if (device.isLost) throw new Error('Interpolation session unavailable on this device');
    function check(name: string, buffer: Buffer, previous: Buffer | undefined, length: number) {
      if (
        !buffer ||
        buffer.destroyed ||
        (buffer !== previous &&
          (buffer.device !== device ||
            !(buffer.usage & Buffer.STORAGE) ||
            buffer.byteLength < length * 4 ||
            owned.some(output => output.handle === buffer.handle)))
      ) {
        throw new Error(
          `Interpolation ${name} requires a live, non-aliasing STORAGE buffer of at least ${length * 4} bytes on this device`
        );
      }
    }
    let previousPositions: Buffer | undefined;
    let previousObservations: Buffer | undefined;
    let previousMask: Buffer | undefined;
    function encode(encoder: CommandEncoder, frame: Frame) {
      if (destroyed || device.isLost || encoder.device !== device)
        throw new Error('Interpolation session unavailable on this encoder');
      valid = false;
      const {positions, values: observations, mask, settings} = frame;
      if (Boolean(masked) !== Boolean(mask))
        throw new Error('Interpolation mask must match masked setup');
      check('positions', positions, previousPositions, 2 * sampleCount);
      check('values', observations, previousObservations, sampleCount);
      if (mask) check('mask', mask, previousMask, sampleCount);
      previousPositions = positions;
      previousObservations = observations;
      previousMask = mask;
      updateParameters(settings);
      executable.encode(encoder, {
        parameters: undefined,
        buffers: {positions, values: observations, ...(mask && {mask})}
      });
      const resultRevision = ++revision;
      valid = true;
      return {
        grid,
        width,
        height,
        bounds,
        values,
        retain,
        revision: resultRevision,
        isCurrent: () => valid && !destroyed && !device.isLost && resultRevision === revision,
        ...outputs
      };
    }
    return {
      encode,
      run(frame) {
        const encoder = device.createCommandEncoder();
        try {
          const result = encode(encoder, frame);
          device.submit(encoder.finish());
          return result;
        } catch (error) {
          valid = false;
          rollbackResources('Interpolation', [encoder], error, 'run');
        }
      },
      destroy
    };
  } catch (error) {
    rollbackResources('Interpolation', [{destroy}], error);
  }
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

function validateSearchRadius(searchRadius: number) {
  if (!(searchRadius >= 0)) throw new RangeError('Interpolation searchRadius must be nonnegative');
}

export function createIDWSession(
  device: Device,
  setup: InterpolationSetup
): Promise<InterpolationSession<IDWInput, IDWResult>> {
  return createSession<IDWInput, {counts: Buffer}>(
    device,
    setup,
    'idw',
    GPU_INVERSE_DISTANCE_WEIGHTING_PARAMETER_LENGTH,
    (graph, props, values, counts, _allocate, parameters) => {
      const contributor = new GPUInverseDistanceWeighting({
        ...props,
        output: {values, counts: bind(graph, counts, 'uint32')}
      });
      graph.add(contributor);
      let previous: Required<IDWInput['settings']> | undefined;
      return {
        outputs: {counts},
        updateParameters({
          searchRadius,
          neighborCount = 0,
          minimumNeighborCount = 1,
          power = 2,
          taper = 'none'
        }) {
          if (
            previous &&
            previous.searchRadius === searchRadius &&
            previous.neighborCount === neighborCount &&
            previous.minimumNeighborCount === minimumNeighborCount &&
            Object.is(previous.power, power) &&
            previous.taper === taper
          )
            return;
          validateSearchRadius(searchRadius);
          const normalized = {searchRadius, neighborCount, minimumNeighborCount, power, taper};
          contributor.getParameterValues(
            {...normalized, spatialContext: props.spatialContext},
            props.grid,
            parameters.target
          );
          previous = undefined;
          parameters.write();
          previous = normalized;
        }
      };
    }
  );
}

export function createKrigingSession(
  device: Device,
  setup: InterpolationSetup
): Promise<InterpolationSession<KrigingInput, KrigingResult>> {
  return createSession<
    KrigingInput,
    Pick<KrigingResult, 'variance' | 'crossValidation' | 'status'>
  >(
    device,
    setup,
    'kriging',
    GPU_KRIGING_PARAMETER_LENGTH,
    (graph, props, values, variance, allocate, parameters) => {
      const crossValidation = setup.crossValidation
        ? {
            predictions: allocate('kriging-validation', setup.sampleCount, Buffer.COPY_SRC),
            variance: allocate('kriging-validation-variance', setup.sampleCount, Buffer.COPY_SRC)
          }
        : undefined;
      const status = setup.diagnostics
        ? {
            invalidCount: allocate('kriging-invalid-count', 1, Buffer.COPY_SRC),
            unresolvedCount: allocate('kriging-unresolved-count', 1, Buffer.COPY_SRC)
          }
        : undefined;
      const contributor = new GPUKriging({
        ...props,
        output: {
          values,
          variance: bind(graph, variance, 'float32'),
          status: status && {
            invalidCount: bind(graph, status.invalidCount, 'uint32'),
            unresolvedCount: bind(graph, status.unresolvedCount, 'uint32')
          },
          ...(crossValidation && {
            crossValidationPrediction: bind(graph, crossValidation.predictions, 'float32'),
            crossValidationVariance: bind(graph, crossValidation.variance, 'float32')
          })
        }
      });
      graph.add(contributor);
      let previous: Required<KrigingInput['settings']> | undefined;
      return {
        outputs: {variance, crossValidation, status},
        updateParameters({
          searchRadius,
          neighborCount = contributor.maximumNeighborCount,
          minimumNeighborCount = 3,
          variogram: {model, nugget, sill, range}
        }) {
          if (
            previous &&
            previous.searchRadius === searchRadius &&
            previous.neighborCount === neighborCount &&
            previous.minimumNeighborCount === minimumNeighborCount &&
            previous.variogram.model === model &&
            previous.variogram.nugget === nugget &&
            previous.variogram.sill === sill &&
            previous.variogram.range === range
          )
            return;
          validateSearchRadius(searchRadius);
          if (neighborCount < 1 || neighborCount > contributor.maximumNeighborCount) {
            throw new RangeError(
              `Kriging neighborCount must be between 1 and ${contributor.maximumNeighborCount}`
            );
          }
          const normalized = {
            searchRadius,
            neighborCount,
            minimumNeighborCount,
            variogram: {model, nugget, sill, range}
          };
          getGPUKrigingParameterValues(
            {...normalized, spatialContext: props.spatialContext},
            props.grid,
            parameters.target
          );
          previous = undefined;
          parameters.write();
          previous = normalized;
        }
      };
    }
  );
}
