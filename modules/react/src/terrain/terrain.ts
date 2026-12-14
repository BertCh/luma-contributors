// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {type CompiledGPUCommandGraph, GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUTerrainDerivativesParameterValues,
  GPU_TERRAIN_DERIVATIVES_PARAMETER_LENGTH,
  GPUTerrainDerivatives,
  type GPUTerrainDerivativesProps,
  type GPUTerrainDerivativesSettings
} from '@luma-contributors/analysis/gpu-terrain';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
import * as React from 'react';
import {type PipelineOptions, usePipeline} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import {createLeases, destroyResources, rollbackResources} from '../core/resources';
import {getRasterGridKey} from '../raster/recipe';
import {acquireColumn} from '../statistics/columns';

export type TerrainSetup = Pick<GPUTerrainDerivativesProps, 'cellSizeMode' | 'borderMode'> & {
  /** Immutable orthogonal grid. Axis-aligned columns must increase east. */
  grid: GPURasterMetadata;
  /** Optional sentinel for missing elevation samples. */
  noDataValue?: number;
};

export type TerrainInput = GPUTerrainDerivativesSettings & {
  /** One packed float32 per pixel. Replace CPU arrays on edits. GPU inputs are borrowed. */
  elevation: Float32Array | Buffer;
  /** Pin a borrowed input to the lifetime of this session and its map layers. */
  retainElevation?: () => () => void;
  /** Change to invalidate a GPU input written in place. */
  revision?: number;
};

export type TerrainOptions = TerrainSetup & TerrainInput & PipelineOptions;

export type TerrainResult = {
  /** Increments for each encoding, including an in-place update of the same buffers. */
  revision: number;
  grid: GPURasterMetadata;
  cellSizeMode: TerrainSetup['cellSizeMode'];
  noDataValue?: number;
  elevation: Buffer;
  /** Degrees from horizontal. */
  slope: Buffer;
  /** Downslope degrees clockwise from north. Flat cells have aspect -1. */
  aspect: Buffer;
  /** Intensity in [0, 1]. */
  hillshade: Buffer;
  /** False once a newer binding starts or the session retires. */
  isCurrent(): boolean;
  /** Keep these allocations alive through Deck layer replacement. */
  retain(): () => void;
};

export function validateBand(
  device: Device,
  width: number,
  height: number,
  values?: Float32Array | Buffer
) {
  const size = width * height * Float32Array.BYTES_PER_ELEMENT;
  if (device.type !== 'webgpu') throw new Error('Raster analysis requires WebGPU');
  if (
    !Number.isSafeInteger(width) ||
    !Number.isSafeInteger(height) ||
    width < 1 ||
    height < 1 ||
    size > device.limits.maxStorageBufferBindingSize
  ) {
    throw new RangeError(
      'Raster dimensions must be positive integers within the storage binding limit'
    );
  }
  if (!values) return;
  if (values.byteLength !== size) {
    throw new RangeError(`Raster requires ${width * height} packed float32 values`);
  }
  if (
    !(values instanceof Float32Array) &&
    (values.device !== device || values.destroyed || !(values.usage & Buffer.STORAGE))
  ) {
    throw new Error('Raster requires a live storage buffer on the same device');
  }
}

/** Compile a fixed grid once. Each submission updates eight parameters and reuses all bands. */
export async function createTerrainSession(
  device: Device,
  {grid, cellSizeMode, borderMode, noDataValue}: TerrainSetup
) {
  const {width, height} = grid;
  validateBand(device, width, height);
  const [columnEast, rowEast, , columnNorth] = grid.affine;
  if (columnEast < 0 && rowEast === 0 && columnNorth === 0) {
    throw new RangeError(
      'Terrain requires axis-aligned columns to increase east for compass aspect'
    );
  }
  if (device.isLost) throw new Error('Terrain session unavailable on this device');
  const byteLength = width * height * Float32Array.BYTES_PER_ELEMENT;
  const graph = new GPUCommandGraph(device, {id: 'terrain'});
  const owned: Buffer[] = [];
  let current: ReturnType<typeof acquireElevation> | undefined;
  let compiled: CompiledGPUCommandGraph | undefined;
  let parameters: GPUParameterBuffer<'float32'> | undefined;
  let destroyed = false;
  let encoding = false;
  const outputLeases = createLeases('Terrain outputs', () => destroyResources('Terrain', owned));
  // Deck can draw an old band between a source switch and its next layer update.
  // Retain that particular input alongside the shared output allocations.
  function acquireElevation({elevation, retainElevation}: TerrainInput) {
    validateBand(device, width, height, elevation);
    if (
      !(elevation instanceof Float32Array) &&
      owned.some(output => output.handle === elevation.handle)
    ) {
      throw new Error('Terrain elevation must not alias a derivative output');
    }
    const lease = acquireColumn(device, elevation, width * height);
    let releaseElevation: (() => void) | undefined;
    try {
      releaseElevation = retainElevation?.();
    } catch (error) {
      rollbackResources('Terrain elevation', [{destroy: lease.release}], error, 'retain');
    }
    const inputLeases = createLeases('Terrain elevation', () =>
      destroyResources('Terrain elevation', [
        ...(releaseElevation ? [{destroy: releaseElevation}] : []),
        {destroy: lease.release}
      ])
    );
    function retain() {
      const releaseOutputs = outputLeases.retain();
      let releaseInput: () => void;
      try {
        releaseInput = inputLeases.retain();
      } catch (error) {
        rollbackResources('Terrain bands', [{destroy: releaseOutputs}], error, 'retain');
      }
      let held = true;
      return () => {
        if (!held) return;
        held = false;
        destroyResources('Terrain bands', [{destroy: releaseOutputs}, {destroy: releaseInput}]);
      };
    }
    return {
      elevation,
      retainElevation,
      buffer: lease.buffer,
      retain,
      releaseInput: inputLeases.release
    };
  }
  function destroy() {
    if (destroyed) return;
    if (encoding) throw new Error('Terrain cannot retire during encoding');
    destroyed = true;
    const input = current;
    current = undefined;
    destroyResources('Terrain', [
      {destroy: outputLeases.release},
      ...(input ? [{destroy: input.releaseInput}] : []),
      ...(parameters ? [parameters] : []),
      compiled ?? graph
    ]);
  }
  function allocate(id: string) {
    const buffer = device.createBuffer({
      id,
      usage: Buffer.STORAGE | Buffer.COPY_SRC,
      byteLength
    });
    owned.push(buffer);
    return buffer;
  }
  function bind(id: string, buffer: Buffer) {
    const {byteLength, usage} = buffer;
    return graph.createDataView(graph.importBuffer({id, byteLength, usage}, buffer), {
      format: 'float32',
      length: width * height
    });
  }

  try {
    const input = graph.importBuffer({id: 'terrain-elevation', byteLength, usage: Buffer.STORAGE});
    const raster = graph.createDataView(input, {format: 'float32', length: width * height});
    const slope = allocate('terrain-slope');
    const aspect = allocate('terrain-aspect');
    const hillshade = allocate('terrain-hillshade');
    const controls = new GPUParameterBuffer(device, {
      id: 'terrain-parameters',
      format: 'float32',
      length: GPU_TERRAIN_DERIVATIVES_PARAMETER_LENGTH
    });
    parameters = controls;
    graph.add(
      new GPUTerrainDerivatives({
        grid,
        cellSizeMode,
        borderMode,
        elevation: makeGPURasterBand(raster, grid, {noDataValue}),
        parameters: controls.importToGraph(graph),
        output: {
          slope: bind('terrain-slope', slope),
          aspect: bind('terrain-aspect', aspect),
          hillshade: bind('terrain-hillshade', hillshade)
        }
      })
    );
    const executable = await graph.compileAsync();
    compiled = executable;
    if (device.isLost) throw new Error('Terrain session unavailable on this device');
    const packed = new Float32Array(GPU_TERRAIN_DERIVATIVES_PARAMETER_LENGTH);
    let revision = 0;
    let valid = false;
    let previous: GPUTerrainDerivativesSettings | undefined;
    /** Submit the encoder before reusing the session or releasing the input. */
    function encode(encoder: CommandEncoder, settings: TerrainInput): TerrainResult {
      if (destroyed || device.isLost || encoder.device !== device) {
        throw new Error('Terrain session unavailable on this encoder');
      }
      if (encoding) throw new Error('Terrain session is already encoding');
      encoding = true;
      valid = false;
      try {
        const {zFactor = 1, azimuthDegrees = 315, altitudeDegrees = 45} = settings;
        if (
          previous?.zFactor !== zFactor ||
          previous.azimuthDegrees !== azimuthDegrees ||
          previous.altitudeDegrees !== altitudeDegrees
        ) {
          const next = getGPUTerrainDerivativesParameterValues(settings, grid, packed);
          previous = undefined;
          controls.write(next);
          previous = {zFactor, azimuthDegrees, altitudeDegrees};
        }
        if (
          current?.elevation !== settings.elevation ||
          current.retainElevation !== settings.retainElevation
        ) {
          const previousInput = current;
          current = acquireElevation(settings);
          previousInput?.releaseInput();
        }
        const {buffer: source, retain} = current;
        if (source.destroyed) throw new Error('Terrain elevation has been released');
        executable.encode(encoder, {parameters: undefined, buffers: {[input.id]: source}});
        const resultRevision = ++revision;
        valid = true;
        return {
          revision: resultRevision,
          grid,
          cellSizeMode,
          noDataValue,
          elevation: source,
          slope,
          aspect,
          hillshade,
          isCurrent: () => valid && !destroyed && !device.isLost && resultRevision === revision,
          retain
        };
      } finally {
        encoding = false;
      }
    }
    return {
      destroy,
      encode,
      run(settings: TerrainInput): TerrainResult {
        const encoder = device.createCommandEncoder();
        try {
          const result = encode(encoder, settings);
          device.submit(encoder.finish());
          return result;
        } catch (error) {
          if (!encoding) valid = false;
          encoder.destroy();
          throw error;
        }
      }
    };
  } catch (error) {
    rollbackResources('Terrain', [{destroy}], error);
  }
}

export const terrainPipeline = definePipeline<TerrainSetup, TerrainInput, TerrainResult>({
  create: createTerrainSession,
  setupKey: ({grid, cellSizeMode, borderMode, noDataValue}) => [
    ...getRasterGridKey(grid),
    cellSizeMode ?? 'uniform',
    borderMode ?? 'one-sided',
    noDataValue
  ],
  inputKey: ({elevation, retainElevation, azimuthDegrees, altitudeDegrees, zFactor, revision}) => [
    elevation,
    retainElevation,
    azimuthDegrees ?? 315,
    altitudeDegrees ?? 45,
    zFactor ?? 1,
    revision
  ]
});

/** Drive GPU derivatives from scalar React controls without re-uploading the elevation band. */
export function useTerrainDerivatives(options: TerrainOptions) {
  const {
    grid,
    cellSizeMode,
    borderMode,
    noDataValue,
    elevation,
    retainElevation,
    azimuthDegrees,
    altitudeDegrees,
    zFactor,
    revision
  } = options;
  const setup = React.useMemo(
    () => ({grid, cellSizeMode, borderMode, noDataValue}),
    [grid, cellSizeMode, borderMode, noDataValue]
  );
  const input = React.useMemo(
    () => ({elevation, retainElevation, azimuthDegrees, altitudeDegrees, zFactor, revision}),
    [elevation, retainElevation, azimuthDegrees, altitudeDegrees, zFactor, revision]
  );
  return usePipeline(terrainPipeline, setup, input, options);
}
