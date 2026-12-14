// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, CommandEncoder, Device} from '@luma.gl/core/api';
import {destroyResources, type OwnedResource, rollbackResources} from '../../../core/resources';
import type {TerrainInput, TerrainResult, TerrainSetup} from '../../../terrain/terrain';
import type {ToolValues} from '../types';
import type {WorkflowStep} from '../workflow-model';
import {readFloat32Buffer} from './pack';

export const surfaceLink = Symbol('workflow surface link');

type Surface = {grid: TerrainSetup['grid']; values: Buffer; retain(): () => void};
type Lighting = Pick<TerrainInput, 'azimuthDegrees' | 'altitudeDegrees' | 'zFactor'>;

/**
 * Encode one producer and geographic terrain on a single encoder, without mapping either.
 * The caller owns the producer session and must keep it alive through submission. Release
 * the result with destroy() after handing any longer-lived layers their own retain() lease.
 */
export async function runResidentTerrain<Result extends Surface>(
  device: Device,
  encode: (encoder: CommandEncoder) => Result,
  settings: Lighting = {},
  signal?: AbortSignal
) {
  signal?.throwIfAborted();
  const {createTerrainSession} = await import('../../../terrain/terrain');
  signal?.throwIfAborted();
  const encoder = device.createCommandEncoder();
  const owned: OwnedResource[] = [encoder];
  try {
    const source = encode(encoder);
    const session = await createTerrainSession(device, {
      grid: source.grid,
      cellSizeMode: 'geographic'
    });
    owned.push(session);
    signal?.throwIfAborted();
    const terrain = session.encode(encoder, {
      ...settings,
      elevation: source.values,
      retainElevation: source.retain
    });
    device.submit(encoder.finish());
    return {source, terrain, destroy: session.destroy};
  } catch (error) {
    rollbackResources('Linked terrain', owned, error, 'submission');
  }
}

export async function readTerrainBands(terrain: TerrainResult, signal: AbortSignal) {
  const size = terrain.grid.width * terrain.grid.height;
  const reads = [
    readFloat32Buffer(terrain.slope, signal, size),
    readFloat32Buffer(terrain.aspect, signal, size),
    readFloat32Buffer(terrain.hillshade, signal, size)
  ];
  try {
    const [slope, aspect, hillshade] = await Promise.all(reads);
    return {Slope: slope, Aspect: aspect, Hillshade: hillshade};
  } catch (error) {
    await Promise.allSettled(reads);
    throw error;
  }
}

export type SurfaceLink = {
  target: string;
  field: string;
  settings: Lighting;
  bands?: Awaited<ReturnType<typeof readTerrainBands>>;
};

/** Only full, unmodified bands can be passed directly to the next step. */
export function planSurfaceLink(
  step: WorkflowStep,
  values: ToolValues,
  next: WorkflowStep
): SurfaceLink | undefined {
  if (
    step.engine === 'CPU' ||
    next.engine === 'CPU' ||
    next.source !== step.id ||
    next.toolId !== 'terrain-derivatives'
  )
    return;
  let field: string;
  switch (step.toolId) {
    case 'idw-surface':
    case 'kriging-with-diagnostics':
      field = 'Estimate';
      break;
    case 'raster-fill':
      field = 'Filled';
      break;
    case 'raster-change':
      field = 'Change';
      break;
    case 'raster-focal':
      if (values['statistic'] === 'Relative position') return;
      field = 'Focal ' + String(values['statistic']).toLowerCase();
      break;
    case 'band-math':
      field = values['classify']
        ? 'Mask'
        : values['operation'] === 'normalizedDifference'
          ? 'Normalized difference'
          : 'Band result';
      break;
    default:
      return;
  }
  const {field: selected, noDataValue, azimuth = 315, altitude = 45, zFactor = 1} = next.values;
  if (
    selected !== field ||
    (noDataValue !== undefined && noDataValue !== '') ||
    typeof azimuth !== 'number' ||
    azimuth < 0 ||
    azimuth > 360 ||
    typeof altitude !== 'number' ||
    altitude < 0 ||
    altitude > 90 ||
    typeof zFactor !== 'number' ||
    zFactor < 0.000001 ||
    !Number.isFinite(Math.fround(zFactor))
  )
    return;
  return {
    target: next.id,
    field,
    settings: {azimuthDegrees: azimuth, altitudeDegrees: altitude, zFactor}
  };
}

/** Host history still needs both outputs. Read them only after both passes are submitted. */
export async function submitSurface<Result extends Surface>(
  link: SurfaceLink,
  device: Device,
  signal: AbortSignal,
  encode: (encoder: CommandEncoder) => Result
) {
  delete link.bands;
  const result = await runResidentTerrain(device, encode, link.settings, signal);
  let bands: NonNullable<SurfaceLink['bands']>;
  try {
    bands = await readTerrainBands(result.terrain, signal);
  } catch (error) {
    rollbackResources('Linked terrain', [result], error, 'readback');
  }
  destroyResources('Linked terrain', [result]);
  link.bands = bands;
  return result.source;
}
