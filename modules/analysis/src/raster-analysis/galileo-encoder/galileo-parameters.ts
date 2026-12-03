// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFieldSubset} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const GALILEO_ID = 'raster-galileo-encoder';
/** The published checkpoints store 8 × 8 spatial projection kernels. */
export const GALILEO_BASE_PATCH_SIZE = 8;
/** Both checkpoints have 24 temporal position entries. */
export const GALILEO_MAXIMUM_TIME_COUNT = 24;
/** Caps attention work and the standard WebGPU device's attention summary binding. */
export const GALILEO_MAXIMUM_TOKEN_COUNT = 1536;
/** Caps full-resolution pixel vectors to 48 MiB at Tiny's width. */
export const GALILEO_MAXIMUM_GRID_SIZE = 256;
/** Bounds the spatial phase and excludes underflowing pixel resolutions. */
export const GALILEO_MINIMUM_RESOLUTION_METERS = 0.001;
export const GALILEO_MAXIMUM_RESOLUTION_METERS = 1_000_000;
export const GALILEO_MONTH_COUNT = 12;
export const GALILEO_MLP_RATIO = 4;

/** The two published NASA Harvest Galileo encoder configurations. */
export type GalileoEncoderModel = 'nano' | 'tiny';

const MODELS = {
  nano: {embeddingWidth: 128, blockCount: 4, headCount: 8},
  tiny: {embeddingWidth: 192, blockCount: 12, headCount: 3}
} as const;

export function resolveGalileoModel(id: string, model: GalileoEncoderModel) {
  validateRequirement(id, model === 'nano' || model === 'tiny', 'model must be nano or tiny');
  return MODELS[model];
}

type GroupFamily = 'space_time' | 'space' | 'time' | 'static';

const DYNAMIC_WORLD_BANDS = [
  'DW_water',
  'DW_trees',
  'DW_grass',
  'DW_flooded_vegetation',
  'DW_crops',
  'DW_shrub_and_scrub',
  'DW_built',
  'DW_bare',
  'DW_snow_and_ice'
];
const WORLD_CEREAL_BANDS = [
  'WC_temporarycrops',
  'WC_maize',
  'WC_wintercereals',
  'WC_springcereals',
  'WC_irrigation'
];

const GROUPS = {
  S1: ['space_time', 0, ['VV', 'VH']],
  S2_RGB: ['space_time', 1, ['B2', 'B3', 'B4']],
  S2_Red_Edge: ['space_time', 2, ['B5', 'B6', 'B7']],
  S2_NIR_10m: ['space_time', 3, ['B8']],
  S2_NIR_20m: ['space_time', 4, ['B8A']],
  S2_SWIR: ['space_time', 5, ['B11', 'B12']],
  NDVI: ['space_time', 6, ['NDVI']],
  SRTM: ['space', 0, ['elevation', 'slope']],
  DW: ['space', 1, DYNAMIC_WORLD_BANDS],
  WC: ['space', 2, WORLD_CEREAL_BANDS],
  ERA5: ['time', 0, ['temperature_2m', 'total_precipitation_sum']],
  TC: ['time', 1, ['def', 'soil', 'aet']],
  VIIRS: ['time', 2, ['avg_rad']],
  LS: ['static', 0, ['b1']],
  location: ['static', 1, ['x', 'y', 'z']],
  DW_static: ['static', 2, DYNAMIC_WORLD_BANDS.map(name => `${name}_static`)],
  WC_static: ['static', 3, WORLD_CEREAL_BANDS.map(name => `${name}_static`)]
} as const satisfies Record<string, readonly [GroupFamily, number, readonly string[]]>;

export const GALILEO_CHANNEL_TENSORS = {
  space_time: {name: 's_t_channel_embed', count: 7},
  space: {name: 'sp_channel_embed', count: 3},
  time: {name: 't_channel_embed', count: 3},
  static: {name: 'st_channel_embed', count: 4}
} as const satisfies Record<GroupFamily, {name: string; count: number}>;

/** Checkpoint group names. Each group is supplied as a whole or omitted. */
export type GalileoEncoderGroup = keyof typeof GROUPS;

export const GALILEO_GROUP_NAMES = Object.freeze(Object.keys(GROUPS) as GalileoEncoderGroup[]);

function validateGalileoGroup(id: string, name: string): void {
  validateRequirement(
    id,
    Object.hasOwn(GROUPS, name),
    `groups.${name} must name a Galileo input group`
  );
}

export function getGalileoGroup(name: GalileoEncoderGroup) {
  const [family, channel, bandNames] = GROUPS[name];
  const spatial = family === 'space_time' || family === 'space';
  return {
    channel,
    channelTensor: GALILEO_CHANNEL_TENSORS[family].name,
    bandNames,
    spatial,
    temporal: family === 'space_time' || family === 'time',
    projection: `${family}_embed.${name}${spatial ? '.proj' : ''}`
  };
}

/** Returns the checkpoint's band order for a Galileo input group. */
export function getGalileoEncoderGroupBands(group: GalileoEncoderGroup): readonly string[] {
  validateGalileoGroup(GALILEO_ID, group);
  return Object.freeze([...getGalileoGroup(group).bandNames]);
}

export function captureGalileoGroupShapes<Band>(
  id: string,
  groups: Partial<Readonly<Record<GalileoEncoderGroup, readonly Band[]>>>,
  patchCount: number,
  patchSize: number,
  timeCount: number
) {
  validateRequirement(
    id,
    groups !== null && typeof groups === 'object',
    'groups must supply Galileo input bands'
  );
  for (const name of Object.keys(groups)) validateGalileoGroup(id, name);
  const suppliedGroups = captureConstructionFieldSubset(groups, GALILEO_GROUP_NAMES);
  let tokenCount = 0;
  const groupShapes = GALILEO_GROUP_NAMES.flatMap(name => {
    const supplied = suppliedGroups[name];
    if (supplied === undefined) return [];
    const group = getGalileoGroup(name);
    validateRequirement(id, Array.isArray(supplied), `groups.${name} must be an array of bands`);
    validateViewLength(id, `groups.${name}`, supplied, group.bandNames.length);
    const acquisitions = group.temporal ? timeCount : 1;
    const rows = (group.spatial ? patchCount : 1) * acquisitions;
    const elements = group.bandNames.length * (group.spatial ? patchSize ** 2 : 1);
    const bands: Band[] = [...supplied];
    const shape = {...group, name, bands, acquisitions, start: tokenCount, rows, elements};
    tokenCount += rows;
    return [shape];
  });
  validateCapacity(id, 'groups token count', tokenCount, 1, GALILEO_MAXIMUM_TOKEN_COUNT);
  return {groupShapes, tokenCount, hasTemporal: groupShapes.some(group => group.temporal)};
}

export function validateGalileoPatchSize(id: string, patchSize: number): void {
  validateCapacity(id, 'patchSize', patchSize, 1, GALILEO_BASE_PATCH_SIZE);
}

/** One float32 word for input ground resolution in meters per pixel, defaulting to 10. */
export function getGPURasterGalileoEncoderParameterValues(
  inputResolutionMeters = 10
): Float32Array {
  const rounded =
    typeof inputResolutionMeters === 'number' ? Math.fround(inputResolutionMeters) : NaN;
  validateRequirement(
    GALILEO_ID,
    rounded >= Math.fround(GALILEO_MINIMUM_RESOLUTION_METERS) &&
      rounded <= GALILEO_MAXIMUM_RESOLUTION_METERS,
    `inputResolutionMeters must be in [${GALILEO_MINIMUM_RESOLUTION_METERS}, ${GALILEO_MAXIMUM_RESOLUTION_METERS}] meters`
  );
  return new Float32Array([rounded]);
}
