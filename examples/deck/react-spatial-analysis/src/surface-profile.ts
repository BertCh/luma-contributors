// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {readRasterProfile, type TerrainResult} from '@luma-contributors/react/terrain';

type SourceBand = 'variance' | 'canopy';
type TerrainBand = 'elevation' | 'slope' | 'aspect' | 'hillshade';
type ProfileBands = {
  source: Partial<Record<SourceBand, Buffer>> & {isCurrent(): boolean};
  terrain: Pick<TerrainResult, TerrainBand | 'isCurrent' | 'noDataValue'>;
};

export function readSurfaceProfile(
  result: ProfileBands,
  field: SourceBand | TerrainBand,
  sampling: Omit<Parameters<typeof readRasterProfile>[0], 'values' | 'isCurrent' | 'noDataValue'>
) {
  const source = field === 'variance' || field === 'canopy';
  const values = source ? result.source[field] : result.terrain[field];
  if (!values) throw new Error('The requested profile band is unavailable.');
  return readRasterProfile({
    ...sampling,
    values,
    isCurrent: source ? result.source.isCurrent : result.terrain.isCurrent,
    noDataValue: field === 'aspect' ? -1 : result.terrain.noDataValue
  });
}
