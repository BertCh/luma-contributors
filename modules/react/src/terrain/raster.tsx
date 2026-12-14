// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {BitmapLayer} from '@deck.gl/react/layers';
import * as React from 'react';
import {getAnalysisLayerId, useRetainedAnalysis} from '../cartography/retained';
import {getRasterLayerProps, type RasterLayerProps, type RasterMapProps} from './layer';
import type {TerrainResult} from './terrain';

export type {RasterMapProps} from './layer';

/** Paint a GPU band with nearest-cell sampling. Domain and palette changes update uniforms. */
export function RasterMap(props: RasterMapProps) {
  const generatedId = React.useId();
  const retain = useRetainedAnalysis(props.retain);
  const [left, bottom, right, top] = props.bounds;
  const bounds = React.useMemo<[number, number, number, number]>(
    () => [left, bottom, right, top],
    [left, bottom, right, top]
  );
  return (
    <BitmapLayer<RasterLayerProps>
      {...getRasterLayerProps({
        ...props,
        bounds,
        retain,
        id: getAnalysisLayerId(props.id ?? generatedId, 'raster')
      })}
    />
  );
}

export type TerrainMapProps = Pick<
  RasterMapProps,
  'bounds' | 'id' | 'opacity' | 'palette' | 'imageCoordinateSystem'
> & {result: TerrainResult} & (
    | {band: 'elevation'; domain: readonly [number, number]}
    | {band?: 'slope' | 'aspect' | 'hillshade'; domain?: readonly [number, number]}
  );

/** Show a computed band or the input DEM. Switching bands never schedules computation. */
export function TerrainMap({
  result,
  band = 'hillshade',
  domain,
  palette,
  imageCoordinateSystem,
  ...props
}: TerrainMapProps) {
  const {width, height, affine} = result.grid;
  if (affine[1] !== 0 || affine[3] !== 0 || affine[0] <= 0) {
    throw new Error('TerrainMap requires axis-aligned cells with columns increasing east');
  }
  return (
    <RasterMap
      {...props}
      width={width}
      height={height}
      flipY={affine[4] > 0}
      values={result[band]}
      domain={domain ?? [0, band === 'aspect' ? 360 : band === 'slope' ? 90 : 1]}
      palette={
        palette ?? (band === 'aspect' ? 'aspect' : band === 'hillshade' ? 'grayscale' : 'terrain')
      }
      imageCoordinateSystem={
        imageCoordinateSystem ?? (result.cellSizeMode === 'geographic' ? 'lnglat' : 'default')
      }
      noDataValue={band === 'elevation' ? result.noDataValue : undefined}
      retain={result.retain}
    />
  );
}
