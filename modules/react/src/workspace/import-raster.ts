// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GeoTIFFRasterImage} from '@loaders.gl/raster/geotiff/bundled';
import type {Bounds} from '../map/projection';
import {validateImportDimensions, type ImportPreview} from './import-preview';
import {gridPolygon} from './processing/raster-grid';

const MAXIMUM_CELLS = 65536;

/** Map the outer grid boundary, including the half-pixel offset on point registrations. */
function getTransform({fileDirectory, geoKeys}: GeoTIFFRasterImage) {
  const matrix = fileDirectory['ModelTransformation'] as ArrayLike<number> | undefined;
  const tie = fileDirectory['ModelTiepoint'] as ArrayLike<number> | undefined;
  const scale = fileDirectory['ModelPixelScale'] as ArrayLike<number> | undefined;
  const offset = geoKeys?.['GTRasterTypeGeoKey'] === 2 ? 0.5 : 0;
  let horizontal: number, vertical: number, skewX: number, skewY: number, left: number, top: number;
  if (matrix?.length === 16 && matrix[12] === 0 && matrix[13] === 0 && matrix[15] === 1) {
    horizontal = matrix[0];
    skewX = matrix[1];
    left = matrix[3];
    skewY = matrix[4];
    vertical = matrix[5];
    top = matrix[7];
  } else if (!matrix && tie?.length === 6 && scale?.length === 3) {
    horizontal = scale[0];
    vertical = -scale[1];
    skewX = skewY = 0;
    left = tie[3] - horizontal * tie[0];
    top = tie[4] - vertical * tie[1];
  } else {
    throw new Error('GeoTIFF needs a pixel scale and tie point or an affine transformation.');
  }
  const determinant = horizontal * vertical - skewX * skewY;
  if (!Number.isFinite(determinant) || determinant === 0)
    throw new Error('Invalid raster transformation.');
  return {
    northUp: skewX === 0 && skewY === 0 && horizontal > 0 && vertical < 0,
    toWorld(column: number, row: number) {
      return [
        left + (column - offset) * horizontal + (row - offset) * skewX,
        top + (column - offset) * skewY + (row - offset) * vertical
      ];
    },
    toPixel([east, north]: number[]) {
      return [
        Math.floor(offset + ((east - left) * vertical - (north - top) * skewX) / determinant),
        Math.floor(offset + ((north - top) * horizontal - (east - left) * skewY) / determinant)
      ];
    }
  };
}

function getBounds(
  width: number,
  height: number,
  project: (column: number, row: number) => number[]
): Bounds {
  let west = Infinity,
    east = -Infinity,
    north = -Infinity,
    south = Infinity;
  function include([longitude, latitude]: number[]) {
    west = Math.min(west, longitude);
    east = Math.max(east, longitude);
    south = Math.min(south, latitude);
    north = Math.max(north, latitude);
  }
  // Curved edges of projected scenes can extend beyond their four corners.
  for (let step = 0; step <= 64; step++) {
    include(project((width * step) / 64, 0));
    include(project((width * step) / 64, height));
    include(project(0, (height * step) / 64));
    include(project(width, (height * step) / 64));
  }
  if (
    !(west >= -180 && east <= 180 && west < east && south >= -90 && north <= 90 && south < north)
  ) {
    throw new Error('Raster lies outside longitude/latitude bounds. Check the source projection.');
  }
  return [west, south, east, north];
}

export async function previewRaster(image: GeoTIFFRasterImage): Promise<ImportPreview> {
  const {width, height, bands, crs, noData} = image;
  if (!crs) throw new Error('Use a georeferenced GeoTIFF with a declared EPSG code.');
  const transform = getTransform(image);
  const projection =
    crs === 'EPSG:4326'
      ? undefined
      : (await import('@math.gl/geospatial/projection')).projectionEngine.createProjection({
          from: crs,
          to: 'EPSG:4326'
        });
  const bounds = getBounds(width, height, (column, row) => {
    const position = transform.toWorld(column, row);
    return projection ? projection.projectSync(position) : position;
  });
  const [west, south, east, north] = bounds;
  if (projection && east - west > 180)
    throw new Error('Split the raster at the dateline before importing.');
  const factor = Math.max(
    1,
    Math.sqrt((width * height) / MAXIMUM_CELLS),
    width / MAXIMUM_CELLS,
    height / MAXIMUM_CELLS
  );
  const columns = Math.max(1, Math.floor(width / factor));
  const rows = Math.max(1, Math.floor(height / factor));
  const resampled = factor > 1 || Boolean(projection) || !transform.northUp;
  validateImportDimensions(columns * rows, bands.length);
  const fields = bands.map(({index, metadata, data}) => {
    const scale = Number(metadata?.['SCALE'] ?? metadata?.['scale'] ?? 1);
    const offset = Number(metadata?.['OFFSET'] ?? metadata?.['offset'] ?? 0);
    if (!Number.isFinite(scale) || !Number.isFinite(offset))
      throw new Error('Invalid scale or offset in band ' + (index + 1));
    const label = ['Band ' + (index + 1), metadata?.['DESCRIPTION'], metadata?.['UNITTYPE']]
      .filter(Boolean)
      .join(' · ');
    const isFloat32 = data instanceof Float32Array;
    const sentinel = noData !== null && isFloat32 ? Math.fround(noData) : noData;
    // Nearest-neighbor sampling keeps the stored value. Scale and offset use double arithmetic.
    return {
      data,
      scale,
      offset,
      label,
      sentinel,
      preservesFloat32: isFloat32 && scale === 1 && offset === 0
    };
  });
  let missing = 0;
  const features = Array.from({length: columns * rows}, (_, index) => {
    let pixel = index;
    if (resampled) {
      const center = [
        west + (((index % columns) + 0.5) * (east - west)) / columns,
        north - ((Math.floor(index / columns) + 0.5) * (north - south)) / rows
      ];
      const [column, row] = transform.toPixel(
        projection ? projection.unprojectSync(center) : center
      );
      pixel = column >= 0 && column < width && row >= 0 && row < height ? row * width + column : -1;
    }
    const properties: Record<string, number | null> = {};
    for (const {data, scale, offset, label, sentinel} of fields) {
      const raw = data[pixel];
      const value = raw === sentinel ? NaN : Number(raw) * scale + offset;
      if (!Number.isFinite(value)) missing++;
      properties[label] = Number.isFinite(value) ? value : null;
    }
    return {
      type: 'Feature' as const,
      geometry: gridPolygon(bounds, columns, rows, index),
      properties
    };
  });
  if (missing === features.length * fields.length)
    throw new Error('No valid raster samples. Check NoData and the grid extent.');
  const details = [
    'GeoTIFF · first image',
    crs,
    width + ' × ' + height,
    fields.length + ' bands',
    resampled ? 'Nearest neighbor → ' + columns + ' × ' + rows + ' · EPSG:4326' : 'Native cells',
    missing.toLocaleString() + ' missing values'
  ].join(' · ');
  const horizontalSpacing = (east - west) / columns;
  const verticalSpacing = (north - south) / rows;
  return {
    features,
    rejected: 0,
    issues: [],
    details,
    grid: {
      width: columns,
      height: rows,
      spacing: [horizontalSpacing, verticalSpacing],
      firstCenter: [west + horizontalSpacing / 2, north - verticalSpacing / 2],
      float32Bands: fields.filter(field => field.preservesFloat32).map(field => field.label)
    },
    confirmation: resampled ? 'Use the resampled grid for analysis' : undefined
  };
}

export async function importRaster(buffer: ArrayBuffer) {
  const {GeoTIFFRasterLoaderWithParser} = await import('@loaders.gl/raster/geotiff/raster-parser');
  const result = await GeoTIFFRasterLoaderWithParser.parse(buffer, {
    // Keep compressed rasters supported through the loaders.gl compatibility decoder.
    geotiff: {
      decoder: 'auto',
      imageIndices: [0],
      maxPixels: 16_000_000,
      maxDecodedBytes: 128 * 1024 * 1024
    }
  }).catch((error: unknown) => {
    if (
      error instanceof Error &&
      /Cannot find (?:package|module) ['"]geotiff['"]/.test(error.message)
    )
      throw new Error(
        'This GeoTIFF encoding requires the loaders.gl geotiff compatibility peer. Add geotiff to the consuming app or export an uncompressed GeoTIFF.',
        {cause: error}
      );
    throw error;
  });
  return previewRaster(result.images[0]);
}
