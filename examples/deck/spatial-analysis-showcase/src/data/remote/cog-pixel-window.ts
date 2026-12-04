// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  NumericRasterData,
  RasterAffineTransform,
  RasterBandMetadata,
  RasterSourceMetadata
} from '@loaders.gl/core/loader-utils';
import type {
  TiffSourceDecoder,
  TiffSourceImage
} from '@loaders.gl/raster/geotiff/lib/tiff/tiff-source-decoder';
import type {CogLevel, CogWindowPlan} from './cog-native-window';
import {makeCogPayload, translateCogTransform, validateCogDecodedBytes} from './cog-window-raster';

type CogPixelMetadata = RasterSourceMetadata & {bands: RasterBandMetadata[]};

/** Map the loaders.gl pixel decoder's metadata for IFDs without a native matrix. */
export async function describeCogPixels(
  decoder: TiffSourceDecoder,
  signal?: AbortSignal,
  referenceMetadata?: RasterSourceMetadata
) {
  const imageCount = await decoder.getImageCount();
  const images: TiffSourceImage[] = [];
  for (let index = 0; index < imageCount; index++) {
    signal?.throwIfAborted();
    images.push(await decoder.getImage(index));
  }
  const base = images[0];
  if (!base) throw new Error('COG contains no TIFF images');
  const geoKeys = base.getGeoKeys();
  const crs = getCogCrs(base);
  const baseTransform = getRawTransform(base);
  const width = base.getWidth();
  const height = base.getHeight();
  const noData = referenceMetadata?.noData ?? base.getGDALNoData();
  const bands = referenceMetadata?.bands ?? describeBands(base, noData);
  if (!bands.length) throw new Error('COG contains no raster bands');
  const metadata: CogPixelMetadata = {
    width,
    height,
    bandCount: bands.length,
    bands,
    noData,
    dtype: bands[0].dtype,
    crs
  };
  const levels: CogLevel[] = images.map((image, index) => {
    const imageWidth = image.getWidth();
    const imageHeight = image.getHeight();
    if (![imageWidth, imageHeight].every(value => Number.isSafeInteger(value) && value > 0))
      throw new Error(`COG image ${index} must have positive integer dimensions`);
    const ownTransform = getRawTransform(image);
    const transform =
      ownTransform ??
      translateCogTransform(baseTransform, 0, 0, width / imageWidth, height / imageHeight);
    const point =
      (image.getGeoKeys()?.['GTRasterTypeGeoKey'] ?? geoKeys?.['GTRasterTypeGeoKey']) === 2;
    if (point && transform) {
      // An inherited transform shares the base corner. An independent IFD has its own spacing.
      const reference = ownTransform ?? baseTransform!;
      transform[2] -= (reference[0] + reference[1]) / 2;
      transform[5] -= (reference[3] + reference[4]) / 2;
    }
    const {NewSubfileType, SubfileType} = image.fileDirectory;
    return {
      index,
      width: imageWidth,
      height: imageHeight,
      transform,
      reduced: !(NewSubfileType & 4) && (Boolean(NewSubfileType & 1) || SubfileType === 2),
      resolution: transform && [
        Math.hypot(transform[0], transform[3]),
        Math.hypot(transform[1], transform[4])
      ]
    };
  });
  return {
    levels,
    images,
    getMetadata(index: number): CogPixelMetadata {
      if (index === 0) return metadata;
      const image = images[index];
      const levelBands = describeBands(image, image.getGDALNoData() ?? noData, bands);
      return {
        ...metadata,
        crs: getCogCrs(image) ?? crs,
        bandCount: levelBands.length,
        bands: levelBands,
        dtype: levelBands[0].dtype
      };
    }
  };
}

export async function readCogPixels(
  images: TiffSourceImage[],
  metadata: CogPixelMetadata,
  plan: CogWindowPlan,
  selection: number[],
  signal?: AbortSignal
): Promise<NumericRasterData> {
  const image = images[plan.index];
  const bands = metadata.bands;
  const selectedBands = selection.map(index => {
    const band = bands[index];
    if (!band) throw new Error(`overview ${plan.index} does not contain band ${index}`);
    return band;
  });
  const window = [...plan.clippedWindow!];
  const [left, top, right, bottom] = window;
  const width = right - left;
  const height = bottom - top;
  const blockWidth = image.getTileWidth();
  const blockHeight = image.getTileHeight();
  const blockCells =
    blockWidth *
    blockHeight *
    (Math.ceil(right / blockWidth) - Math.floor(left / blockWidth)) *
    (Math.ceil(bottom / blockHeight) - Math.floor(top / blockHeight));
  validateCogDecodedBytes(bands, blockCells + width * height);
  const decoded = await image.readRasters({window, samples: selection, interleave: false, signal});
  signal?.throwIfAborted();
  if (
    !Array.isArray(decoded) ||
    decoded.width !== width ||
    decoded.height !== height ||
    decoded.length !== selection.length ||
    decoded.some(plane => plane.length !== width * height)
  )
    throw new Error('Invalid COG native pixel payload');

  const maskImage = images.find(
    candidate =>
      candidate.fileDirectory.NewSubfileType & 4 &&
      candidate.getWidth() === plan.width &&
      candidate.getHeight() === plan.height
  );
  const payload = makeCogPayload({
    metadata,
    plan,
    bands: selectedBands,
    data: decoded,
    width,
    height,
    transform: translateCogTransform(plan.transform, left, top)
  });
  if (maskImage) {
    const maskBlockWidth = maskImage.getTileWidth();
    const maskBlockHeight = maskImage.getTileHeight();
    const maskBlockCells =
      maskBlockWidth *
      maskBlockHeight *
      (Math.ceil(right / maskBlockWidth) - Math.floor(left / maskBlockWidth)) *
      (Math.ceil(bottom / maskBlockHeight) - Math.floor(top / maskBlockHeight));
    validateCogDecodedBytes([{index: 0, dtype: 'uint8'}], maskBlockCells + width * height);
    const mask = await maskImage.readRasters({window, samples: [0], interleave: true, signal});
    signal?.throwIfAborted();
    if (Array.isArray(mask) || mask.length !== width * height)
      throw new Error('Invalid COG native mask payload');
    payload.validityMasks = [
      {data: Uint8Array.from(mask, value => Number(value !== 0)), width, height}
    ];
  }
  return payload;
}

function getCogCrs(image: TiffSourceImage): RasterSourceMetadata['crs'] {
  const geoKeys = image.getGeoKeys();
  const code = geoKeys?.['ProjectedCSTypeGeoKey'] ?? geoKeys?.['GeographicTypeGeoKey'];
  return typeof code === 'number' && code > 0 && code !== 32767 ? `EPSG:${code}` : undefined;
}

function getRawTransform(image: TiffSourceImage): RasterAffineTransform | undefined {
  const {
    ModelTransformation: matrix,
    ModelTiepoint: tiepoint,
    ModelPixelScale: scale
  } = image.fileDirectory;
  const transform: RasterAffineTransform | undefined = matrix
    ? [matrix[0], matrix[1], matrix[3], matrix[4], matrix[5], matrix[7]]
    : tiepoint && scale
      ? [
          scale[0],
          0,
          tiepoint[3] - tiepoint[0] * scale[0],
          0,
          -scale[1],
          tiepoint[4] + tiepoint[1] * scale[1]
        ]
      : undefined;
  return transform?.every(Number.isFinite) ? transform : undefined;
}

function describeBands(
  image: TiffSourceImage,
  noData: number | null,
  referenceBands: readonly RasterBandMetadata[] = []
): RasterBandMetadata[] {
  const count = image.getSamplesPerPixel();
  const extraSamples = image.fileDirectory.ExtraSamples;
  return Array.from({length: count}, (_, index) => {
    const format = image.getSampleFormat(index);
    const bits = image.getBitsPerSample(index);
    let dtype: RasterBandMetadata['dtype'] | undefined;
    if (format === 1 && bits > 0 && bits <= 32)
      dtype = bits <= 8 ? 'uint8' : bits <= 16 ? 'uint16' : 'uint32';
    if (format === 2)
      dtype = bits === 8 ? 'int8' : bits === 16 ? 'int16' : bits === 32 ? 'int32' : undefined;
    if (format === 3)
      dtype = bits === 16 || bits === 32 ? 'float32' : bits === 64 ? 'float64' : undefined;
    if (!dtype)
      throw new Error(`Unsupported COG band ${index} sample format ${format} with ${bits} bits`);
    const extra = extraSamples?.[index - (count - extraSamples.length)];
    const declaration = image.getGDALMetadata(index);
    const reference = referenceBands[index];
    return {
      ...reference,
      index,
      dtype,
      noData,
      scale: getFiniteNumber(declaration?.['SCALE']) ?? reference?.scale,
      offset: getFiniteNumber(declaration?.['OFFSET']) ?? reference?.offset,
      colorInterpretation:
        extra === 1 || extra === 2
          ? 'alpha'
          : extra === 0
            ? 'undefined'
            : reference?.colorInterpretation,
      alphaMode:
        extra === 1
          ? 'premultiplied'
          : extra === 2
            ? 'straight'
            : extra === undefined
              ? reference?.alphaMode
              : undefined
    };
  });
}

function getFiniteNumber(value: unknown): number | undefined {
  if (typeof value !== 'string' && typeof value !== 'number') return undefined;
  const number = Number(value);
  return Number.isFinite(number) ? number : undefined;
}
