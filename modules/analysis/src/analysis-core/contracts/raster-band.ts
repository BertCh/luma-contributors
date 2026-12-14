// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPURasterBufferBand,
  GPURasterMetadata,
  GPURasterScalarFormat
} from '@luma.gl/graph/gpu-raster';
import type {GPUVerticalDatumMetadata} from './vertical-datum';
import {validateRequirement, validateSinglePackedView} from '../kernels/gpu-contributor-utils';

/** Optional band metadata for {@link makeGPURasterBand}. */
export type GPURasterBandOptions = {
  /** Band identifier. Defaults to `'band'`. */
  id?: string;
  /** Optional validity flags, one per pixel: zero rejects a sample. */
  validity?: GraphDataView<'uint32'>;
  /** Raw nodata value, compared before calibration. */
  noDataValue?: number;
  /** Calibration multiplier. Defaults to one. */
  scale?: number;
  /** Calibration offset. Defaults to zero. */
  offset?: number;
  /**
   * Vertical datum of height values, such as `'ellipsoidal'` or `'EPSG:5773'` (EGM96).
   * Descriptive only: operators compare declared datums and never convert. Absent means
   * undeclared; derived bands do not inherit it.
   */
  verticalDatum?: string;
};

/** An upstream buffer band with analysis-owned vertical datum metadata. */
export type GPURasterBufferBandWithDatum<Format extends GPURasterScalarFormat> =
  GPURasterBufferBand<Format> & GPUVerticalDatumMetadata;

/**
 * Borrowed elevation and validity views, with the producer's evidence for interpreting them.
 * The band and product carry the same declared datum. The grid is fixed at construction.
 * If a replay changes the affine, rebuild the product and any consumers using its grid before
 * interpreting the new contents.
 */
export type GPUElevationRaster<Status> = Readonly<{
  grid: Readonly<GPURasterMetadata>;
  band: Readonly<GPURasterBufferBandWithDatum<'float32'>>;
  status: Readonly<Status>;
}> &
  Readonly<GPUVerticalDatumMetadata>;

/**
 * Wraps a packed per-pixel view, typically the output of one contributor, as a buffer raster band
 * on `grid`, so it can feed the next contributor without a hand-written band literal. For
 * `GPUTerrainHeightAboveDrainage`, wrap `GPUTerrainFlow`'s `filledElevation` as the `elevation`
 * band and pass its `flowDirections` view directly as `flowDirections`.
 *
 * Borrows the grid-sized prefix when values or validity have spare capacity. No data is copied;
 * byte offsets and band metadata are preserved. Exact-sized views retain their identity.
 *
 * Values must be packed float32, sint32 or uint32; validity must be packed uint32.
 * @throws If a format is unsupported, either packed view is shorter than the grid, or graphs differ.
 */
export function makeGPURasterBand<Format extends GPURasterScalarFormat>(
  values: GraphDataView<Format>,
  grid: GPURasterMetadata,
  options: GPURasterBandOptions = {}
): GPURasterBufferBandWithDatum<Format> {
  const pixelCount = grid.width * grid.height;
  const id = options.id ?? 'band';
  const graph = values.buffer.graph as GPUCommandGraph;
  const borrowPrefix = <ViewFormat extends GPURasterScalarFormat>(
    view: GraphDataView<ViewFormat>,
    name: string,
    expectedFormats: readonly GPURasterScalarFormat[]
  ) => {
    validateSinglePackedView(view, expectedFormats, {id, contributor: id}, name);
    validateRequirement(
      id,
      view.length >= pixelCount,
      `${name} must hold at least one value per grid pixel`
    );
    validateRequirement(
      id,
      view.buffer.graph === graph,
      `${name} must belong to the same graph as values`
    );
    return view.length === pixelCount
      ? view
      : graph.createDataView(view.buffer, {
          format: view.format,
          byteOffset: view.byteOffset,
          length: pixelCount
        });
  };
  const boundedValues = borrowPrefix(values, 'values', ['float32', 'sint32', 'uint32']);
  const validity = options.validity
    ? borrowPrefix(options.validity, 'validity', ['uint32'])
    : undefined;
  return {
    id: options.id ?? 'band',
    format: values.format,
    storage: {kind: 'buffer', values: boundedValues},
    ...(validity ? {validity} : {}),
    ...(options.noDataValue !== undefined ? {noDataValue: options.noDataValue} : {}),
    ...(options.scale !== undefined ? {scale: options.scale} : {}),
    ...(options.offset !== undefined ? {offset: options.offset} : {}),
    ...(options.verticalDatum !== undefined ? {verticalDatum: options.verticalDatum} : {})
  } as GPURasterBufferBandWithDatum<Format>;
}
