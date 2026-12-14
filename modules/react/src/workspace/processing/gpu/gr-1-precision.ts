// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapDataset, MapLayer} from '../../session';
import type {RasterGrid} from '../raster-grid';
import {getPreservedFieldSummary} from './gv-7-precision';

/** Row-major lattice indices survive publication, filtering and JSON round trips. */
type Float32Cells = Record<string, readonly number[]>;
export type BandPrecision = true | ReadonlySet<number> | undefined;
type GridLayout = Pick<
  RasterGrid,
  'width' | 'height' | 'spacing' | 'firstCenter' | 'float32Bands' | 'float32Cells'
>;

export function publishGridPrecision(
  dataset: MapDataset,
  layout: GridLayout,
  overwritten: readonly string[],
  float32Fields: readonly string[],
  inputLayer?: MapLayer,
  mixedFields?: Float32Cells
) {
  const {width, height, spacing, firstCenter} = layout;
  const float32Bands = [
    ...layout.float32Bands.filter(field => !overwritten.includes(field)),
    ...float32Fields
  ].sort();
  const float32Cells = {...layout.float32Cells};
  for (const field of overwritten) delete float32Cells[field];
  Object.assign(float32Cells, mixedFields);
  const entry = {
    label: 'grid',
    value: JSON.stringify({
      width,
      height,
      spacing,
      firstCenter,
      ...(float32Bands.length > 0 && {float32Bands}),
      ...(Object.keys(float32Cells).length > 0 && {float32Cells})
    })
  };
  const summary = [...(dataset.summary ?? [])];
  const inheritedFields = inputLayer?.summary?.filter(item => item.label === 'float32Fields');
  if (
    inputLayer &&
    inheritedFields?.length &&
    !summary.some(item => item.label === 'float32Fields')
  ) {
    // The validated layout supplies grid metadata. Retain any separate field declarations too.
    summary.push(
      ...(getPreservedFieldSummary({
        ...inputLayer,
        keys: inputLayer.keys.filter(field => !overwritten.includes(field)),
        summary: inheritedFields
      }) ?? [])
    );
  }
  dataset.summary = summary.some(item => item.label === entry.label)
    ? summary.map(item => (item.label === entry.label ? entry : item))
    : [...summary, entry];
  return dataset;
}
