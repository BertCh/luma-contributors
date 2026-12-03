// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The backing panel of a chart inset or timeline strip over a raster map: two triangles in the theme
// background at 0.88, so a chart reads over any map and in both themes.

import type {RunBuffer, RunBuilder, RunLayer} from '../../../define-run';
import type {DemoTheme} from '../../../../demos/kit';

export type InsetRectangle = {x0: number; y0: number; x1: number; y1: number};
export type InsetBacking = {
  positions: RunBuffer;
  indices: RunBuffer;
  owners: RunBuffer;
  values: RunBuffer;
};

export function createInsetBacking(
  builder: RunBuilder,
  id: string,
  rectangle: InsetRectangle
): InsetBacking {
  return uploadChartBacking(builder, {id, rectangle, value: 1});
}

/** Uploads an independently owned chart quad using the caller's ID prefix and scalar value. */
export function uploadChartBacking(
  builder: Pick<RunBuilder, 'upload'>,
  {id, rectangle, value}: {id: string; rectangle: InsetRectangle; value: number}
) {
  return {
    positions: builder.upload(`${id}-positions`, 'float32x2', getRectangleCorners(rectangle)),
    indices: builder.upload(`${id}-indices`, 'uint32', Uint32Array.of(0, 1, 2, 0, 2, 3)),
    owners: builder.upload(`${id}-owners`, 'uint32', Uint32Array.of(0, 0)),
    values: builder.upload(`${id}-values`, 'float32', Float32Array.of(value))
  };
}

export function getRectangleCorners(rectangle: InsetRectangle): Float32Array {
  const {x0, y0, x1, y1} = rectangle;
  return Float32Array.of(x0, y0, x1, y0, x1, y1, x0, y1);
}

export function getInsetBackingLayer(backing: InsetBacking, theme: DemoTheme): RunLayer {
  return getChartBackingLayer(backing, {background: theme.background, context: true});
}

/** Draws a chart quad with the caller's background color and inputs-only visibility. */
export function getChartBackingLayer(
  backing: InsetBacking,
  {background, context}: {background: readonly number[]; context?: boolean}
): RunLayer {
  return {
    layer: 'polygons',
    ...(context === undefined ? {} : {context}),
    positions: backing.positions,
    indices: backing.indices,
    owners: backing.owners,
    values: backing.values,
    triangleCount: 2,
    color: [background[0], background[1], background[2], 0.88]
  };
}
