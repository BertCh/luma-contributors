// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {summarizeDistribution} from '../statistics/descriptive';
import type {MapStyle} from '../map/layers';
import type {MapLayer} from './session';

export type ReportSnapshot = {
  layer: MapLayer;
  layers: readonly MapLayer[];
  rows: readonly number[];
  credit?: string;
  comparison?: {
    field: string;
    encoding: MapLayer['encoding'];
    split: number;
    method?: MapStyle['method'];
  };
};

const METHODS = {
  equal: 'Equal interval',
  natural: 'Natural breaks',
  symmetric: 'Zero-centered',
  quantile: 'Quantile'
};

/** Keep the exact map colors and breaks. Recount classes over original, filtered indices. */
export function describeReport({layer, layers, rows, comparison, credit}: ReportSnapshot) {
  function describeField(
    field: string,
    encoding: MapLayer['encoding'],
    side: string,
    method = layer.style.method
  ) {
    const column = field && layer.columns.find(item => item.key === field);
    const summary = column ? summarizeDistribution(rows.map(row => column.values[row])) : null;
    const classes = encoding.classes.map(item => ({...item, count: 0}));
    for (const row of rows) classes[encoding.categories[row]].count++;
    return {
      side,
      label: field || 'Solid color',
      method: field ? METHODS[method] : 'Single symbol',
      classes,
      summary
    };
  }

  const shown = layers.filter(item => item.visible);
  const mapped = layer.visible && layer.style.opacity > 0;
  const swipe = mapped ? comparison : undefined;
  const fields = [describeField(layer.style.field, layer.encoding, swipe ? 'Left' : '')];
  if (swipe) fields.push(describeField(swipe.field, swipe.encoding, 'Right', swipe.method));

  const total = layer.count.toLocaleString('en-US');
  const count = rows.length.toLocaleString('en-US');
  const features = layer.count === 1 ? '1 feature' : total + ' features';
  const scope = rows.length === layer.count ? features : count + ' of ' + features;
  const status = !mapped
    ? 'Active layer hidden on map'
    : rows.length < layer.count
      ? 'Excluded features faded'
      : '';
  const credits = shown.map(item => item.name + (item.source ? ' — ' + item.source : ''));
  if (!layer.visible && layer.source) credits.push('Hidden layer — ' + layer.source);
  if (credit) credits.push('Basemap — ' + credit);

  return {
    scope,
    status,
    fields,
    split: swipe?.split,
    credits,
    mapped,
    layerCount: shown.length,
    caption: [layer.name, scope, status].filter(Boolean).join('  ·  ')
  };
}

export type ReportData = ReturnType<typeof describeReport>;
