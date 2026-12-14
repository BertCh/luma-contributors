// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGeometryKind} from '../map/projection';
import type {MapLayer} from './session';

/** A subset of a mixed layer can support operations that require a single geometry kind. */
export function getInputKind(layer: MapLayer, rows?: readonly number[]): MapLayer['kind'] {
  if (layer.kind !== 'mixed' || !rows?.length) return layer.kind;
  const first = getGeometryKind(layer.features[rows[0]]);
  return rows.every(row => getGeometryKind(layer.features[row]) === first) ? first : 'mixed';
}
