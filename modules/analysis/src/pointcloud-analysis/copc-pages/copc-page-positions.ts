// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {COPCTileContent} from '@loaders.gl/tiles-3d/copc';
import {getArrowFixedSizeListValues} from '@luma.gl/graph/arrow';
import {DataType, Precision, type FixedSizeList, type Float32, type Vector} from 'apache-arrow';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {isFiniteLASTriple, type LASCoordinateTriple} from '../las-columns/las-point-cloud-frame';

export type COPCUnprojectPosition = (position: LASCoordinateTriple) => readonly number[];

/** Undo the tile-local translation of a decoded loader batch, in source coordinate units. */
export function getCOPCNativePositions(
  id: string,
  content: COPCTileContent,
  unprojectPosition: COPCUnprojectPosition | undefined
): Float64Array {
  const {coordinateSystem, cartographicOrigin: inputOrigin, pointCount, data} = content;
  validateRequirement(
    id,
    isFiniteLASTriple(inputOrigin),
    'content.cartographicOrigin must contain exactly three finite coordinates'
  );
  const cartographicOrigin: LASCoordinateTriple = inputOrigin;
  validateRequirement(
    id,
    coordinateSystem === 'cartesian' || coordinateSystem === 'lnglat-offsets',
    'content.coordinateSystem must be cartesian or lnglat-offsets'
  );
  const positionColumn = data.getChild('POSITION');
  const type = positionColumn?.type;
  const hasPackedPositions =
    positionColumn &&
    DataType.isFixedSizeList(type) &&
    type.listSize === 3 &&
    DataType.isFloat(type.valueType) &&
    type.valueType.precision === Precision.SINGLE &&
    positionColumn.data.length > 0 &&
    positionColumn.data.every(chunk => chunk.nullCount === 0 && chunk.children[0]?.nullCount === 0);
  const positionRequirement =
    'content.data.POSITION must contain packed non-null float32 XYZ triples';
  validateRequirement(
    id,
    hasPackedPositions === true,
    positionRequirement,
    hasPackedPositions === null
      ? {
          code: 'REQUIREMENT',
          path: 'content.data.POSITION',
          received: null,
          expected: positionRequirement
        }
      : undefined
  );
  const offsets = getArrowFixedSizeListValues(positionColumn as Vector<FixedSizeList<Float32>>);
  validateRequirement(
    id,
    offsets instanceof Float32Array && offsets.length === pointCount * 3,
    'content.data.POSITION storage must contain exactly three float32 coordinates per point'
  );

  if (coordinateSystem === 'cartesian') {
    return Float64Array.from(
      offsets,
      (offset, component) => offset + cartographicOrigin[component % 3]
    );
  }

  validateRequirement(
    id,
    unprojectPosition !== undefined,
    'unprojectPosition must supply the inverse of the loader projection for lnglat-offsets'
  );
  const nativeOrigin = unprojectPosition([...cartographicOrigin]);
  validateRequirement(
    id,
    isFiniteLASTriple(nativeOrigin),
    'unprojectPosition must return three finite native coordinates for content.cartographicOrigin'
  );
  const nativeOriginHeight = nativeOrigin[2];
  const positions = new Float64Array(offsets.length);
  for (let component = 0; component < offsets.length; component += 3) {
    const nativePosition = unprojectPosition([
      offsets[component] + cartographicOrigin[0],
      offsets[component + 1] + cartographicOrigin[1],
      cartographicOrigin[2]
    ]);
    validateRequirement(
      id,
      isFiniteLASTriple(nativePosition),
      'unprojectPosition must return three finite native coordinates for every point'
    );
    positions[component] = nativePosition[0];
    positions[component + 1] = nativePosition[1];
    // The loader stores native Z offsets even when its horizontal offsets are in degrees.
    positions[component + 2] = offsets[component + 2] + nativeOriginHeight;
  }
  return positions;
}
