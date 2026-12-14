// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphOperation,
  GPUGraphOperationLoweringContext,
  GPUGraphVectorView
} from '@luma.gl/graph/api';
import {GPUGeodesicDestination} from './gpu-geodesic-destination';
import {GPUGeodesicPairs} from './gpu-geodesic-pairs';

const GREAT_CIRCLE = {
  coordinateSpace: 'longitude-latitude',
  metric: 'great-circle',
  units: 'meters'
} as const;

// Preserve a single dispatch for packed columns. The contributor checks all chunk boundaries.
function getGeodesicRows<Format extends 'float32x2' | 'float32' | 'uint32'>(
  vector: GPUGraphVectorView<Format>
) {
  return vector.data.length === 1 ? vector.data[0] : vector;
}

const POSITION = {type: 'vector', format: 'float32x2'} as const;

/**
 * Great-circle distances in meters and midpoints in longitude/latitude degrees.
 * Bind aligned packed origins and targets with graph.add(gpuGreatCirclePairs, bindings).
 * The three outputs inherit the origins' row count and chunk layout. An approximation
 * flag of one marks a midpoint within 0.02 radians of an antipodal pair.
 */
export const gpuGreatCirclePairs = {
  type: 'great-circle-pairs',
  inputs: {origins: POSITION, targets: POSITION},
  outputs: {
    distances: {type: 'vector', format: 'float32', capacityLike: 'origins'},
    midpoints: {...POSITION, capacityLike: 'origins'},
    approximation: {type: 'vector', format: 'uint32', capacityLike: 'origins'}
  },
  lower<Parameters>(
    context: GPUGraphOperationLoweringContext<Parameters>,
    bindings: Readonly<Record<string, string>>,
    id: string
  ) {
    context.graph.add(
      new GPUGeodesicPairs({
        id,
        spatialContext: GREAT_CIRCLE,
        origins: getGeodesicRows(context.resolveVector<'float32x2'>(bindings['origins'])),
        targets: getGeodesicRows(context.resolveVector<'float32x2'>(bindings['targets'])),
        output: {
          distances: getGeodesicRows(context.resolveVector<'float32'>(bindings['distances'])),
          midpoints: getGeodesicRows(context.resolveVector<'float32x2'>(bindings['midpoints'])),
          status: {
            approximation: getGeodesicRows(
              context.resolveVector<'uint32'>(bindings['approximation'])
            )
          }
        }
      })
    );
  }
} as const satisfies GPUGraphOperation;

/**
 * Project each longitude/latitude origin along a bearing in degrees clockwise from north.
 * Distances are meters. Output longitude is continuous from the origin. The approximation
 * flag marks a nonzero trip ending near a pole, where the final bearing is poorly conditioned.
 */
export const gpuGreatCircleDestination = {
  type: 'great-circle-destination',
  inputs: {
    origins: POSITION,
    bearings: {type: 'vector', format: 'float32'},
    distances: {type: 'vector', format: 'float32'}
  },
  outputs: {
    destinations: {...POSITION, capacityLike: 'origins'},
    finalBearings: {type: 'vector', format: 'float32', capacityLike: 'origins'},
    approximation: {type: 'vector', format: 'uint32', capacityLike: 'origins'}
  },
  lower<Parameters>(
    context: GPUGraphOperationLoweringContext<Parameters>,
    bindings: Readonly<Record<string, string>>,
    id: string
  ) {
    context.graph.add(
      new GPUGeodesicDestination({
        id,
        spatialContext: GREAT_CIRCLE,
        origins: getGeodesicRows(context.resolveVector<'float32x2'>(bindings['origins'])),
        bearings: getGeodesicRows(context.resolveVector<'float32'>(bindings['bearings'])),
        distances: getGeodesicRows(context.resolveVector<'float32'>(bindings['distances'])),
        output: {
          destinations: getGeodesicRows(
            context.resolveVector<'float32x2'>(bindings['destinations'])
          ),
          finalBearings: getGeodesicRows(
            context.resolveVector<'float32'>(bindings['finalBearings'])
          ),
          status: {
            approximation: getGeodesicRows(
              context.resolveVector<'uint32'>(bindings['approximation'])
            )
          }
        }
      })
    );
  }
} as const satisfies GPUGraphOperation;
