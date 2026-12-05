// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUPointAttributeSample} from './gpu-point-attribute-sample';
import {
  MAXIMUM_POINT_ATTRIBUTE_PAIRS,
  MAXIMUM_POINT_ATTRIBUTE_POINTS,
  resolvePointAttributeSampleShape,
  type PointAttributeSampleShape
} from './point-attribute-sample-parameters';

export type PointAttributeSampleOperationProps = PointAttributeSampleShape & {
  pointCount: number;
  points: string;
  pointMap: string;
  normals: string;
  validity: string;
  inputComplete?: string;
  output: {
    positions: string;
    /** Axial camera-frame Z. */
    depth: string;
    /** Optional straight-line camera distance. */
    range?: string;
    normals: string;
    validity: string;
  };
  pairs?: {
    pairCount: number;
    indices: string;
    distance: string;
    validity: string;
  };
};

/** Point attributes and optional metric distances as a command operation in GPUGraph. */
export class GPUPointAttributeSampleOperation extends GPUContributorOperation {
  constructor(props: PointAttributeSampleOperationProps) {
    const {id, width, height, pixelOrigin, searchRadius} = resolvePointAttributeSampleShape(props);
    const {pointCount, points, pointMap, normals, validity, inputComplete, output, pairs} =
      captureConstructionFields(props, [
        'pointCount',
        'points',
        'pointMap',
        'normals',
        'validity',
        'inputComplete',
        'output',
        'pairs'
      ]);
    validateCapacity(id, 'pointCount', pointCount, 0, MAXIMUM_POINT_ATTRIBUTE_POINTS);
    validateRequirement(
      id,
      typeof output === 'object' && output !== null,
      'output must supply positions, depth, normals and validity graph names'
    );
    validateRequirement(
      id,
      pairs === undefined || (typeof pairs === 'object' && pairs !== null),
      'pairs must supply pairCount, indices, distance and validity when present'
    );
    const destination = captureConstructionFields(output, [
      'positions',
      'depth',
      'range',
      'normals',
      'validity'
    ]);
    const pairPorts =
      pairs && captureConstructionFields(pairs, ['pairCount', 'indices', 'distance', 'validity']);
    const inputs: Record<string, string> = {
      points,
      pointMap,
      sourceNormals: normals,
      sourceValidity: validity
    };
    const outputs: Record<string, GPUContributorOperationOutput> = {
      positions: {value: destination.positions, format: 'float32x3', length: pointCount},
      depth: {value: destination.depth, format: 'float32', length: pointCount},
      normals: {value: destination.normals, format: 'float32x3', length: pointCount},
      validity: {value: destination.validity, format: 'uint32', length: pointCount}
    };
    if (inputComplete !== undefined) inputs['inputComplete'] = inputComplete;
    if (destination.range !== undefined) {
      outputs['range'] = {value: destination.range, format: 'float32', length: pointCount};
    }
    if (pairPorts) {
      const {pairCount, indices, distance, validity: pairValidity} = pairPorts;
      validateCapacity(id, 'pairs.pairCount', pairCount, 0, MAXIMUM_POINT_ATTRIBUTE_PAIRS);
      inputs['pairIndices'] = indices;
      outputs['distance'] = {value: distance, format: 'float32', length: pairCount};
      outputs['pairValidity'] = {value: pairValidity, format: 'uint32', length: pairCount};
    }
    super({
      id,
      inputs,
      outputs,
      emptyOutputPorts: [
        'positions',
        'depth',
        'range',
        'normals',
        'validity',
        'distance',
        'pairValidity'
      ],
      createContributor: getView =>
        new GPUPointAttributeSample({
          id,
          grid: {width, height},
          pixelOrigin,
          searchRadius,
          points: getView('points', 'float32x2'),
          pointMap: getView('pointMap', 'float32x3'),
          normals: getView('sourceNormals', 'float32x3'),
          validity: getView('sourceValidity', 'uint32'),
          inputComplete:
            inputComplete === undefined ? undefined : getView('inputComplete', 'uint32'),
          output: {
            positions: getView<'float32x3'>('positions'),
            depth: getView<'float32'>('depth'),
            range: destination.range === undefined ? undefined : getView<'float32'>('range'),
            normals: getView<'float32x3'>('normals'),
            validity: getView<'uint32'>('validity')
          },
          pairs: pairPorts && {
            indices: getView('pairIndices', 'uint32x2'),
            distance: getView<'float32'>('distance'),
            validity: getView<'uint32'>('pairValidity')
          }
        })
    });
  }
}
