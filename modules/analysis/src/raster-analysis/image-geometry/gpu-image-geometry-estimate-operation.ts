// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureImageGeometryStatus,
  GPUImageGeometryEstimate,
  resolveImageGeometryShape,
  snapshotImageGeometryLayout,
  type GPUImageGeometryEstimateProps
} from './gpu-image-geometry-estimate';
import type {ImageGeometryWeightLayout} from './image-geometry-parameters';

type ImageGeometryBandPorts = {values: string; validity?: string};

export type ImageGeometryEstimateOperationProps = Pick<
  GPUImageGeometryEstimateProps,
  'id' | 'device' | 'grid' | 'model' | 'tokenBudget' | 'maximumIterations' | 'executionMode'
> & {
  image: readonly [ImageGeometryBandPorts, ImageGeometryBandPorts, ImageGeometryBandPorts];
  weights: {buffers: readonly string[]; layout: ImageGeometryWeightLayout};
  output: {
    pointMap: string;
    depth: string;
    /** Omit the graph value name to skip the normal head. */
    normals?: string;
    validity: string;
    fieldOfView: string;
    cameraBoundary: string;
    status: {
      complete: string;
      approximation: string;
      converged: string;
      iterationLimitReached: string;
      iterationCount: string;
    };
  };
};

/** MoGe-2 geometry and camera recovery as one command operation in GPUGraph. */
export class GPUImageGeometryEstimateOperation extends GPUContributorOperation {
  constructor(props: ImageGeometryEstimateOperationProps) {
    const shape = resolveImageGeometryShape(props);
    const {id, model, width, height, device, tokenBudget, maximumIterations, executionMode} = shape;
    const {image, weights, output} = captureConstructionFields(props, [
      'image',
      'weights',
      'output'
    ]);
    validateRequirement(
      id,
      Array.isArray(image) && image.length === 3,
      'image must supply three RGB graph ports'
    );
    const {buffers, layout: sourceLayout} = weights
      ? captureConstructionFields(weights, ['buffers', 'layout'])
      : {};
    validateRequirement(
      id,
      Array.isArray(buffers),
      'weights.buffers must supply shard graph names'
    );
    const layout = snapshotImageGeometryLayout(id, sourceLayout, model);
    validateViewLength(id, 'weights.buffers', buffers, layout.bufferLengths.length);
    validateRequirement(
      id,
      Boolean(output),
      'output must supply pointMap, depth, validity, fieldOfView, cameraBoundary and status'
    );
    const fields = captureConstructionFields(output, [
      'pointMap',
      'depth',
      'normals',
      'validity',
      'fieldOfView',
      'cameraBoundary',
      'status'
    ]);
    const {normals} = fields;
    const status = captureImageGeometryStatus(id, fields.status);
    const inputs: Record<string, string> = {};
    const bands = [0, 1, 2].map(index => {
      const source = image[index];
      validateRequirement(id, Boolean(source), `image[${index}] must supply a graph port`);
      const {values, validity} = captureConstructionFields(source, ['values', 'validity']);
      const valuePort = `image${index}`;
      const maskPort = validity === undefined ? undefined : `mask${index}`;
      inputs[valuePort] = values;
      if (maskPort !== undefined && validity !== undefined) inputs[maskPort] = validity;
      return {valuePort, maskPort};
    });
    const weightPorts = buffers.map((name, index) => {
      const port = `weight${index}`;
      inputs[port] = name;
      return port;
    });
    const pixels = width * height;
    super({
      id,
      inputs,
      outputs: {
        pointMap: {value: fields.pointMap, format: 'float32x3', length: pixels},
        depth: {value: fields.depth, format: 'float32', length: pixels},
        ...(normals === undefined
          ? {}
          : {normals: {value: normals, format: 'float32x3', length: pixels}}),
        validity: {value: fields.validity, format: 'uint32', length: pixels},
        fieldOfView: {value: fields.fieldOfView, format: 'float32x2', length: 1},
        cameraBoundary: {value: fields.cameraBoundary, format: 'uint32', length: 1},
        iterationCount: {value: status.iterationCount, format: 'uint32', length: 1},
        complete: {value: status.complete, format: 'uint32', length: 1},
        approximation: {value: status.approximation, format: 'uint32', length: 1},
        converged: {value: status.converged, format: 'uint32', length: 1},
        iterationLimitReached: {value: status.iterationLimitReached, format: 'uint32', length: 1}
      },
      createContributor: getView => {
        const band = (index: number): GPURasterBufferBand<'float32'> => {
          const {valuePort, maskPort} = bands[index];
          return {
            id: valuePort,
            format: 'float32',
            storage: {kind: 'buffer', values: getView(valuePort, 'float32')},
            validity: maskPort === undefined ? undefined : getView(maskPort, 'uint32')
          };
        };
        return new GPUImageGeometryEstimate({
          id,
          device,
          model,
          grid: {width, height},
          tokenBudget,
          maximumIterations,
          executionMode,
          image: [band(0), band(1), band(2)],
          weights: {layout, buffers: weightPorts.map(port => getView(port, 'float32'))},
          output: {
            pointMap: getView<'float32x3'>('pointMap'),
            depth: getView<'float32'>('depth'),
            ...(normals === undefined ? {} : {normals: getView('normals', 'float32x3')}),
            validity: getView<'uint32'>('validity'),
            fieldOfView: getView<'float32x2'>('fieldOfView'),
            cameraBoundary: getView<'uint32'>('cameraBoundary'),
            status: {
              complete: getView<'uint32'>('complete'),
              approximation: getView<'uint32'>('approximation'),
              converged: getView<'uint32'>('converged'),
              iterationCount: getView<'uint32'>('iterationCount'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached')
            }
          }
        });
      }
    });
  }
}
