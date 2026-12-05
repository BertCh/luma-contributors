// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  resolveDepthUnprojectionRasterPort,
  resolveDepthUnprojectionShape,
  validateDepthUnprojectionCameraPorts,
  type DepthUnprojectionCameraPorts,
  type DepthUnprojectionRasterPorts
} from './depth-unprojection-parameters';
import {
  DEPTH_UNPROJECTION_STATUS_FIELDS,
  GPUDepthUnprojection,
  validateDepthUnprojectionAttributePorts,
  type GPUDepthUnprojectionProps
} from './gpu-depth-unprojection';

type AttributePorts = {
  colors?: string;
  colorValidity?: string;
  normals?: string;
  normalValidity?: string;
};

/** Named graph values for a standalone unprojection stage in a published GPUGraph. */
export type DepthUnprojectionOperationProps = Pick<
  GPUDepthUnprojectionProps,
  'id' | 'grid' | 'stride' | 'maximumIterations' | 'spatialContext'
> &
  AttributePorts &
  DepthUnprojectionCameraPorts<string> &
  DepthUnprojectionRasterPorts<{values: string; validity?: string}> & {
    inputComplete?: string;
    output: AttributePorts & {
      positions: string;
      pixelRows: string;
      validity: string;
      status: Record<(typeof DEPTH_UNPROJECTION_STATUS_FIELDS)[number], string>;
    };
  };

/** Unproject depth using named values with the same layouts as the command-node contributor. */
export class GPUDepthUnprojectionOperation extends GPUContributorOperation {
  constructor(input: DepthUnprojectionOperationProps) {
    const {id, width, height, pointCount, stride, maximumIterations, spatialContext} =
      resolveDepthUnprojectionShape(input);
    const props = captureConstructionFields(input, [
      'depth',
      'range',
      'relativeDepth',
      'depthKind',
      'parameters',
      'intrinsics',
      'distortion',
      'cameraToWorld',
      'unprojectionParameters',
      'inputComplete',
      'colors',
      'colorValidity',
      'normals',
      'normalValidity',
      'output'
    ]);
    const {sourcePort, depthKind} = resolveDepthUnprojectionRasterPort(id, props);
    const band = props[sourcePort];
    validateRequirement(
      id,
      band !== null && typeof band === 'object',
      `${sourcePort} must contain a graph value name for values`
    );
    const depth = captureConstructionFields(band, ['values', 'validity']);
    validateRequirement(
      id,
      props.output !== null && typeof props.output === 'object',
      'output must contain graph value names'
    );
    const output = captureConstructionFields(props.output, [
      'positions',
      'pixelRows',
      'validity',
      'colors',
      'colorValidity',
      'normals',
      'normalValidity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status !== null && typeof output.status === 'object',
      'output.status must contain complete, approximation, converged and iterationLimitReached names'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      DEPTH_UNPROJECTION_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );
    validateDepthUnprojectionAttributePorts(id, props, output);
    validateDepthUnprojectionCameraPorts(id, props);
    const validityPort = `${sourcePort}Validity`;
    const inputs: Record<string, string> = {[sourcePort]: depth.values};
    if (depth.validity !== undefined) inputs[validityPort] = depth.validity;
    const optionalInputs = {
      parameters: props.parameters,
      intrinsics: props.intrinsics,
      distortion: props.distortion,
      cameraToWorld: props.cameraToWorld,
      unprojectionParameters: props.unprojectionParameters,
      inputComplete: props.inputComplete,
      sourceColors: props.colors,
      sourceColorValidity: props.colorValidity,
      sourceNormals: props.normals,
      sourceNormalValidity: props.normalValidity
    };
    for (const [name, value] of Object.entries(optionalInputs)) {
      if (value !== undefined) inputs[name] = value;
    }

    const outputs: Record<string, GPUContributorOperationOutput> = {
      positions: {value: output.positions, format: 'float32x3', length: pointCount},
      pixelRows: {value: output.pixelRows, format: 'uint32', length: pointCount},
      validity: {value: output.validity, format: 'uint32', length: pointCount}
    };
    for (const name of DEPTH_UNPROJECTION_STATUS_FIELDS) {
      outputs[name] = {value: status[name], format: 'uint32', length: 1};
    }
    if (output.colors !== undefined) {
      outputs['colors'] = {value: output.colors, format: 'float32x4', length: pointCount};
    }
    if (output.normals !== undefined) {
      outputs['normals'] = {value: output.normals, format: 'float32x3', length: pointCount};
    }
    for (const name of ['colorValidity', 'normalValidity'] as const) {
      const value = output[name];
      if (value !== undefined) outputs[name] = {value, format: 'uint32', length: pointCount};
    }

    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUDepthUnprojection({
          id,
          grid: {width, height},
          stride,
          depthKind,
          maximumIterations,
          spatialContext,
          [sourcePort]: {
            id: sourcePort,
            format: 'float32',
            storage: {kind: 'buffer', values: getView(sourcePort, 'float32')},
            validity: depth.validity === undefined ? undefined : getView(validityPort, 'uint32')
          } as const,
          parameters: props.parameters === undefined ? undefined : getView('parameters', 'float32'),
          intrinsics: props.intrinsics === undefined ? undefined : getView('intrinsics', 'float32'),
          distortion: props.distortion === undefined ? undefined : getView('distortion', 'float32'),
          cameraToWorld:
            props.cameraToWorld === undefined ? undefined : getView('cameraToWorld', 'float32'),
          unprojectionParameters:
            props.unprojectionParameters === undefined
              ? undefined
              : getView('unprojectionParameters', 'float32'),
          inputComplete:
            props.inputComplete === undefined ? undefined : getView('inputComplete', 'uint32'),
          colors: props.colors === undefined ? undefined : getView('sourceColors', 'float32x4'),
          colorValidity:
            props.colorValidity === undefined
              ? undefined
              : getView('sourceColorValidity', 'uint32'),
          normals: props.normals === undefined ? undefined : getView('sourceNormals', 'float32x3'),
          normalValidity:
            props.normalValidity === undefined
              ? undefined
              : getView('sourceNormalValidity', 'uint32'),
          output: {
            positions: getView<'float32x3'>('positions'),
            pixelRows: getView<'uint32'>('pixelRows'),
            validity: getView<'uint32'>('validity'),
            colors: output.colors === undefined ? undefined : getView<'float32x4'>('colors'),
            colorValidity:
              output.colorValidity === undefined ? undefined : getView<'uint32'>('colorValidity'),
            normals: output.normals === undefined ? undefined : getView<'float32x3'>('normals'),
            normalValidity:
              output.normalValidity === undefined ? undefined : getView<'uint32'>('normalValidity'),
            status: {
              complete: getView<'uint32'>('complete'),
              approximation: getView<'uint32'>('approximation'),
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached')
            }
          }
        })
    });
  }
}
