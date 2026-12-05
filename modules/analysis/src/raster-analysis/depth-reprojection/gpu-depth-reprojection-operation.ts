// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  DEPTH_REPROJECTION_APPROXIMATION_FIELDS,
  DEPTH_REPROJECTION_ID,
  resolveDepthReprojectionFillRadius,
  resolveDepthReprojectionGrid,
  resolveDepthReprojectionSpatialContext
} from './depth-reprojection-parameters';
import {GPUDepthReprojection, type GPUDepthReprojectionProps} from './gpu-depth-reprojection';

type DepthBandPorts = {values: string; validity?: string};

export type DepthReprojectionOperationProps = Pick<
  GPUDepthReprojectionProps,
  'id' | 'grid' | 'outputGrid' | 'fillRadius' | 'spatialContext'
> & {
  input: DepthBandPorts;
  previousAge?: string;
  /** Name of the one-row uint32 frame delta, at least one. */
  frameGap: string;
  previousToCurrent: string;
  previousToCurrentValidity?: string;
  parameters: string;
  freshDepth?: DepthBandPorts;
  output: {
    depth: string;
    validity: string;
    age: string;
    pixelStatus: string;
    propagatedFraction: string;
    status?: {approximation?: string};
  };
};

/** GPU depth reprojection as a GPUGraph operation with single-chunk logical values. */
export class GPUDepthReprojectionOperation extends GPUContributorOperation {
  constructor(props: DepthReprojectionOperationProps) {
    validateRequirement(
      DEPTH_REPROJECTION_ID,
      props !== null && typeof props === 'object',
      'props must declare grid, input, frameGap, previousToCurrent, parameters and output'
    );
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'outputGrid',
      'fillRadius',
      'spatialContext',
      'input',
      'previousAge',
      'frameGap',
      'previousToCurrent',
      'previousToCurrentValidity',
      'parameters',
      'freshDepth',
      'output'
    ]);
    const id = fields.id ?? DEPTH_REPROJECTION_ID;
    const grid = resolveDepthReprojectionGrid(id, 'grid', fields.grid);
    const outputGrid =
      fields.outputGrid === undefined
        ? grid
        : resolveDepthReprojectionGrid(id, 'outputGrid', fields.outputGrid);
    const fillRadius = resolveDepthReprojectionFillRadius(id, fields.fillRadius);
    const spatialContext = resolveDepthReprojectionSpatialContext(id, fields.spatialContext);
    validateRequirement(
      id,
      fields.input !== null && typeof fields.input === 'object',
      'input must declare a depth value name and optional validity'
    );
    validateRequirement(
      id,
      fields.freshDepth === undefined ||
        (fields.freshDepth !== null && typeof fields.freshDepth === 'object'),
      'freshDepth must declare a depth value name and optional validity'
    );
    validateRequirement(
      id,
      fields.output !== null && typeof fields.output === 'object',
      'output must declare depth, validity, age, pixelStatus and propagatedFraction value names'
    );
    const input = captureConstructionFields(fields.input, ['values', 'validity']);
    const freshDepth =
      fields.freshDepth && captureConstructionFields(fields.freshDepth, ['values', 'validity']);
    const output = captureConstructionFields(fields.output, [
      'depth',
      'validity',
      'age',
      'pixelStatus',
      'propagatedFraction',
      'status'
    ]);
    validateRequirement(
      id,
      output.status === undefined || (output.status !== null && typeof output.status === 'object'),
      'output.status must map approximation to a scalar value name'
    );
    const status =
      output.status &&
      captureWritableStatusFields(
        id,
        output.status,
        DEPTH_REPROJECTION_APPROXIMATION_FIELDS,
        'output.status',
        'resource-names'
      );
    const {pixelCount: length} = outputGrid;
    super({
      id,
      inputs: {
        inputDepth: input.values,
        ...(input.validity !== undefined ? {inputValidity: input.validity} : {}),
        ...(fields.previousAge !== undefined ? {previousAge: fields.previousAge} : {}),
        frameGap: fields.frameGap,
        previousToCurrent: fields.previousToCurrent,
        ...(fields.previousToCurrentValidity !== undefined
          ? {previousToCurrentValidity: fields.previousToCurrentValidity}
          : {}),
        parameters: fields.parameters,
        ...(freshDepth ? {freshDepth: freshDepth.values} : {}),
        ...(freshDepth?.validity !== undefined ? {freshValidity: freshDepth.validity} : {})
      },
      outputs: {
        depth: {value: output.depth, format: 'float32', length},
        validity: {value: output.validity, format: 'uint32', length},
        age: {value: output.age, format: 'uint32', length},
        pixelStatus: {value: output.pixelStatus, format: 'uint32', length},
        propagatedFraction: {value: output.propagatedFraction, format: 'float32', length},
        ...(status?.approximation !== undefined
          ? {approximation: {value: status.approximation, format: 'uint32', length: 1}}
          : {})
      },
      createContributor: getView =>
        new GPUDepthReprojection({
          id,
          grid,
          outputGrid,
          fillRadius,
          spatialContext,
          input: {
            id: input.values,
            format: 'float32',
            storage: {kind: 'buffer', values: getView('inputDepth', 'float32')},
            validity: input.validity === undefined ? undefined : getView('inputValidity', 'uint32')
          },
          previousAge:
            fields.previousAge === undefined ? undefined : getView('previousAge', 'uint32'),
          frameGap: getView('frameGap', 'uint32'),
          previousToCurrent: getView('previousToCurrent', 'float32'),
          previousToCurrentValidity:
            fields.previousToCurrentValidity === undefined
              ? undefined
              : getView('previousToCurrentValidity', 'uint32'),
          parameters: getView('parameters', 'float32'),
          freshDepth: freshDepth && {
            id: freshDepth.values,
            format: 'float32',
            storage: {kind: 'buffer', values: getView('freshDepth', 'float32')},
            validity:
              freshDepth.validity === undefined ? undefined : getView('freshValidity', 'uint32')
          },
          output: {
            depth: getView('depth', 'float32'),
            validity: getView('validity', 'uint32'),
            age: getView('age', 'uint32'),
            pixelStatus: getView('pixelStatus', 'uint32'),
            propagatedFraction: getView('propagatedFraction', 'float32'),
            status:
              status?.approximation === undefined
                ? undefined
                : {approximation: getView('approximation', 'uint32')}
          }
        })
    });
  }
}
