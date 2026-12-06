// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../object-boxes-3d/object-box-record';
import {
  GPUObjectRelations,
  OBJECT_RELATIONS_STATUS_FIELDS,
  resolveObjectRelationsSpatialContext,
  type GPUObjectRelationsOutput,
  type GPUObjectRelationsProps,
  type GPUObjectRelationsStatus
} from './gpu-object-relations';
import {
  GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT,
  OBJECT_RELATIONS_ID,
  packObjectRelationsParameters
} from './object-relations-parameters';

/** Named GPUGraph values for GPUObjectRelations. */
export type ObjectRelationsOperationProps = Omit<
  GPUObjectRelationsProps,
  'boxes' | 'liveCount' | 'inputComplete' | 'parameters' | 'output'
> & {
  boxes: string;
  /** Number of 16-word records. Determines the named output lengths. */
  objectCount: number;
  liveCount?: string;
  inputComplete?: string;
  parameters?: string;
  output: Record<Exclude<keyof GPUObjectRelationsOutput, 'status'>, string> & {
    status: Record<keyof GPUObjectRelationsStatus, string>;
  };
};

/** Declares scene relations and their diagnostics as named graph values. */
export class GPUObjectRelationsOperation extends GPUContributorOperation {
  constructor(inputProps: ObjectRelationsOperationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'boxes',
      'liveCount',
      'objectCount',
      'inputComplete',
      'parameters',
      'output',
      'viewpoint',
      'cameraRight',
      'cameraForward',
      'verticalGapThreshold',
      'contactTolerance',
      'minimumSupportFraction',
      'minimumContainmentFraction',
      'directionTolerance',
      'visibilityTolerance',
      'maximumUpAngleDegrees'
    ]);
    const id = props.id ?? OBJECT_RELATIONS_ID;
    const {objectCount, boxes, liveCount, inputComplete, parameters, output: outputNames} = props;
    const spatialContext = resolveObjectRelationsSpatialContext(id, props.spatialContext);
    validateCapacity(
      id,
      'objectCount',
      objectCount,
      0,
      GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT,
      'GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT'
    );
    packObjectRelationsParameters(id, props);
    const settings = {
      ...captureConstructionFields(props, [
        'verticalGapThreshold',
        'contactTolerance',
        'minimumSupportFraction',
        'minimumContainmentFraction',
        'directionTolerance',
        'visibilityTolerance',
        'maximumUpAngleDegrees'
      ]),
      viewpoint: props.viewpoint && ([...props.viewpoint] as const),
      cameraRight: props.cameraRight && ([...props.cameraRight] as const),
      cameraForward: props.cameraForward && ([...props.cameraForward] as const)
    };
    validateRequirement(
      id,
      outputNames && typeof outputNames === 'object',
      'output must name graph values'
    );
    const output = captureConstructionFields(outputNames, [
      'flags',
      'distance',
      'nearestRows',
      'visibility',
      'status'
    ]);
    validateRequirement(
      id,
      output.status && typeof output.status === 'object',
      'output.status must name graph values'
    );
    validateStatusFields(
      id,
      output.status,
      OBJECT_RELATIONS_STATUS_FIELDS,
      key => `output.status.${String(key)} is unsupported`
    );
    const status = captureConstructionFields(output.status, OBJECT_RELATIONS_STATUS_FIELDS);
    const pairCount = objectCount ** 2;
    super({
      id,
      inputs: {
        boxes,
        ...(liveCount === undefined ? {} : {liveCount}),
        ...(inputComplete === undefined ? {} : {inputComplete}),
        ...(parameters === undefined ? {} : {parameters})
      },
      outputs: {
        flags: {value: output.flags, format: 'uint32', length: pairCount},
        distance: {value: output.distance, format: 'float32', length: pairCount},
        nearestRows: {value: output.nearestRows, format: 'uint32', length: pairCount},
        visibility: {value: output.visibility, format: 'uint32', length: objectCount},
        complete: {value: status.complete, format: 'uint32', length: 1},
        invalidCount: {value: status.invalidCount, format: 'uint32', length: 1},
        unresolvedCount: {value: status.unresolvedCount, format: 'uint32', length: 1}
      },
      emptyOutputPorts: ['flags', 'distance', 'nearestRows', 'visibility'],
      createContributor: getView => {
        const boxView = getView('boxes', 'uint32');
        validateViewLength(
          id,
          'boxes',
          boxView,
          objectCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords
        );
        return new GPUObjectRelations({
          ...settings,
          id,
          spatialContext,
          boxes: boxView,
          liveCount: liveCount === undefined ? undefined : getView('liveCount', 'uint32'),
          inputComplete:
            inputComplete === undefined ? undefined : getView('inputComplete', 'uint32'),
          parameters: parameters === undefined ? undefined : getView('parameters', 'float32'),
          output: {
            flags: getView('flags', 'uint32'),
            distance: getView('distance', 'float32'),
            nearestRows: getView('nearestRows', 'uint32'),
            visibility: getView('visibility', 'uint32'),
            status: {
              complete: getView('complete', 'uint32'),
              invalidCount: getView('invalidCount', 'uint32'),
              unresolvedCount: getView('unresolvedCount', 'uint32')
            }
          }
        });
      }
    });
  }
}
