// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {resolveGPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUInstanceDeduplication,
  type GPUInstanceDeduplicationBoxProps
} from './gpu-instance-deduplication';
import {
  MAXIMUM_DEDUPLICATION_BOX_COUNT,
  MAXIMUM_SOFT_DEDUPLICATION_BOX_COUNT
} from './instance-deduplication-layout';

type BoxOptions = Pick<
  GPUInstanceDeduplicationBoxProps,
  'id' | 'spatialContext' | 'classAgnostic' | 'suppression' | 'maximumBoxes'
>;

export type GPUInstanceDeduplicationOperationProps = BoxOptions & {
  boxCount: number;
  capacity: number;
  boxes: string;
  scores: string;
  classIds: string;
  parameters: string;
  output: {
    ids: string;
    scores: string;
    status: {
      count: string;
      requiredCount: string;
      overflow: string;
      complete: string;
      invalidCount: string;
    };
  };
};

/** @internal Shared named ports for both box operation forms. */
export function snapshotInstanceDeduplicationOperation(
  inputProps: GPUInstanceDeduplicationOperationProps,
  gpu: boolean
) {
  const captured = captureConstructionFields(inputProps, [
    'id',
    'spatialContext',
    'classAgnostic',
    'suppression',
    'maximumBoxes',
    'boxCount',
    'capacity',
    'boxes',
    'scores',
    'classIds',
    'parameters',
    'output'
  ]);
  const id = captured.id ?? 'instance-deduplication';
  validateRequirement(
    id,
    captured.output !== null && typeof captured.output === 'object',
    'output must provide named graph outputs'
  );
  const output = captureConstructionFields(captured.output, ['ids', 'scores', 'status']);
  validateRequirement(
    id,
    output.status !== null && typeof output.status === 'object',
    'output.status must provide named graph outputs'
  );
  const status = captureWritableStatusFields(
    id,
    output.status,
    ['count', 'requiredCount', 'overflow', 'complete', 'invalidCount'],
    'output.status',
    'resource-names'
  );
  const suppression = captured.suppression ?? 'hard';
  validateRequirement(
    id,
    ['hard', 'linear', 'gaussian'].includes(suppression),
    "suppression must be 'hard', 'linear' or 'gaussian'"
  );
  validateRequirement(
    id,
    captured.classAgnostic === undefined || typeof captured.classAgnostic === 'boolean',
    'classAgnostic must be a boolean'
  );
  const gpuLimit =
    suppression === 'hard' ? MAXIMUM_DEDUPLICATION_BOX_COUNT : MAXIMUM_SOFT_DEDUPLICATION_BOX_COUNT;
  const limit = gpu ? gpuLimit : 0xffffffff;
  const maximumBoxes = captured.maximumBoxes ?? limit;
  validateCapacity(id, 'maximumBoxes', maximumBoxes, 0, limit);
  validateCapacity(id, 'boxCount', captured.boxCount, 0, maximumBoxes);
  validateCapacity(id, 'capacity', captured.capacity, 0, maximumBoxes);
  const spatialContext = resolveGPUSpatialContext(id, captured.spatialContext);
  const outputs = {
    ids: {value: output.ids, format: 'uint32', length: captured.capacity},
    selectedScores: {value: output.scores, format: 'float32', length: captured.capacity},
    count: {value: status.count, format: 'uint32', length: 1},
    requiredCount: {value: status.requiredCount, format: 'uint32', length: 1},
    overflow: {value: status.overflow, format: 'uint32', length: 1},
    complete: {value: status.complete, format: 'uint32', length: 1},
    invalidCount: {value: status.invalidCount, format: 'uint32', length: 1}
  } as const;
  const inputs = {
    boxes: captured.boxes,
    scores: captured.scores,
    classIds: captured.classIds,
    parameters: captured.parameters
  };
  return {id, inputs, outputs, options: {...captured, spatialContext, suppression}};
}

/** Named graph form for the box route, with the same ports as CPUInstanceDeduplicationOperation. */
export class GPUInstanceDeduplicationOperation extends GPUContributorOperation {
  constructor(props: GPUInstanceDeduplicationOperationProps) {
    const {id, inputs, outputs, options} = snapshotInstanceDeduplicationOperation(props, true);
    super({
      id,
      inputs,
      outputs,
      emptyOutputPorts: ['ids', 'selectedScores'],
      createContributor: getView => {
        const boxes = getView('boxes', 'float32x4');
        validateCapacity(id, 'boxCount', boxes.length, options.boxCount, options.boxCount);
        return new GPUInstanceDeduplication({
          id,
          mode: 'boxes',
          boxes,
          classAgnostic: options.classAgnostic,
          suppression: options.suppression,
          spatialContext: options.spatialContext,
          maximumBoxes: options.maximumBoxes,
          scores: getView('scores', 'float32'),
          classIds: getView('classIds', 'uint32'),
          parameters: getView('parameters', 'float32'),
          output: {
            ids: getView<'uint32'>('ids'),
            scores: getView<'float32'>('selectedScores'),
            status: {
              count: getView<'uint32'>('count'),
              requiredCount: getView<'uint32'>('requiredCount'),
              overflow: getView<'uint32'>('overflow'),
              complete: getView<'uint32'>('complete'),
              invalidCount: getView<'uint32'>('invalidCount')
            }
          }
        });
      }
    });
  }
}
