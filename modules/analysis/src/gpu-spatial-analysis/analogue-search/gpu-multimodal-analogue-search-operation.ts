// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateViewLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  resolveAnalogueSearchOperationPorts,
  type MultimodalAnalogueSearchOperationProps
} from './analogue-search-operation-ports';
import {GPUMultimodalAnalogueSearch} from './gpu-multimodal-analogue-search';

/**
 * Reference-tier exhaustive analogue search as a GPUGraph operation.
 * Dimensions, block descriptors, context, budget and port names are fixed at construction.
 * The contents of the named inputs can change on every run.
 */
export class GPUMultimodalAnalogueSearchOperation extends GPUContributorOperation {
  constructor(props: MultimodalAnalogueSearchOperationProps) {
    const {shape, inputs, outputs} = resolveAnalogueSearchOperationPorts(props, 'gpu');
    const {id, blocks, spatialContext, resultCapacity, maximumPairCount} = shape;
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const values = getView('values', 'float32');
        const queryIds = getView('queryIds', 'uint32');
        validateViewLength(id, 'values', values, shape.valueLength);
        validateViewLength(id, 'queryIds', queryIds, shape.queryCount);
        return new GPUMultimodalAnalogueSearch({
          id,
          blocks,
          spatialContext,
          resultCapacity,
          maximumPairCount,
          values,
          queryIds,
          blockMask: inputs.blockMask === undefined ? undefined : getView('blockMask', 'uint32'),
          mask: inputs.mask === undefined ? undefined : getView('mask', 'uint32'),
          regionMask: inputs.regionMask === undefined ? undefined : getView('regionMask', 'uint32'),
          positions: inputs.positions === undefined ? undefined : getView('positions', 'float32x2'),
          parameters: getView('parameters', 'float32'),
          output: {
            topIds: getView<'uint32'>('topIds'),
            distances: getView<'float32'>('distances'),
            validity: getView<'uint32'>('validity'),
            counts: getView<'uint32'>('counts'),
            contributions: getView<'float32'>('contributions'),
            status: {complete: getView<'uint32'>('complete')}
          }
        });
      }
    });
  }
}
