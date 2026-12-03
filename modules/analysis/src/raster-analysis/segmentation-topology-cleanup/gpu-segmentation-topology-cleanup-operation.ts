// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  CLEANUP_STATUS_FIELDS,
  GPUSegmentationTopologyCleanup,
  snapshotCleanupProbability,
  snapshotCleanupShape,
  type GPUSegmentationTopologyCleanupProps,
  type GPUSegmentationTopologyCleanupStatus
} from './gpu-segmentation-topology-cleanup';
import {SEGMENTATION_TOPOLOGY_CLEANUP_ID} from './segmentation-topology-cleanup-parameters';

/** Logical graph values for the buffer-backed raster operation. */
export type GPUSegmentationTopologyCleanupOperationProps = Omit<
  GPUSegmentationTopologyCleanupProps,
  'probability' | 'classes' | 'instanceIds' | 'parameters' | 'output'
> & {
  probability: Omit<GPURasterBufferBand<'float32'>, 'storage' | 'validity'> & {
    storage: {kind: 'buffer'; values: string};
    validity?: string;
  };
  classes: string;
  instanceIds: string;
  parameters: string;
  output: {
    classes: string;
    instanceIds: string;
    validity: string;
    status: Record<keyof GPUSegmentationTopologyCleanupStatus, string>;
  };
};

/** GPU graph operation form for buffer-backed rasters. */
export class GPUSegmentationTopologyCleanupOperation extends GPUContributorOperation {
  constructor(inputProps: GPUSegmentationTopologyCleanupOperationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'probability',
      'classes',
      'instanceIds',
      'instanceCount',
      'forbiddenAdjacencies',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const id = props.id ?? SEGMENTATION_TOPOLOGY_CLEANUP_ID;
    const {grid, cellCount, instanceCount, maximumIterations, forbiddenAdjacencies} =
      snapshotCleanupShape(id, props);
    const probability = snapshotCleanupProbability(id, props.probability);
    validateRequirement(
      id,
      props.output != null && typeof props.output === 'object',
      'output must provide classes, instanceIds, validity and status'
    );
    const output = captureConstructionFields(props.output, [
      'classes',
      'instanceIds',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status != null && typeof output.status === 'object',
      'output.status must provide iterationCount, converged, iterationLimitReached and complete'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      CLEANUP_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );

    super({
      id,
      inputs: {
        probability: probability.storage.values,
        ...(probability.validity === undefined ? {} : {probabilityValidity: probability.validity}),
        proposedClasses: props.classes,
        proposedInstances: props.instanceIds,
        parameters: props.parameters
      },
      outputs: {
        classes: {value: output.classes, format: 'uint32', length: cellCount},
        instanceIds: {value: output.instanceIds, format: 'uint32', length: cellCount},
        validity: {value: output.validity, format: 'uint32', length: cellCount},
        iterationCount: {value: status.iterationCount, format: 'uint32', length: 1},
        converged: {value: status.converged, format: 'uint32', length: 1},
        iterationLimitReached: {value: status.iterationLimitReached, format: 'uint32', length: 1},
        complete: {value: status.complete, format: 'uint32', length: 1}
      },
      createContributor: getView =>
        new GPUSegmentationTopologyCleanup({
          id,
          grid,
          instanceCount,
          maximumIterations,
          forbiddenAdjacencies,
          probability: {
            ...probability,
            storage: {kind: 'buffer', values: getView('probability', 'float32')},
            validity:
              probability.validity === undefined
                ? undefined
                : getView('probabilityValidity', 'uint32')
          },
          classes: getView('proposedClasses', 'uint32'),
          instanceIds: getView('proposedInstances', 'uint32'),
          parameters: getView('parameters', 'float32'),
          output: {
            classes: getView('classes'),
            instanceIds: getView('instanceIds'),
            validity: getView('validity'),
            status: {
              iterationCount: getView('iterationCount'),
              converged: getView('converged'),
              iterationLimitReached: getView('iterationLimitReached'),
              complete: getView('complete')
            }
          }
        })
    });
  }
}
