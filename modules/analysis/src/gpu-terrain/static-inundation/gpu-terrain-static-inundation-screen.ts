// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateCommandNodeBudget} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import type {StaticInundationElevation} from './static-inundation-elevation';
import {
  getConnectedStageNodes,
  getHANDStageNodes,
  STATIC_INUNDATION_CLASSIFICATION_WORDS
} from './static-inundation-kernels';
import type {GPUTerrainStaticInundationProps} from './static-inundation-ports';

type StaticInundationScreenProps = {id: string} & (
  | (Extract<GPUTerrainStaticInundationProps, {mode: 'connected-stage'}> & {
      maximumIterations: number;
    })
  | (Extract<GPUTerrainStaticInundationProps, {mode: 'hand'}> & {
      heightAboveDrainage: GraphDataView<'float32'>;
    })
);

/** Screens the captured recipe inputs or the upstream HAND raster. @internal */
export class GPUTerrainStaticInundationScreen implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;

  constructor(
    private readonly props: StaticInundationScreenProps,
    private readonly elevation: StaticInundationElevation
  ) {
    this.id = props.id;
    // Five screening nodes and the published labeler's two fixed passes plus three per round.
    // The HAND screen only initializes status and publishes cells.
    this.estimatedCommandNodeCount =
      props.mode === 'connected-stage' ? 7 + 3 * props.maximumIterations : 2;
    validateCommandNodeBudget(props.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, elevation} = this;
    const {grid, output, parameters, barrierMask} = props;
    const commonBindings = {
      parameters,
      barrierMask,
      elevationComplete: elevation.complete,
      wetExtent: output.wetExtent,
      depth: output.depth,
      validity: output.validity,
      complete: output.status.complete,
      converged: output.status.converged
    };
    if (props.mode === 'connected-stage') {
      validateTerrainBindings(
        graph,
        this.id,
        {
          ...commonBindings,
          elevation: elevation.band.storage.values,
          elevationValidity: elevation.band.validity,
          sourceMask: props.sourceMask,
          iterationCount: output.status.iterationCount,
          iterationLimitReached: output.status.iterationLimitReached
        },
        {
          'classification scratch':
            grid.width * grid.height * STATIC_INUNDATION_CLASSIFICATION_WORDS * 4
        }
      );
      return getConnectedStageNodes(graph, props, elevation);
    }
    validateTerrainBindings(graph, this.id, {
      ...commonBindings,
      heightAboveDrainage: props.heightAboveDrainage
    });
    return getHANDStageNodes(graph, props, props.heightAboveDrainage, elevation.complete);
  }
}
