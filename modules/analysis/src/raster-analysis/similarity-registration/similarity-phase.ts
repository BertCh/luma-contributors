// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPURasterRegistration} from '../remote-sensing/gpu-raster-registration';
import {SIMILARITY_PHASE_UPSAMPLE_FACTOR} from './similarity-registration-parameters';

export function buildPhaseRegistration<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  grid: GPURasterMetadata,
  reference: GraphDataView<'float32'>,
  moving: GraphDataView<'float32'>
) {
  const shift = createTransientView(graph, `${id}-shift`, 'float32x2', 1);
  const peak = createTransientView(graph, `${id}-peak`, 'float32', 1);
  const status = createTransientView(graph, `${id}-status`, 'uint32', 1);
  nodes.push(
    ...new GPURasterRegistration({
      id,
      grid,
      reference,
      moving,
      upsampleFactor: SIMILARITY_PHASE_UPSAMPLE_FACTOR,
      output: {shift, peak, status}
    }).getCommandNodes(graph)
  );
  return {shift, peak};
}
