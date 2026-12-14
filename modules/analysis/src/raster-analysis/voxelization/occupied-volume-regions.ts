// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUVolumeConnectedComponents,
  GPUVolumeRegionMeasurements,
  gpuVolumeThreshold,
  type GPUVolumeConnectivity
} from '@luma.gl/graph/gpu-volume';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  captureGraphCommandNodes,
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUVolumeVoxelizationGrid} from './voxelization-parameters';

// The published labeling primitive allows up to 64 rounds of hook, compress and stabilize.
const MAXIMUM_REGION_ITERATIONS = 64;

/** Optional segmentation of the dense output. Each view needs a separate buffer. */
export type GPUOccupiedVolumeRegionsOutput = {
  /** Face (6, default), face and edge (18), or all (26) neighbors. */
  connectivity?: GPUVolumeConnectivity;
  /** One through 64. The default is ceil(log2(cell count)) + 2. */
  maximumIterations?: number;
  /** One plus the smallest x-fastest cell index in a component. Zero for background or invalid. */
  labels: GraphDataView<'uint32'>;
  /** One per observed cell including background. All zero when labeling fails to converge. */
  validity: GraphDataView<'uint32'>;
  /** One slot per supported label, indexed by label minus one. Empty slots are zero. */
  voxelCounts: GraphDataView<'uint32'>;
  /** Inclusive minimum and exclusive maximum cell coordinates, in the same slots. */
  minimumCoordinates: GraphDataView<'uint32x3'>;
  maximumCoordinates: GraphDataView<'uint32x3'>;
  /** Also check the source volume's status.complete before accepting the result. */
  status: {
    converged: GraphDataView<'uint32'>;
    overflow: GraphDataView<'uint32'>;
  };
};

export function prepareOccupiedVolumeRegions(
  id: string,
  cellCount: number,
  output: GPUOccupiedVolumeRegionsOutput | undefined,
  sourceViews: Readonly<Record<string, GraphDataView | undefined>>
) {
  if (output === undefined) return undefined;
  const path = 'output.regions';
  validateRequirement(id, output != null, `${path} must be given when requested`);
  const {
    connectivity = 6,
    maximumIterations = Math.ceil(Math.log2(cellCount)) + 2,
    labels,
    validity,
    voxelCounts,
    minimumCoordinates,
    maximumCoordinates,
    status
  } = captureConstructionFields(output, [
    'connectivity',
    'maximumIterations',
    'labels',
    'validity',
    'voxelCounts',
    'minimumCoordinates',
    'maximumCoordinates',
    'status'
  ]);
  validateRequirement(
    id,
    [6, 18, 26].includes(connectivity),
    `${path}.connectivity must be 6, 18 or 26`
  );
  validateCapacity(
    id,
    `${path}.maximumIterations`,
    maximumIterations,
    1,
    MAXIMUM_REGION_ITERATIONS
  );
  validateRequirement(id, status != null, `${path}.status must be given`);
  const {converged, overflow} = captureWritableStatusFields(
    id,
    status,
    ['converged', 'overflow'],
    `${path}.status`
  );
  const views = {
    labels,
    validity,
    voxelCounts,
    minimumCoordinates,
    maximumCoordinates,
    converged,
    overflow
  };
  const buffers = new Set<object>();
  for (const [name, view] of Object.entries(views)) {
    const coordinate = name === 'minimumCoordinates' || name === 'maximumCoordinates';
    const scalar = name === 'converged' || name === 'overflow';
    const field = `${path}.${scalar ? 'status.' : ''}${name}`;
    validateSinglePackedView(view, [coordinate ? 'uint32x3' : 'uint32'], `${id} ${field}`, id);
    if (name === 'voxelCounts') {
      validateCapacity(id, `${field}.length`, view.length, 1, cellCount);
    } else {
      validateViewLength(id, field, view, scalar ? 1 : coordinate ? voxelCounts.length : cellCount);
    }
    const buffer = getGraphViewPhysicalBufferIdentity(view);
    validateRequirement(id, !buffers.has(buffer), `${field} must use a separate buffer`);
    buffers.add(buffer);
  }
  validateGraphOutputsDisjointFromInputs(id, views, sourceViews);
  // Threshold (fusion only), labeling initialization and publication, and three measurement passes.
  return {
    views,
    connectivity,
    maximumIterations,
    estimatedCommandNodeCount: 6 + 3 * maximumIterations
  };
}

export function getOccupiedVolumeRegionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  [width, height, depth]: GPUVolumeVoxelizationGrid['dimensions'],
  source:
    | {density: GraphDataView<'uint32'>}
    | {logOdds: GraphDataView<'sint32'>; validity: GraphDataView<'uint32'>},
  regions: ReturnType<typeof prepareOccupiedVolumeRegions>
): GPUCommandNode<Parameters>[] {
  if (!regions) return [];
  const {views, connectivity, maximumIterations} = regions;
  const {
    labels,
    validity,
    voxelCounts,
    minimumCoordinates,
    maximumCoordinates,
    converged,
    overflow
  } = views;
  const dimensions = {width, height, depth};
  const prefix = `${id}-internal-regions`;
  return captureGraphCommandNodes(graph, () => {
    // Density is already a nonzero foreground mask. Preserve unknown cells in fused occupancy.
    const values =
      'density' in source
        ? source.density
        : createContributorTransientView(graph, `${prefix}-mask`, 'uint32', labels.length);
    if ('logOdds' in source) {
      graph.add(
        gpuVolumeThreshold.commands({
          id: `${prefix}-occupied`,
          ...dimensions,
          // Labeling applies the observed mask once, including to the validity output.
          input: {id: 'log-odds', format: 'sint32', values: source.logOdds},
          threshold: 0,
          inclusive: true,
          output: values
        })
      );
    }
    new GPUVolumeConnectedComponents({
      id: `${prefix}-labels`,
      ...dimensions,
      input: {
        id: 'occupied',
        format: 'uint32',
        values,
        validity: 'validity' in source ? source.validity : undefined
      },
      connectivity,
      maximumIterations,
      output: labels,
      outputValidity: validity,
      converged
    }).addToGraph(graph);
    new GPUVolumeRegionMeasurements({
      id: `${prefix}-measure`,
      ...dimensions,
      labels,
      labelValidity: validity,
      output: {voxelCounts, minimumCoordinates, maximumCoordinates},
      overflow
    }).addToGraph(graph);
  });
}
