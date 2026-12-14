// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUTerrainHeightReference} from '../../analysis-core/contracts/vertical-datum';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import type {GPUPolygonAttributeBurnOutput} from '../../raster-analysis/polygon-attribute-burn/index';
import {getRasterBufferBandNodes} from '../../raster-analysis/raster-band-utils';
import {getUrbanSurfaceNodes} from './urban-surface-kernels';
import type {GPUUrbanSurfaceOutput} from './urban-surface-recipe';

type GPUUrbanSurfaceProps = {
  id: string;
  grid: GPURasterMetadata;
  elevation: GPURasterBand;
  canopy?: GPURasterBand;
  burn: GPUPolygonAttributeBurnOutput;
  heightReference: GPUTerrainHeightReference;
  expectedPlacement: Float32Array;
  parameters: GraphDataView<'float32'>;
  output: GPUUrbanSurfaceOutput;
};

/** @internal Terminal stage of addUrbanSurfaceRecipe, which captures and validates its inputs. */
export class GPUUrbanSurface implements GPUCommandNodeProducer {
  readonly estimatedCommandNodeCount: number;

  constructor(private readonly props: GPUUrbanSurfaceProps) {
    // Placement upload, two publication nodes, one conversion per input and canopy preparation.
    this.estimatedCommandNodeCount = props.canopy ? 6 : 4;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      grid,
      elevation,
      canopy,
      burn,
      heightReference,
      expectedPlacement,
      parameters,
      output
    } = this.props;
    const cellCount = grid.width * grid.height;
    const groundAndCanopyLength = 2 * cellCount;
    // The packed ground-and-canopy view is larger than the individual conversion bindings.
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      canopy ? 'ground-and-canopy scratch' : 'raster cell binding',
      (canopy ? groundAndCanopyLength : cellCount) * Float32Array.BYTES_PER_ELEMENT,
      'reduce the grid dimensions'
    );
    const ground = getRasterBufferBandNodes(
      graph,
      `${id}-internal-ground`,
      elevation,
      grid,
      needsConversion(elevation)
    );
    const canopyBuffer =
      canopy &&
      getRasterBufferBandNodes(
        graph,
        `${id}-internal-canopy`,
        canopy,
        grid,
        needsConversion(canopy)
      );
    const groundAndCanopy =
      canopyBuffer &&
      createContributorTransientView(
        graph,
        `${id}-internal-ground-and-canopy`,
        'float32',
        groundAndCanopyLength
      );
    const expected = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-internal-expected-placement`,
      expectedPlacement
    );
    return [
      ...expected.nodes,
      ...ground.nodes,
      ...(canopyBuffer?.nodes ?? []),
      ...getUrbanSurfaceNodes(graph, {
        id,
        ground: ground.band,
        canopy: canopyBuffer?.band,
        groundAndCanopy,
        burn,
        heightReference,
        expectedPlacement: expected.parameters,
        parameters,
        output
      })
    ];
  }
}

function needsConversion(band: GPURasterBand): boolean {
  return (
    band.storage.kind !== 'buffer' ||
    band.format !== 'float32' ||
    band.noDataValue !== undefined ||
    band.scale !== undefined ||
    band.offset !== undefined
  );
}
