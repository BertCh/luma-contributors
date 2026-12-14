// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {GPUTerrainHeightReference} from '../../analysis-core/contracts/vertical-datum';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPolygonAttributeBurnOutput} from '../../raster-analysis/polygon-attribute-burn/index';
import type {GPUUrbanSurfaceOutput} from './urban-surface-recipe';

const OPERATION = 'GPUUrbanSurface';

const SURFACE_RANGE_WGSL = /* wgsl */ `
const MAXIMUM_FINITE_ELEVATION = 0x1.fffffep+127f;

fn sumFitsSurface(groundElevation: f32, heightAboveGround: f32) -> bool {
  // An increment is always nonnegative. Opposite signs cannot overflow, and two
  // nonnegative values at most half the maximum cannot overflow either.
  let larger = max(groundElevation, heightAboveGround);
  if (groundElevation <= 0.0 || larger <= MAXIMUM_FINITE_ELEVATION * 0.5) {
    return true;
  }
  // The two terms of the subtraction are within a factor of two, so it is exact.
  return min(groundElevation, heightAboveGround) <= MAXIMUM_FINITE_ELEVATION - larger;
}`;

type UrbanSurfaceKernelProps = {
  id: string;
  ground: GPURasterBufferBand;
  canopy?: GPURasterBufferBand;
  groundAndCanopy?: GraphDataView<'float32'>;
  burn: GPUPolygonAttributeBurnOutput;
  heightReference: GPUTerrainHeightReference;
  expectedPlacement: GraphDataView<'float32'>;
  parameters: GraphDataView<'float32'>;
  output: GPUUrbanSurfaceOutput;
};

export function getUrbanSurfaceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: UrbanSurfaceKernelProps
): GPUCommandNode<Parameters>[] {
  const {
    id,
    ground,
    canopy,
    groundAndCanopy,
    burn,
    heightReference,
    expectedPlacement,
    parameters,
    output
  } = props;
  const cellCount = output.values.length;
  const bind = getWGSLKernelBinding;
  const groundBindings = [
    bind('groundValues', ground.storage.values),
    ...(ground.validity ? [bind('groundValidity', ground.validity)] : [])
  ];
  const readGround = /* wgsl */ `
let terrainElevation = groundValues[groundValuesOffset + index];
let groundIsValid = isFiniteValue(terrainElevation)${ground.validity ? ' && groundValidity[groundValidityOffset + index] != 0u' : ''};`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (canopy && groundAndCanopy) {
    // Packing the two cell values here keeps the terminal dispatch below eight storage bindings.
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-internal-prepare-canopy`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          ...groundBindings,
          bind('canopyValues', canopy.storage.values),
          ...(canopy.validity ? [bind('canopyValidity', canopy.validity)] : []),
          bind('groundAndCanopy', groundAndCanopy, 'read_write')
        ],
        declarations: `${IS_FINITE_VALUE_WGSL}\n${GET_NAN_WGSL}`,
        body: /* wgsl */ `
${readGround}
let canopyHeight = canopyValues[canopyValuesOffset + index];
let canopyIsValid = isFiniteValue(canopyHeight) && canopyHeight > 0.0${canopy.validity ? ' && canopyValidity[canopyValidityOffset + index] != 0u' : ''};
let pairOffset = groundAndCanopyOffset + 2u * index;
groundAndCanopy[pairOffset] = select(getNaN(), terrainElevation, groundIsValid);
groundAndCanopy[pairOffset + 1u] = select(0.0, canopyHeight, canopyIsValid);`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-internal-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bind('burnComplete', burn.status.complete),
        bind('burnOverflow', burn.status.candidateOverflow),
        bind('rasterPlacement', parameters),
        bind('expectedPlacement', expectedPlacement),
        bind('surfaceComplete', output.status.complete, 'read_write'),
        bind('surfaceOverflow', output.status.candidateOverflow, 'read_write')
      ],
      body: /* wgsl */ `
let placementMatches = rasterPlacement[rasterPlacementOffset] == expectedPlacement[expectedPlacementOffset] &&
  rasterPlacement[rasterPlacementOffset + 1u] == expectedPlacement[expectedPlacementOffset + 1u] &&
  rasterPlacement[rasterPlacementOffset + 2u] == expectedPlacement[expectedPlacementOffset + 2u] &&
  rasterPlacement[rasterPlacementOffset + 3u] == expectedPlacement[expectedPlacementOffset + 3u];
let overflowed = burnOverflow[burnOverflowOffset] != 0u;
surfaceOverflow[surfaceOverflowOffset] = select(0u, 1u, overflowed);
surfaceComplete[surfaceCompleteOffset] = select(0u, 1u, placementMatches && !overflowed && burnComplete[burnCompleteOffset] == 1u);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-internal-publish-surface`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        ...(groundAndCanopy ? [bind('groundAndCanopy', groundAndCanopy)] : groundBindings),
        bind('roofValues', burn.values),
        bind('roofValidity', burn.validity),
        bind('surfaceComplete', output.status.complete),
        bind('surfaceValues', output.values, 'read_write'),
        bind('surfaceValidity', output.validity, 'read_write')
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}\n${GET_NAN_WGSL}\n${SURFACE_RANGE_WGSL}`,
      body: /* wgsl */ `
${
  groundAndCanopy
    ? /* wgsl */ `
let pairOffset = groundAndCanopyOffset + 2u * index;
let terrainElevation = groundAndCanopy[pairOffset];
let groundIsValid = isFiniteValue(terrainElevation);
var heightAboveGround = groundAndCanopy[pairOffset + 1u];`
    : /* wgsl */ `
${readGround}
var heightAboveGround = 0.0;`
}
var surfaceElevation = getNaN();
var surfaceIsValid = false;
if (surfaceComplete[surfaceCompleteOffset] == 1u && groundIsValid) {
  let roofHeight = roofValues[roofValuesOffset + index];
  let roofIsValid = roofValidity[roofValidityOffset + index] != 0u && isFiniteValue(roofHeight);
  ${
    heightReference === 'ground'
      ? /* wgsl */ `
  if (roofIsValid) {
    heightAboveGround = max(heightAboveGround, roofHeight);
  }`
      : ''
  }
  if (sumFitsSurface(terrainElevation, heightAboveGround)) {
    surfaceElevation = terrainElevation + heightAboveGround;
    ${
      heightReference === 'absolute'
        ? /* wgsl */ `
    if (roofIsValid) {
      surfaceElevation = max(surfaceElevation, roofHeight);
    }`
        : ''
    }
    surfaceIsValid = true;
  }
}
surfaceValues[surfaceValuesOffset + index] = surfaceElevation;
surfaceValidity[surfaceValidityOffset + index] = select(0u, 1u, surfaceIsValid);`
    })
  );
  return nodes;
}
