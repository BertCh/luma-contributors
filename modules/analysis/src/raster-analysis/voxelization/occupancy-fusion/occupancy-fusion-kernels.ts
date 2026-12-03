// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getVolumeDimensions,
  VOLUME_DIMENSIONS_WGSL,
  VOLUME_GRID_WGSL
} from '../voxelization-kernels';
import type {GPUVolumeOccupancyFusionProps} from './gpu-volume-occupancy-fusion';
import {
  GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE,
  MAXIMUM_OCCUPANCY_EVIDENCE,
  MAXIMUM_OCCUPANCY_LOG_ODDS
} from './occupancy-fusion-parameters';
import {OCCUPANCY_TRAVERSAL_WGSL} from './occupancy-fusion-traversal-wgsl';

const OPERATION = 'GPUVolumeOccupancyFusion';
const MAXIMUM_EVIDENCE_UNITS =
  MAXIMUM_OCCUPANCY_EVIDENCE * GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE;
const MAXIMUM_LOG_ODDS_UNITS =
  MAXIMUM_OCCUPANCY_LOG_ODDS * GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE;

export function createOccupancyFusionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUVolumeOccupancyFusionProps,
  cellCount: number,
  maximumCellVisitsPerRay: number
) {
  const {grid, parameters, origins, endpoints, mask, hits, reset, output} = props;
  const {logOdds, validity, status} = output;
  // A scalar uint32 pair per voxel gives byte stride 8 and avoids array<vec3> padding.
  const evidence = createTransientView(graph, `${id}-evidence`, 'uint32', cellCount * 2);
  // Internal words are the frame invalidCount and invalidParameters respectively.
  const diagnostics = createTransientView(graph, `${id}-diagnostics`, 'uint32', 2);
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('parameters', grid.parameters),
        getWGSLKernelBinding('settings', parameters),
        getWGSLKernelBinding('diagnostics', diagnostics, 'read_write')
      ],
      declarations: VOLUME_GRID_WGSL,
      body: /* wgsl */ `
let voxelSizeBits = bitcast<u32>(getVoxelSize());
let gridValid = isFinitePosition(getOrigin()) &&
  voxelSizeBits >= 0x00800000u && voxelSizeBits < 0x7f800000u;
let evidenceMagnitudes = vec2u(settings[settingsOffset], settings[settingsOffset + 1u]);
let saturation = settings[settingsOffset + 2u];
let settingsValid = all(evidenceMagnitudes > vec2u(0u)) &&
  all(evidenceMagnitudes <= vec2u(${MAXIMUM_EVIDENCE_UNITS}u)) &&
  saturation > 0u && saturation <= ${MAXIMUM_LOG_ODDS_UNITS}u;
diagnostics[diagnosticsOffset] = 0u;
diagnostics[diagnosticsOffset + 1u] = select(1u, 0u, gridValid && settingsValid);
`
    }),
    createFillNode(graph, {
      id: `${id}-clear-evidence`,
      operation: OPERATION,
      view: evidence,
      type: 'u32',
      value: '0u'
    })
  ];

  if (origins.length > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-traverse`,
        operation: OPERATION,
        invocationCount: origins.length,
        bindings: [
          getWGSLKernelBinding('origins', origins),
          getWGSLKernelBinding('endpoints', endpoints),
          ...(mask ? [getWGSLKernelBinding('rayMask', mask)] : []),
          ...(hits ? [getWGSLKernelBinding('hits', hits)] : []),
          getWGSLKernelBinding('parameters', grid.parameters),
          getWGSLKernelBinding('diagnostics', diagnostics, 'atomic'),
          getWGSLKernelBinding('evidence', evidence, 'atomic')
        ],
        constants: {...getVolumeDimensions(grid), MAXIMUM_CELL_VISITS: maximumCellVisitsPerRay},
        declarations: `${VOLUME_GRID_WGSL}
${VOLUME_DIMENSIONS_WGSL}
${OCCUPANCY_TRAVERSAL_WGSL}`,
        body: /* wgsl */ `
if (atomicLoad(&diagnostics[diagnosticsOffset + 1u]) != 0u) { return; }
${mask ? 'if (rayMask[rayMaskOffset + index] == 0u) { return; }' : ''}
let originWord = originsOffset + index * 3u;
let endpointWord = endpointsOffset + index * 3u;
let start = vec3f(origins[originWord], origins[originWord + 1u], origins[originWord + 2u]);
let endpoint = vec3f(endpoints[endpointWord], endpoints[endpointWord + 1u], endpoints[endpointWord + 2u]);
if (!isFinitePosition(start) || !isFinitePosition(endpoint)) {
  atomicAdd(&diagnostics[diagnosticsOffset], 1u);
  return;
}
let direction = vec3i(
  compareVoxelCoordinates(endpoint.x, start.x),
  compareVoxelCoordinates(endpoint.y, start.y),
  compareVoxelCoordinates(endpoint.z, start.z)
);
if (all(direction == vec3i(0))) {
  atomicAdd(&diagnostics[diagnosticsOffset], 1u);
  return;
}
let origin = getOrigin();
let voxelSize = getVoxelSize();
let dimensions = vec3u(WIDTH, HEIGHT, DEPTH);
var hitCell = vec3i(-1);
${hits ? 'if (hits[hitsOffset + index] != 0u) {' : '{'}
  hitCell = vec3i(
    getPointVoxelAxis(endpoint.x, origin.x, voxelSize, WIDTH),
    getPointVoxelAxis(endpoint.y, origin.y, voxelSize, HEIGHT),
    getPointVoxelAxis(endpoint.z, origin.z, voxelSize, DEPTH)
  );
}
recordRayEvidence(OccupancyRay(start, endpoint, origin, voxelSize, direction), dimensions, hitCell);
`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-integrate`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('evidence', evidence),
        getWGSLKernelBinding('diagnostics', diagnostics),
        getWGSLKernelBinding('settings', parameters),
        getWGSLKernelBinding('logOdds', logOdds, 'read_write'),
        getWGSLKernelBinding('validity', validity, 'read_write')
      ],
      body: /* wgsl */ `
if (diagnostics[diagnosticsOffset + 1u] != 0u) { return; }
let freeCount = evidence[evidenceOffset + index * 2u];
let hitCount = evidence[evidenceOffset + index * 2u + 1u];
let oddsWord = logOddsOffset + index;
let validityWord = validityOffset + index;
if ((freeCount | hitCount) == 0u) {
  ${reset ? 'logOdds[oddsWord] = 0; validity[validityWord] = 0u;' : ''}
  return;
}
var previous = 0;
${
  reset
    ? ''
    : `if (validity[validityWord] != 0u) {
  previous = clamp(logOdds[oddsWord], -${MAXIMUM_LOG_ODDS_UNITS}, ${MAXIMUM_LOG_ODDS_UNITS});
}`
}
let freeEvidence = i32(freeCount * settings[settingsOffset]);
let occupiedEvidence = i32(hitCount * settings[settingsOffset + 1u]);
let bound = i32(settings[settingsOffset + 2u]);
logOdds[oddsWord] = clamp(previous + occupiedEvidence - freeEvidence, -bound, bound);
validity[validityWord] = 1u;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('diagnostics', diagnostics),
        getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write'),
        getWGSLKernelBinding('invalidParameters', status.invalidParameters, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      body: /* wgsl */ `
let rejected = diagnostics[diagnosticsOffset];
let badParameters = diagnostics[diagnosticsOffset + 1u];
invalidCount[invalidCountOffset] = rejected;
invalidParameters[invalidParametersOffset] = badParameters;
complete[completeOffset] = select(1u, 0u, (rejected | badParameters) != 0u);
`
    })
  );
  return nodes;
}
