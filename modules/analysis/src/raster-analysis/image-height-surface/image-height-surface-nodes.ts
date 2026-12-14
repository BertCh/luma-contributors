// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBandViews, getRasterBufferBandNodes} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import type {ImageHeightSurfacePlan} from './gpu-image-height-surface';
import {
  createHeightControlNodes,
  preflightHeightControlScratch
} from './image-height-control-nodes';
import {
  getHeightSurfaceAnchorWGSL,
  getHeightSurfaceBandCalibrationBody,
  getHeightSurfacePreparationBody,
  getHeightSurfaceProjectionWGSL,
  getHeightSurfaceScatterBody,
  getNadirHeightSurfaceBody,
  getObliqueHeightSurfacePublishBody,
  HEIGHT_SURFACE_CALIBRATION_WORD_COUNT,
  HEIGHT_SURFACE_FIT_BODY,
  HEIGHT_SURFACE_PUBLISH_DECLARATIONS
} from './image-height-surface-kernels';

const OPERATION = 'GPUImageHeightSurface';
// The published GPURasterNeighborhood conversion dispatches 8 by 8 workgroups.
const RASTER_NEIGHBORHOOD_WORKGROUP_AXIS = 8;

type CalibratedHeightBand = GPURasterBufferBand<'float32'> & {
  calibration?: GraphDataView<'float32'>;
};

export function createImageHeightSurfaceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ImageHeightSurfacePlan
): readonly GPUCommandNode<Parameters>[] {
  const {id, cellCount, grid, inputComplete, output} = plan;
  // Nadir needs the two canonical source bands and four outputs. Oblique scatter needs seven
  // bindings, and the anchor fit adds an eighth only when it also checks an input certificate.
  const maximumBindingCount =
    plan.mode === 'oblique'
      ? 7 + Number(Boolean(plan.anchors && inputComplete))
      : 6 + Number(inputComplete !== undefined);
  validateMaximumCount(
    id,
    'kernel storage binding count',
    maximumBindingCount,
    graph.device.limits.maxStorageBuffersPerShaderStage
  );
  const inputCompleteBindings = inputComplete
    ? [getWGSLKernelBinding('inputComplete', inputComplete)]
    : [];
  const outputBindings = [
    getWGSLKernelBinding('heights', output.heights, 'read_write'),
    getWGSLKernelBinding('validity', output.validity, 'read_write'),
    getWGSLKernelBinding('outputComplete', output.status.complete, 'read_write'),
    getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
  ];
  const sharedViews = [
    inputComplete,
    output.heights,
    output.validity,
    output.status.complete,
    output.status.approximation
  ];
  const cellBytes = cellCount * Float32Array.BYTES_PER_ELEMENT;
  if (plan.mode === 'nadir') {
    preflightBandNormalization(graph, id, 'prediction', plan.prediction, grid);
    validateRasterStorageBindings(
      graph,
      id,
      [...sharedViews, ...getRasterBandViews(plan.prediction), plan.prediction.calibration],
      {'head plane': cellBytes}
    );
    const head = getHeightBandNodes(graph, `${id}-head`, plan.prediction, grid);
    return [
      ...head.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-nadir`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          getWGSLKernelBinding('head', head.band.storage.values),
          getWGSLKernelBinding('headValidity', head.band.validity!),
          ...inputCompleteBindings,
          ...outputBindings
        ],
        declarations: HEIGHT_SURFACE_PUBLISH_DECLARATIONS,
        body: getNadirHeightSurfaceBody(inputComplete !== undefined)
      })
    ];
  }

  const {anchors, groundControls, parameters, imageGrid} = plan;
  const pixelCount = imageGrid.width * imageGrid.height;
  preflightBandNormalization(graph, id, 'depth', plan.depth, imageGrid);
  preflightBandNormalization(graph, id, 'terrain', plan.terrain, grid);
  validateRasterStorageBindings(
    graph,
    id,
    [
      ...sharedViews,
      ...getRasterBandViews(plan.depth),
      ...getRasterBandViews(plan.terrain),
      plan.depth.calibration,
      plan.terrain.calibration,
      parameters,
      anchors,
      groundControls?.mask,
      groundControls?.confidence,
      groundControls?.parameters,
      groundControls?.output.anchors,
      groundControls?.output.status.unresolvedCount
    ],
    {
      'depth plane': pixelCount * Float32Array.BYTES_PER_ELEMENT,
      'terrain plane and height key plane': cellBytes,
      'calibration state': HEIGHT_SURFACE_CALIBRATION_WORD_COUNT * Float32Array.BYTES_PER_ELEMENT,
      ...(groundControls
        ? preflightHeightControlScratch(graph, id, groundControls, pixelCount)
        : {})
    }
  );
  const depth = getHeightBandNodes(graph, `${id}-depth`, plan.depth, imageGrid);
  const terrain = getHeightBandNodes(graph, `${id}-terrain`, plan.terrain, grid);
  const state = createTransientView(
    graph,
    `${id}-calibration`,
    'float32',
    HEIGHT_SURFACE_CALIBRATION_WORD_COUNT
  );
  const maximumKey = createTransientView(graph, `${id}-maximum-key`, 'uint32', cellCount);
  const projection = getHeightSurfaceProjectionWGSL(imageGrid.width, grid.width, grid.height);
  const sourceBindings = [
    getWGSLKernelBinding('depth', depth.band.storage.values),
    getWGSLKernelBinding('depthValidity', depth.band.validity!),
    getWGSLKernelBinding('terrain', terrain.band.storage.values),
    getWGSLKernelBinding('terrainValidity', terrain.band.validity!)
  ];
  const parameterBinding = getWGSLKernelBinding('parameters', parameters);
  const stateRead = getWGSLKernelBinding('state', state);
  const prepareNodes = groundControls
    ? createHeightControlNodes(graph, {
        id,
        controls: groundControls,
        width: grid.width,
        height: grid.height,
        pixelCount,
        projection,
        parameters,
        inputComplete,
        state,
        depth: depth.band.storage.values,
        depthValidity: depth.band.validity!,
        terrain: terrain.band.storage.values,
        terrainValidity: terrain.band.validity!
      })
    : [
        createWGSLKernelNode(graph, {
          id: `${id}-prepare`,
          operation: OPERATION,
          // Preparation checks GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH = 16 camera words.
          // The oblique fit walks only the supplied control list, bounded at construction.
          // contract-allow: single-invocation GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT = 32.
          invocationCount: 1,
          bindings: [
            parameterBinding,
            getWGSLKernelBinding('state', state, 'read_write'),
            ...inputCompleteBindings,
            ...(anchors ? [getWGSLKernelBinding('anchors', anchors), ...sourceBindings] : [])
          ],
          declarations:
            projection + (anchors ? getHeightSurfaceAnchorWGSL(anchors.length, pixelCount) : ''),
          body:
            getHeightSurfacePreparationBody(inputComplete !== undefined) +
            (anchors ? HEIGHT_SURFACE_FIT_BODY : 'state[stateOffset] = 1.0;')
        })
      ];
  return [
    ...depth.nodes,
    ...terrain.nodes,
    ...prepareNodes,
    createFillNode(graph, {
      id: `${id}-clear`,
      operation: OPERATION,
      view: maximumKey,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-scatter`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        ...sourceBindings,
        parameterBinding,
        stateRead,
        getWGSLKernelBinding('maximumKey', maximumKey, 'atomic')
      ],
      declarations: projection,
      body: getHeightSurfaceScatterBody(anchors !== undefined || groundControls !== undefined)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('maximumKey', maximumKey),
        stateRead,
        ...outputBindings,
        ...(groundControls
          ? [getWGSLKernelBinding('unresolvedCount', groundControls.output.status.unresolvedCount)]
          : [])
      ],
      declarations: HEIGHT_SURFACE_PUBLISH_DECLARATIONS,
      body: getObliqueHeightSurfacePublishBody(groundControls !== undefined)
    })
  ];
}

function preflightBandNormalization<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  name: string,
  band: CalibratedHeightBand,
  grid: GPURasterMetadata
): void {
  if (band.validity || band.calibration) return;
  const {limits} = graph.device;
  validateRequirement(
    id,
    limits.maxComputeInvocationsPerWorkgroup >= RASTER_NEIGHBORHOOD_WORKGROUP_AXIS ** 2 &&
      limits.maxComputeWorkgroupSizeX >= RASTER_NEIGHBORHOOD_WORKGROUP_AXIS &&
      limits.maxComputeWorkgroupSizeY >= RASTER_NEIGHBORHOOD_WORKGROUP_AXIS,
    `${name} normalization requires support for an 8 by 8 workgroup`
  );
  const maximumAxis = RASTER_NEIGHBORHOOD_WORKGROUP_AXIS * limits.maxComputeWorkgroupsPerDimension;
  validateMaximumCount(id, `${name} normalization grid width`, grid.width, maximumAxis);
  validateMaximumCount(id, `${name} normalization grid height`, grid.height, maximumAxis);
}

function getHeightBandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  band: CalibratedHeightBand,
  grid: GPURasterMetadata
) {
  const {calibration} = band;
  if (!calibration) return getRasterBufferBandNodes(graph, id, band, grid, 'reuse-canonical');

  const cellCount = grid.width * grid.height;
  const values = createTransientView(graph, `${id}-calibrated-values`, 'float32', cellCount);
  const validity = createTransientView(graph, `${id}-calibrated-validity`, 'uint32', cellCount);
  return {
    band: {storage: {values}, validity},
    nodes: [
      createWGSLKernelNode(graph, {
        id: `${id}-calibrate`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          getWGSLKernelBinding('sourceValues', band.storage.values),
          ...(band.validity ? [getWGSLKernelBinding('sourceValidity', band.validity)] : []),
          getWGSLKernelBinding('calibration', calibration),
          getWGSLKernelBinding('normalizedValues', values, 'read_write'),
          getWGSLKernelBinding('normalizedValidity', validity, 'read_write')
        ],
        declarations: HEIGHT_SURFACE_PUBLISH_DECLARATIONS,
        body: getHeightSurfaceBandCalibrationBody(band.validity !== undefined)
      })
    ]
  };
}
