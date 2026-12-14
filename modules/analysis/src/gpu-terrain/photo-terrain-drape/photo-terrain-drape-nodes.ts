// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRasterBufferBandNodes} from '../../raster-analysis/raster-band-utils';
import type {PhotoTerrainDrapeBuildProps} from './gpu-photo-terrain-drape';
import {
  getPhotoDrapeGainNodes,
  type DrapeKernelDescription
} from './photo-terrain-drape-gain-nodes';
import {
  DRAPE_PICK_BODY,
  DRAPE_PROJECT_WGSL,
  DRAPE_PUBLISH_BODY,
  DRAPE_SURFACE_BODY,
  DRAPE_SURFACE_WGSL,
  getDrapeProjectBody
} from './photo-terrain-drape-kernels';
import {
  PHOTO_TERRAIN_DRAPE_OPERATION,
  PHOTO_TERRAIN_DRAPE_WORKGROUP_SIZE
} from './photo-terrain-drape-parameters';

/** @internal */
export function createPhotoTerrainDrapeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: PhotoTerrainDrapeBuildProps
): readonly GPUCommandNode<Parameters>[] {
  const {id, grid, elevation, photos, pairs, filterVisibility, parameters, output, cellCount} =
    props;
  const operation = PHOTO_TERRAIN_DRAPE_OPERATION;
  const kernel = (description: DrapeKernelDescription<Parameters>) =>
    createWGSLKernelNode(graph, {
      ...description,
      operation,
      workgroupSize: PHOTO_TERRAIN_DRAPE_WORKGROUP_SIZE
    });
  const dem = getRasterBufferBandNodes(graph, id, elevation, grid, true);
  const surface = createTransientView(graph, `${id}-surface`, 'float32x4', cellCount);
  const summary = createTransientView(graph, `${id}-summary`, 'uint32', 1);
  const winner = createTransientView(graph, `${id}-winner`, 'float32x4', cellCount);
  const neededForGains = new Set(pairs.flat());
  const reusableSamples =
    neededForGains.size < photos.length
      ? createTransientView(graph, `${id}-samples-reusable`, 'float32x4', 2 * cellCount)
      : undefined;
  const settingsBinding = getWGSLKernelBinding('settings', parameters);
  const selectionViews = {
    photoIndex: output.photoIndex,
    viewAngle: output.viewAngle,
    groundSamplingDistance: output.groundSamplingDistance
  };
  const selectionBindings = Object.entries(selectionViews).map(([name, view]) =>
    getWGSLKernelBinding(name, view, 'read_write')
  );
  const nodes = [
    ...dem.nodes,
    createFillNode(graph, {
      id: `${id}-reset-summary`,
      operation,
      view: summary,
      type: 'u32',
      value: '0u'
    }),
    kernel({
      id: `${id}-reset-selection`,
      variant: 'reset-selection',
      invocationCount: cellCount,
      bindings: selectionBindings,
      declarations: GET_NAN_WGSL,
      body: /* wgsl */ `
        photoIndex[photoIndexOffset + index] = 0xffffffffu;
        let missing = getNaN();
        viewAngle[viewAngleOffset + index] = missing;
        groundSamplingDistance[groundSamplingDistanceOffset + index] = missing;`
    }),
    kernel({
      id: `${id}-surface`,
      variant: 'surface-normal',
      invocationCount: cellCount,
      bindings: [
        settingsBinding,
        getWGSLKernelBinding('elevations', dem.band.storage.values),
        getWGSLKernelBinding('terrainValidity', dem.band.validity!),
        getWGSLKernelBinding('surface', surface, 'read_write')
      ],
      declarations: DRAPE_SURFACE_WGSL,
      constants: {GRID_WIDTH: grid.width, GRID_HEIGHT: grid.height},
      body: DRAPE_SURFACE_BODY
    })
  ];
  const samples = photos.map((photo, photoIndex) => {
    const view =
      reusableSamples && !neededForGains.has(photoIndex)
        ? reusableSamples
        : createTransientView(graph, `${id}-samples-${photoIndex}`, 'float32x4', 2 * cellCount);
    const photoId = `${id}-photo-${photoIndex}`;
    const certificateBindings = photo.rangeComplete
      ? [getWGSLKernelBinding('rangeComplete', photo.rangeComplete)]
      : [];
    nodes.push(
      kernel({
        id: `${photoId}-project`,
        variant: 'project-and-test-visibility',
        invocationCount: cellCount,
        bindings: [
          settingsBinding,
          getWGSLKernelBinding('cameraParameters', photo.cameraParameters),
          getWGSLKernelBinding('pixels', photo.pixels),
          getWGSLKernelBinding('ranges', photo.range),
          getWGSLKernelBinding('surface', surface),
          ...certificateBindings,
          getWGSLKernelBinding('samples', view, 'read_write'),
          getWGSLKernelBinding('summary', summary, 'atomic')
        ],
        declarations: DRAPE_PROJECT_WGSL,
        constants: {
          GRID_WIDTH: grid.width,
          IMAGE_WIDTH: photo.imageWidth,
          IMAGE_HEIGHT: photo.imageHeight,
          RANGE_WIDTH: photo.rangeWidth,
          RANGE_HEIGHT: photo.rangeHeight,
          RANGE_STRIDE: photo.rangeStride,
          FILTER_VISIBILITY: Number(filterVisibility)
        },
        body: getDrapeProjectBody(Boolean(photo.rangeComplete))
      }),
      kernel({
        id: `${photoId}-pick`,
        variant: 'pick-photo',
        invocationCount: cellCount,
        bindings: [
          getWGSLKernelBinding('samples', view),
          getWGSLKernelBinding('winner', winner, 'read_write'),
          ...selectionBindings
        ],
        declarations: 'override PHOTO_INDEX: u32;',
        constants: {PHOTO_INDEX: photoIndex},
        body: DRAPE_PICK_BODY
      })
    );
    return view;
  });
  return [
    ...nodes,
    ...getPhotoDrapeGainNodes(graph, props, samples, summary, kernel),
    kernel({
      id: `${id}-publish-color`,
      variant: 'publish-color',
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('winner', winner),
        getWGSLKernelBinding('photoIndex', output.photoIndex),
        getWGSLKernelBinding('exposureGain', output.exposureGain),
        getWGSLKernelBinding('whiteBalanceGain', output.whiteBalanceGain),
        getWGSLKernelBinding('colorOutput', output.color, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      body: DRAPE_PUBLISH_BODY
    }),
    kernel({
      id: `${id}-publish-status`,
      variant: 'publish-status',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('summary', summary),
        getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
        getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
      ],
      body: /* wgsl */ `
        complete[completeOffset] = u32(summary[summaryOffset] == 0u);
        approximation[approximationOffset] = 1u;`
    })
  ];
}
