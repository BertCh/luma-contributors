// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPURasterConnectedComponents} from '@luma-contributors/analysis/raster-analysis';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_AVAILABILITY
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  addWalkaroundKernel,
  CERTIFY_LIVE_BACKGROUND_SAMPLE,
  CERTIFY_REPLAY_LABEL_SAMPLE,
  getBindings,
  IMAGE_WGSL,
  publishLabels
} from './kernels';
import {addLiveObjectObservations, OBJECT_COUNT} from './object-records';
import type {Column, WalkaroundBuffers, WalkaroundColumns, WalkaroundGraph} from './resources';
import {IMAGE_GRID, PIXELS} from './scene';

const EXTENT_WORDS = 4 * OBJECT_COUNT;
export const ACCEPTED_OBJECT_OBSERVATION_WGSL = 'freshObjectObservation[0] == 1u';

/** Classify in map height, detect and fit, then publish extents in persistent slot order. */
export function addWalkaroundLiveObjects(
  graph: WalkaroundGraph,
  buffers: WalkaroundBuffers,
  columns: WalkaroundColumns
) {
  const buffer = buffers.column.bind(buffers);
  const foreground = buffer('foreground-obstacles', 'uint32', PIXELS);
  const componentLabels = buffer('foreground-component-rows', 'uint32', PIXELS);
  const componentComplete = buffer('foreground-component-complete', 'uint32', 1);
  const componentCount = buffer('foreground-component-count', 'uint32', 1);
  const extentColumns = {
    minimumColumn: buffer('min-column', 'uint32', OBJECT_COUNT),
    minimumRow: buffer('min-row', 'uint32', OBJECT_COUNT),
    maximumColumn: buffer('max-column', 'uint32', OBJECT_COUNT),
    maximumRow: buffer('max-row', 'uint32', OBJECT_COUNT)
  };
  addWalkaroundKernel(
    graph,
    'classify-near-obstacles',
    PIXELS,
    [
      ...getBindings(columns, ['depth', 'mapDepthValidity', 'intrinsics', 'cameraToWorld'], []),
      ['foreground', foreground, 'write']
    ],
    /* wgsl */ `
  let point = unprojectPinhole(pixelAt(index), depth[index], load_intrinsics(intrinsicsOffset));
  let worldPoint = applyPoseRecord(load_cameraToWorld(cameraToWorldOffset), point);
  foreground[index] = u32(mapDepthValidity[index] == 1u && validDepth(point.z) && point.z < 4.5 && worldPoint.y < 0.85);
`,
    IMAGE_WGSL +
      getGPUCameraRecordLoadWGSL('intrinsics', 'pinhole') +
      getGPUCameraRecordLoadWGSL('cameraToWorld', 'pose')
  );
  const componentColumn = (name: string) => graph.view(buffer(name, 'uint32', OBJECT_COUNT));
  graph.add(
    new GPURasterConnectedComponents({
      grid: IMAGE_GRID,
      input: {
        id: 'obstacles',
        format: 'uint32',
        storage: {kind: 'buffer', values: graph.view(foreground)}
      },
      foregroundClasses: graph.view(buffer('foreground-class', 'uint32', 1, Uint32Array.of(1))),
      labelMode: 'dense',
      connectivity: 4,
      output: {
        labels: graph.view(componentLabels),
        validity: graph.view(buffer('component-validity', 'uint32', PIXELS)),
        components: {
          ids: componentColumn('component-id'),
          classValues: componentColumn('component-class'),
          cellCount: componentColumn('component-cell-count'),
          touchesRasterEdge: componentColumn('edge-touch'),
          minimumColumn: graph.view(extentColumns.minimumColumn),
          minimumRow: graph.view(extentColumns.minimumRow),
          maximumColumn: graph.view(extentColumns.maximumColumn),
          maximumRow: graph.view(extentColumns.maximumRow),
          status: {
            ...graph.status(
              buffers,
              'count',
              'requiredCount',
              'overflow',
              'iterationCount',
              'converged',
              'iterationLimitReached'
            ),
            componentCount: graph.view(componentCount),
            complete: graph.view(componentComplete)
          }
        }
      }
    })
  );
  addWalkaroundKernel(
    graph,
    'gate-live-instance-observation',
    1,
    [
      ['componentComplete', componentComplete],
      ...getBindings(columns, ['cameraAvailability'], ['freshObjectObservation'])
    ],
    `freshObjectObservation[0] = u32(cameraAvailability[0] == ${GPU_CAMERA_AVAILABILITY.available}u && componentComplete[0] == 1u);`
  );
  const {stableLabels, componentSlots} = addLiveObjectObservations(
    graph,
    buffers,
    columns,
    componentLabels,
    columns.freshObjectObservation
  );
  const extents = buffer('stable-image-extents', 'uint32', EXTENT_WORDS);
  addWalkaroundKernel(
    graph,
    'remap-live-image-extents',
    OBJECT_COUNT,
    [
      ['componentSlots', componentSlots],
      ['imageExtents', extents, 'write'],
      ['minimumColumn', extentColumns.minimumColumn],
      ['minimumRow', extentColumns.minimumRow],
      ['maximumColumn', extentColumns.maximumColumn],
      ['maximumRow', extentColumns.maximumRow]
    ],
    /* wgsl */ `
  let start = index * 4u;
  imageExtents[start] = ${IMAGE_GRID.width}u;
  imageExtents[start + 1u] = ${IMAGE_GRID.height}u;
  imageExtents[start + 2u] = 0u;
  imageExtents[start + 3u] = 0u;
  for (var component = 0u; component < ${OBJECT_COUNT}u; component++) {
    if (componentSlots[component] != index) { continue; }
    imageExtents[start] = minimumColumn[component];
    imageExtents[start + 1u] = minimumRow[component];
    imageExtents[start + 2u] = maximumColumn[component];
    imageExtents[start + 3u] = maximumRow[component];
  }
`
  );
  return {stableLabels, extents, componentCount, componentComplete};
}

/** Use the composed flow to distinguish an observed background from a missing sample. */
export function addWalkaroundLabelPublication(
  graph: WalkaroundGraph,
  buffers: WalkaroundBuffers,
  columns: WalkaroundColumns,
  freshLabels: Column<'uint32'>,
  freshnessInputs: readonly ('frame' | 'freshObjectObservation')[],
  freshCondition: string,
  live: boolean
): void {
  const sampleMatches = buffers.column('label-sample-matches', 'uint32', PIXELS);
  addWalkaroundKernel(
    graph,
    'certify-label-sample',
    PIXELS,
    [
      ...getBindings(
        columns,
        [
          ...(live ? [] : (['frame', 'exactLabels'] as const)),
          'composedFlowU',
          'composedFlowV',
          'previousLabels',
          'previousLabelValidity'
        ],
        []
      ),
      ['sampleMatches', sampleMatches, 'write']
    ],
    live ? CERTIFY_LIVE_BACKGROUND_SAMPLE : CERTIFY_REPLAY_LABEL_SAMPLE,
    IMAGE_WGSL
  );
  addWalkaroundKernel(
    graph,
    'publish-instance-mask',
    PIXELS,
    [
      ['freshLabels', freshLabels],
      ...getBindings(
        columns,
        [
          ...freshnessInputs,
          ...(live ? (['validity'] as const) : []),
          'warpedLabels',
          'warpedValidity'
        ],
        ['labels', 'labelValidity']
      ),
      ['sampleMatches', sampleMatches]
    ],
    publishLabels(live, freshCondition),
    IMAGE_WGSL
  );
}

/** One exact parallel grouped reduction over the three scripted fixture labels. */
export function addReplayImageExtents(
  graph: WalkaroundGraph,
  buffers: WalkaroundBuffers,
  columns: WalkaroundColumns
): Column<'uint32'> {
  const extents = buffers.column('replay-image-extents', 'uint32', EXTENT_WORDS);
  addWalkaroundKernel(
    graph,
    'initialize-replay-image-extents',
    OBJECT_COUNT,
    [['imageExtents', extents, 'write']],
    /* wgsl */ `
  let start = index * 4u;
  imageExtents[start] = IMAGE_WIDTH;
  imageExtents[start + 1u] = IMAGE_HEIGHT;
  imageExtents[start + 2u] = 0u;
  imageExtents[start + 3u] = 0u;
`,
    IMAGE_WGSL
  );
  addWalkaroundKernel(
    graph,
    'reduce-replay-image-extents',
    PIXELS,
    [...getBindings(columns, ['frame', 'exactLabels'], []), ['imageExtents', extents, 'atomic']],
    /* wgsl */ `
  let slot = exactLabels[index];
  if (frame[8] == 0.0 || slot >= ${OBJECT_COUNT}u) { return; }
  let start = slot * 4u;
  let column = index % IMAGE_WIDTH;
  let row = index / IMAGE_WIDTH;
  atomicMin(&imageExtents[start], column);
  atomicMin(&imageExtents[start + 1u], row);
  atomicMax(&imageExtents[start + 2u], column);
  atomicMax(&imageExtents[start + 3u], row);
`,
    IMAGE_WGSL
  );
  return extents;
}

export function addWalkaroundImageBoxes(
  graph: WalkaroundGraph,
  columns: WalkaroundColumns,
  extents: Column<'uint32'> | undefined,
  freshnessInputs: readonly ('frame' | 'freshObjectObservation')[],
  freshCondition: string
): void {
  addWalkaroundKernel(
    graph,
    'publish-instance-extents',
    OBJECT_COUNT,
    [
      ...getBindings(
        columns,
        [...freshnessInputs, 'warpedBoxes', 'warpedBoxAge', 'warpedBoxValidity'],
        ['boxes', 'boxAge', 'boxValidity']
      ),
      ...(extents ? [['imageExtents', extents] as const] : [])
    ],
    /* wgsl */ `
  let start = index * 4u;
  ${
    extents
      ? /* wgsl */ `
  if (${freshCondition}) {
    let present = imageExtents[start] < IMAGE_WIDTH;
    boxes[start] = select(0.0, f32(imageExtents[start]) - 0.5, present);
    boxes[start + 1u] = select(0.0, f32(imageExtents[start + 1u]) - 0.5, present);
    boxes[start + 2u] = select(0.0, f32(imageExtents[start + 2u]) + 0.5, present);
    boxes[start + 3u] = select(0.0, f32(imageExtents[start + 3u]) + 0.5, present);
    boxValidity[index] = u32(present);
    boxAge[index] = 0u;
    return;
  }`
      : ''
  }
  for (var word = 0u; word < 4u; word++) { boxes[start + word] = warpedBoxes[start + word]; }
  boxValidity[index] = warpedBoxValidity[index];
  boxAge[index] = warpedBoxAge[index];
`,
    IMAGE_WGSL
  );
}
