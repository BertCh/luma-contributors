// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PathLayer, PolygonLayer, ScatterplotLayer, TextLayer} from '@deck.gl/layers';
import {SpatialAnalysisResources} from '../../engine/resources';
import {SummaryReader} from '../../engine/summary-reader';
import type {SceneContext, SceneInstance} from '../scene';
import {
  getLivingAtlasFrame,
  getLivingAtlasPosition,
  LIVING_ATLAS_CAMERA_PATH,
  LIVING_ATLAS_FLOW_NODES,
  LIVING_ATLAS_LABELS,
  LIVING_ATLAS_ROUTES,
  type LivingAtlasFrame
} from './living-atlas-data';
import {createLivingAtlasGraph} from './living-atlas-graph';
import {createLivingAtlasReadback, type LivingAtlasDisplay} from './living-atlas-readback';

export type LivingAtlasOptions = {showStraightRoutes: boolean};

const ANCHORS = LIVING_ATLAS_LABELS.map(({id, name, anchor}) => ({
  id,
  name,
  position: getLivingAtlasPosition(anchor)
}));
const STRAIGHT_ROUTES = LIVING_ATLAS_ROUTES.map(({id, source, destination}) => ({
  id,
  path: [
    getLivingAtlasPosition(LIVING_ATLAS_FLOW_NODES[source]),
    getLivingAtlasPosition(LIVING_ATLAS_FLOW_NODES[destination])
  ]
}));

export async function createLivingAtlas(
  context: SceneContext<LivingAtlasOptions>
): Promise<SceneInstance<LivingAtlasOptions>> {
  const resources = new SpatialAnalysisResources(context.device, 'living-atlas');
  try {
    context.signal.throwIfAborted();
    const history = resources.createBuffer(
      'history',
      new Uint32Array(LIVING_ATLAS_LABELS.length * 4)
    );
    const atlas = await createLivingAtlasGraph(resources, history);
    context.signal.throwIfAborted();
    const timingResources = resources.track(
      new SpatialAnalysisResources(context.device, 'living-atlas-timing')
    );
    const timingHistory = timingResources.createBuffer('history', history.byteLength);
    const timingAtlas = await createLivingAtlasGraph(
      timingResources,
      timingHistory,
      'living-atlas-timing'
    );
    context.signal.throwIfAborted();

    const readback = createLivingAtlasReadback(atlas.outputs);
    let latestFrame: LivingAtlasFrame | undefined;
    let copiedFrame: LivingAtlasFrame | undefined;
    let display: LivingAtlasDisplay | undefined;
    let replayTimer: ReturnType<typeof setTimeout> | undefined;

    const reader = new SummaryReader(resources, 'living-atlas', readback.sources, bytes => {
      if (!copiedFrame || context.signal.aborted) return;
      display = readback.decode(bytes, copiedFrame);
      context.setReadout('labelCount', display.labels.length);
      context.setReadout('buildingCount', display.buildings.length);
      context.setReadout('changes', `+${display.appearanceCount} / −${display.disappearanceCount}`);
      context.setReadout(
        'complete',
        display.labelsComplete && display.buildingsComplete ? 'Complete' : 'Incomplete'
      );
      context.requestLayers();
    });

    function replayCameraPath(): void {
      clearTimeout(replayTimer);
      function showFrame(index: number): void {
        if (context.signal.aborted) return;
        context.flyTo(LIVING_ATLAS_CAMERA_PATH[index], {transitionMs: 0});
        if (index + 1 < LIVING_ATLAS_CAMERA_PATH.length) {
          replayTimer = setTimeout(() => showFrame(index + 1), 900);
        }
      }
      showFrame(0);
    }

    return {
      // The shell measures these graphs by submitting them repeatedly outside Deck's frame.
      getCompiledGraphs: () => [timingAtlas.compiled],
      encode(commandEncoder, {viewport}) {
        if (context.signal.aborted) return;
        const frame = getLivingAtlasFrame(viewport);
        if (atlas.encode(commandEncoder, frame)) {
          latestFrame = frame;
          reader.markStale();
          timingAtlas.writeFrame(frame);
          // Seed measurement with this camera's committed history in queue order.
          commandEncoder.copyBufferToBuffer({
            sourceBuffer: history,
            destinationBuffer: timingHistory,
            size: history.byteLength
          });
        }
        // Advance history even during a read. Update the projection only when a new copy is recorded.
        const wasPending = reader.isPending;
        reader.flush(commandEncoder);
        if (!wasPending && reader.isPending) copiedFrame = latestFrame;
      },
      getLayers() {
        const dark = context.ground() === 'dark';
        return [
          new PolygonLayer<LivingAtlasDisplay['buildings'][number]>({
            id: 'living-atlas-buildings',
            data: display?.buildings ?? [],
            getPolygon: building => building.polygon,
            getFillColor: dark ? [27, 104, 117, 225] : [166, 217, 217, 235],
            getLineColor: dark ? [105, 217, 217, 240] : [21, 104, 112, 245],
            lineWidthMinPixels: 1,
            pickable: true
          }),
          new PathLayer<(typeof STRAIGHT_ROUTES)[number]>({
            id: 'living-atlas-straight-routes',
            data: STRAIGHT_ROUTES,
            visible: context.options.showStraightRoutes,
            getPath: route => route.path,
            getColor: dark ? [191, 201, 211, 150] : [62, 81, 99, 150],
            widthMinPixels: 1
          }),
          new PathLayer<LivingAtlasDisplay['flows'][number]>({
            id: 'living-atlas-bundled-routes',
            data: display?.flows ?? [],
            getPath: route => route.path,
            getColor: dark ? [255, 164, 88, 230] : [180, 72, 24, 230],
            getWidth: 3,
            widthUnits: 'pixels',
            jointRounded: true,
            pickable: true
          }),
          new ScatterplotLayer<(typeof ANCHORS)[number]>({
            id: 'living-atlas-label-anchors',
            data: ANCHORS,
            getPosition: label => label.position,
            getFillColor: dark ? [227, 239, 248] : [27, 39, 58],
            radiusUnits: 'pixels',
            getRadius: 3,
            pickable: true
          }),
          new TextLayer<LivingAtlasDisplay['labels'][number]>({
            id: 'living-atlas-labels',
            data: display?.labels ?? [],
            getPosition: label => label.position,
            getText: label => label.name,
            getPixelOffset: label => label.offset,
            getTextAnchor: 'middle',
            getAlignmentBaseline: 'center',
            getSize: 13,
            fontFamily: 'monospace',
            fontWeight: 700,
            characterSet: 'auto',
            background: true,
            backgroundPadding: [4, 2],
            getColor: label =>
              dark
                ? [230, 243, 250, Math.round(255 * label.opacity)]
                : [22, 38, 58, Math.round(255 * label.opacity)],
            getBackgroundColor: dark ? [19, 31, 46, 240] : [252, 251, 242, 240],
            updateTriggers: {getColor: dark},
            parameters: {depthCompare: 'always', depthWriteEnabled: false}
          })
        ];
      },
      onAction(id) {
        if (id === 'replayCamera') replayCameraPath();
      },
      setOption() {
        context.requestLayers();
      },
      onGroundChange: () => context.requestLayers(),
      onThemeChange: () => context.requestLayers(),
      getTooltip({info}) {
        const feature = info.object as {id: number; name?: string} | undefined;
        return feature ? `${feature.name ?? 'Feature'} ${feature.id}` : null;
      },
      destroy() {
        clearTimeout(replayTimer);
        reader.stop();
        resources.destroy();
      }
    };
  } catch (error) {
    resources.destroy();
    throw error;
  }
}
