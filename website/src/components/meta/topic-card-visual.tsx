// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The picture on each how-it-works index card: an activated page figure or luma.gl scene,
// with a static SVG poster for prerendering and fallback.

import {useMemo} from 'react';
import {GpuCanvas} from '../../gpu/gpu-canvas';
import type {GpuSceneLoader} from '../../gpu/types';
import {layoutLensGraph} from '../../lens/layout-graph';
import type {LensViewModel} from '../../lens/types';
import {makeFlowGraph} from './lens-graph-panel';
import {makePackageFlowGraph} from './package-layers';
import {createFlowSceneLoader, type FlowSceneOptions} from './scenes/flow-scene';
import {createMapSceneLoader} from './scenes/map-scene';
import {createTilingSceneLoader, createTilingStore} from './scenes/tiling-scene';
import {createWorkgroupSceneLoader, DEFAULT_WORKGROUP_GRID} from './scenes/workgroup-scene';
import {getTopicCardFigure, TopicCardFigure} from './topic-card-figure';
import {TopicThumb} from './topic-thumbs';
import type {TopicSlug} from './topics';
import './meta.css';

const CARD_ASPECT_RATIO = 16 / 10;
const CARD_GRAPH_LAYOUT = {
  nodeWidth: 188,
  nodeHeight: 42,
  layerGap: 64,
  rowGap: 14,
  padding: 22,
  targetWidth: 1040
};

function makeGraphLoader(
  model: LensViewModel | undefined,
  options: FlowSceneOptions
): GpuSceneLoader | undefined {
  return model
    ? createFlowSceneLoader(
        makeFlowGraph(model, layoutLensGraph(model, CARD_GRAPH_LAYOUT)),
        options
      )
    : undefined;
}

export type TopicCardModels = {
  density?: LensViewModel;
  moran?: LensViewModel;
};

export function TopicCardVisual({
  slug,
  models,
  live
}: {
  slug: TopicSlug;
  models: TopicCardModels;
  live: boolean;
}) {
  const loader = useMemo<GpuSceneLoader | undefined>(() => {
    if (!live) return undefined;
    switch (slug) {
      case 'anatomy':
        return createWorkgroupSceneLoader(
          {
            ...DEFAULT_WORKGROUP_GRID,
            columns: 8,
            rows: 5,
            laneSide: 5,
            invocationCount: 8 * 5 * 25 - 33
          },
          {interaction: 'dispatch'}
        );
      case 'command-graph':
        return makeGraphLoader(models.moran, {interaction: 'dependencies'});
      case 'scheduling':
        return makeGraphLoader(models.density, {interaction: 'scrub'});
      case 'kernels':
        return createTilingSceneLoader(createTilingStore(32));
      case 'lenses':
        return models.density?.map ? createMapSceneLoader(models.density.map) : undefined;
      case 'this-page':
        return createWorkgroupSceneLoader(
          {
            ...DEFAULT_WORKGROUP_GRID,
            columns: 12,
            rows: 6,
            laneSide: 4,
            invocationCount: 12 * 6 * 16 - 21
          },
          {interaction: 'trail'}
        );
      case 'upstream-first':
        return createFlowSceneLoader(makePackageFlowGraph(), {
          interaction: 'dependencies',
          dependencyDepth: 'transitive'
        });
      default:
        return undefined;
    }
  }, [slug, models, live]);

  const thumb = (
    <div className="topic-card__thumb-svg">
      <TopicThumb slug={slug} />
    </div>
  );
  const figure = live ? getTopicCardFigure(slug) : undefined;
  if (figure) return <TopicCardFigure key={slug} load={figure} poster={thumb} />;
  if (!loader) return <div className="topic-card__live">{thumb}</div>;
  return (
    <div className="topic-card__live">
      <GpuCanvas
        scene={loader}
        fallback={thumb}
        seed={1}
        label={`Live picture for ${slug}`}
        aspectRatio={CARD_ASPECT_RATIO}
        interactive
        pointerSurface="card"
        hint={false}
      />
    </div>
  );
}
