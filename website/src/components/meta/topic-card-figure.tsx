// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Component, type ComponentType, type ReactNode, useEffect, useRef, useState} from 'react';
import {getLensViewModel} from '../../lens/index';
import type {TopicSlug} from './topic-slugs';

type FigureLoader = () => Promise<ComponentType | undefined>;

const FIGURES: Partial<Record<TopicSlug, FigureLoader>> = {
  'data-on-the-gpu': async () =>
    (await import('./pages/data-on-the-gpu/polygon-offsets-diagram')).PolygonOffsetsDiagram,
  'building-blocks': async () => {
    const {SCENARIOS} = await import('./pages/building-blocks/data');
    // The full page uses the same recording to decide whether the compaction figure is available.
    if (!(await getLensViewModel(SCENARIOS.timeWindow))) return undefined;
    return (await import('./pages/building-blocks/compaction-figure')).CompactionThumbnail;
  },
  iteration: async () => (await import('./pages/iteration/frontier-bars')).FrontierBars,
  contract: async () =>
    (await import('./pages/contract/contributor-anatomy-diagram')).ContributorAnatomyDiagram,
  workflows: async () => (await import('./pages/workflows/one-graph-figure')).OneGraphDiagram
};

export function getTopicCardFigure(slug: TopicSlug): FigureLoader | undefined {
  return FIGURES[slug];
}

class FigureFallback extends Component<
  {poster: ReactNode; children: ReactNode},
  {failed: boolean}
> {
  override state = {failed: false};

  static getDerivedStateFromError() {
    return {failed: true};
  }

  override render() {
    return this.state.failed ? this.props.poster : this.props.children;
  }
}

function LoadedFigure({load, poster}: {load: FigureLoader; poster: ReactNode}) {
  const [Figure, setFigure] = useState<ComponentType>();
  useEffect(() => {
    let disposed = false;
    void load().then(
      figure => {
        if (!disposed && figure) setFigure(() => figure);
      },
      // A missing chunk or recording leaves the original poster in place.
      () => {}
    );
    return () => {
      disposed = true;
    };
  }, [load]);

  return Figure ? (
    <FigureFallback poster={poster}>
      <div className="topic-card__figure" aria-hidden="true">
        <Figure />
      </div>
    </FigureFallback>
  ) : (
    poster
  );
}

/** Mounted by the index's live slot. Like card canvases, the figure mounts only in view. */
export function TopicCardFigure({load, poster}: {load: FigureLoader; poster: ReactNode}) {
  const surface = useRef<HTMLDivElement>(null);
  const [showFigure, setShowFigure] = useState(false);
  useEffect(() => {
    if (!surface.current || !window.IntersectionObserver || !window.matchMedia) return;
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let visible = false;
    const update = () => setShowFigure(visible && !motion.matches);
    const observer = new IntersectionObserver(entries => {
      visible = entries.at(-1)?.isIntersecting ?? false;
      update();
    });
    observer.observe(surface.current);
    motion.addEventListener('change', update);
    return () => {
      observer.disconnect();
      motion.removeEventListener('change', update);
    };
  }, []);

  return (
    <div ref={surface} className="topic-card__live">
      {showFigure ? <LoadedFigure load={load} poster={poster} /> : poster}
    </div>
  );
}
