// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test} from 'vitest';
import {getTopicCardFigure} from '../../../../website/src/components/meta/topic-card-figure';
import {TopicCardVisual} from '../../../../website/src/components/meta/topic-card-visual';
import {TopicThumb} from '../../../../website/src/components/meta/topic-thumbs';
import {TOPIC_SLUGS} from '../../../../website/src/components/meta/topic-slugs';
import {FIGURE_TOPICS, FIRST_FRAMES} from './website-live-card-reference';

test('only the five explanation cards register a figure and their first render is the original poster', () => {
  expect(TOPIC_SLUGS.filter(slug => getTopicCardFigure(slug))).toEqual(FIGURE_TOPICS);
  for (const slug of FIGURE_TOPICS) {
    const poster = renderToStaticMarkup(createElement(TopicThumb, {slug}));
    for (const live of [false, true]) {
      const markup = renderToStaticMarkup(createElement(TopicCardVisual, {slug, models: {}, live}));
      expect(markup).toContain(poster);
      expect(markup).not.toContain('topic-card__figure');
    }
  }
});

test.each(FIGURE_TOPICS)('%s uses the linked figure’s recorded or toy input', async slug => {
  const Figure = await getTopicCardFigure(slug)?.();
  if (!Figure) throw new Error(`Missing figure for ${slug}`);
  const markup = renderToStaticMarkup(createElement(Figure));
  expect(markup.replaceAll('&#x27;', "'")).toContain(FIRST_FRAMES[slug].description);

  // Check geometry/selection as well as its accessible description.
  switch (slug) {
    case 'data-on-the-gpu':
      expect(
        Array.from(markup.matchAll(/class="dotg-vertex__label">(\d+)<\/text>/g), match =>
          Number(match[1])
        )
      ).toEqual([4, 5, 6, 7, 8, 9, 10, 11]);
      expect(markup.match(/data-hole="true"/g)).toHaveLength(1);
      break;
    case 'building-blocks': {
      expect(
        Array.from(markup.matchAll(/data-compaction-flag="(\d+)"/g), match => Number(match[1]))
      ).toEqual(FIRST_FRAMES[slug].flags);
      expect(
        Array.from(markup.matchAll(/data-compaction-slot="(\d+)">(\d+)<\/text>/g), match => [
          Number(match[1]),
          Number(match[2])
        ])
      ).toEqual(FIRST_FRAMES[slug].packedIds.map((id, slot) => [slot, id]));
      const {CompactionDiagram} = await import(
        '../../../../website/src/components/meta/pages/building-blocks/compaction-figure'
      );
      const full = renderToStaticMarkup(createElement(CompactionDiagram));
      expect(full.match(/class="building-blocks-edge"/g)).toHaveLength(8);
      expect(full).toMatch(/M186 188 C222 188 216 34 252 34/);
      expect(full).toMatch(/M186 342 C222 342 216 188 252 188/);
      expect(full).not.toContain('data-dim="true"');
      break;
    }
    case 'iteration':
      expect(markup.match(/class="iteration-bars__bar"/g)).toHaveLength(38);
      expect(markup.match(/data-current="true"/g)).toHaveLength(1);
      expect(markup).toMatch(/class="iteration-bars__value"[^>]*>194<\/text>/);
      break;
    case 'contract':
      expect(markup.match(/data-active="true"/g)).toHaveLength(1);
      expect(markup).toMatch(/data-active="true" x="200"[^>]*><\/rect>/);
      break;
    case 'workflows':
      expect(
        Array.from(
          markup.matchAll(/class="workflows-graph__title workflows-graph__code">([^<]+)/g),
          match => match[1]
        )
      ).toEqual(['GPUContiguityWeights', 'GPUSpatialWeightsTransform', 'GPULocalMoran']);
      expect(markup.match(/class="workflows-graph__flow" marker-end=/g)).toHaveLength(2);
      break;
  }
});
