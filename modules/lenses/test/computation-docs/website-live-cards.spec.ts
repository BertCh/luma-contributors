// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, Fragment} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import {page, userEvent} from 'vitest/browser';
import {useLiveSlot} from '../../../../website/src/components/catalog/use-live-slot';
import {extractExample} from '../../../../website/src/components/meta/examples';
import {SCENARIOS} from '../../../../website/src/components/meta/pages/building-blocks/data';
import {pageData as contractPageData} from '../../../../website/src/components/meta/pages/contract/data';
import {TopicCardFigure} from '../../../../website/src/components/meta/topic-card-figure';
import {TopicCardVisual} from '../../../../website/src/components/meta/topic-card-visual';
import {Card} from '../../../../website/src/components/ui/card';
import {getLensViewModel} from '../../../../website/src/lens/index';
import '../../../../website/src/styles/tokens.css';
import '../../../../website/src/styles/components.css';
import {FIGURE_TOPICS, FIRST_FRAMES} from './website-live-card-reference';

// The root Vitest server omits the website catalog plugin. These figures do not use catalog rows.
vi.mock('../../../../website/src/catalog/index', () => ({
  catalog: [],
  getEntry: () => undefined
}));

type FigureTopic = keyof typeof FIRST_FRAMES;

function TopicCardFixture({slug}: {slug: FigureTopic}) {
  const {ref, handlers, live} = useLiveSlot();
  return createElement(
    'div',
    {...handlers, ref, className: 'topic-card-slot'},
    createElement(Card, {
      interactive: true,
      media: createElement(TopicCardVisual, {slug, live, models: {}}),
      title: createElement('a', {href: '#fixture-topic'}, slug)
    })
  );
}

async function getFullSizeFigure(slug: FigureTopic) {
  switch (slug) {
    case 'data-on-the-gpu': {
      const {PolygonOffsetsFigure} = await import(
        '../../../../website/src/components/meta/pages/data-on-the-gpu/figures'
      );
      return createElement(PolygonOffsetsFigure);
    }
    case 'building-blocks': {
      const [{CompactionFigure}, model] = await Promise.all([
        import('../../../../website/src/components/meta/pages/building-blocks/compaction-figure'),
        getLensViewModel(SCENARIOS.timeWindow)
      ]);
      if (!model) throw new Error('Missing time-window recording');
      return createElement(CompactionFigure, {model});
    }
    case 'iteration': {
      const {SearchFigure} = await import(
        '../../../../website/src/components/meta/pages/iteration/figures'
      );
      return createElement(SearchFigure);
    }
    case 'contract': {
      const {AnatomyFigure} = await import(
        '../../../../website/src/components/meta/pages/contract/anatomy-figure'
      );
      return createElement(AnatomyFigure, {
        example: {code: extractExample(contractPageData.examples['serviceAreas']), html: null}
      });
    }
    case 'workflows': {
      const {OneGraphFigure} = await import(
        '../../../../website/src/components/meta/pages/workflows/one-graph-figure'
      );
      return createElement(OneGraphFigure);
    }
  }
}

function mountFixture() {
  const cardHost = document.createElement('div');
  cardHost.style.cssText = 'position:fixed;top:24px;left:16px;width:280px;max-width:90vw';
  const fullHost = document.createElement('div');
  fullHost.style.cssText = 'position:fixed;top:0;left:0;width:960px;visibility:hidden';
  document.body.append(cardHost, fullHost);
  const cardRoot = createRoot(cardHost);
  const fullRoot = createRoot(fullHost);
  return {
    cardHost,
    fullHost,
    cardRoot,
    fullRoot,
    destroy() {
      cardRoot.unmount();
      fullRoot.unmount();
      cardHost.remove();
      fullHost.remove();
    }
  };
}

function dispatchPointer(
  surface: Element,
  type: 'pointerover' | 'pointerout',
  pointerType: string
) {
  surface.dispatchEvent(new PointerEvent(type, {bubbles: true, pointerType, isPrimary: true}));
}

function normalizeFrame(svg: SVGSVGElement) {
  const copy = svg.cloneNode(true) as SVGSVGElement;
  const markers = new Map<string, string>();
  copy.querySelectorAll('marker[id]').forEach((marker, index) => {
    const originalId = marker.id;
    expect(document.getElementById(originalId)?.closest('svg')).toBe(svg);
    marker.id = `arrow-${index}`;
    markers.set(`url(#${originalId})`, `url(#${marker.id})`);
  });
  for (const element of copy.querySelectorAll('[marker-end]')) {
    const reference = markers.get(element.getAttribute('marker-end') ?? '');
    if (!reference) throw new Error('The workflow arrow does not reference a local marker');
    element.setAttribute('marker-end', reference);
  }
  return copy.outerHTML;
}

function getPaint(element: Element) {
  const {fill, stroke, fontFamily, fontSize} = getComputedStyle(element);
  return {fill, stroke, fontFamily, fontSize};
}

function getSelectedPolygonPaint(svg: SVGSVGElement) {
  const selected = svg.querySelector('.dotg-feature[data-selected="true"]');
  const fill = selected?.querySelector('.dotg-feature__fill');
  const ring = selected?.querySelector('.dotg-feature__ring[data-hole="true"]');
  if (!fill || !ring) throw new Error('Missing selected polygon fill or hole ring');
  const {stroke, strokeWidth, strokeDasharray} = getComputedStyle(ring);
  return {fill: getComputedStyle(fill).fill, stroke, strokeWidth, strokeDasharray};
}

function getCompactionValues(svg: SVGSVGElement) {
  return {
    flags: Array.from(svg.querySelectorAll('[data-compaction-flag]'), mark =>
      Number(mark.getAttribute('data-compaction-flag'))
    ),
    packedRows: Array.from(svg.querySelectorAll('[data-compaction-slot]'), label => ({
      slot: Number(label.getAttribute('data-compaction-slot')),
      id: Number(label.textContent)
    }))
  };
}

function expectReadableCompactionLabels(svg: SVGSVGElement) {
  const {left, right, top, bottom} = svg.getBoundingClientRect();
  const labels = svg.querySelectorAll('text');
  expect(labels).toHaveLength(2 + FIRST_FRAMES['building-blocks'].packedIds.length);
  for (const label of labels) {
    const transform = label.getScreenCTM();
    if (!transform) throw new Error('Missing compaction label screen transform');
    const renderedSize =
      Number.parseFloat(getComputedStyle(label).fontSize) * Math.hypot(transform.c, transform.d);
    expect(Number.isFinite(renderedSize)).toBe(true);
    expect(renderedSize).toBeGreaterThanOrEqual(12);
    const bounds = label.getBoundingClientRect();
    expect(bounds.left).toBeGreaterThanOrEqual(left);
    expect(bounds.right).toBeLessThanOrEqual(right);
    expect(bounds.top).toBeGreaterThanOrEqual(top);
    expect(bounds.bottom).toBeLessThanOrEqual(bottom);
  }
}

test.each(FIGURE_TOPICS)('%s matches the initial data from its full-size page', async slug => {
  const fixture = mountFixture();
  const {innerWidth, innerHeight} = window;
  try {
    if (slug === 'building-blocks') {
      await page.viewport(390, 844);
      expect(window.innerWidth).toBe(390);
    }
    fixture.cardRoot.render(createElement(TopicCardFixture, {slug}));
    const getPoster = () => fixture.cardHost.querySelector('.topic-card__thumb-svg svg');
    await expect.poll(getPoster, {timeout: 8000}).not.toBeNull();
    const poster = getPoster()?.outerHTML;

    const slot = fixture.cardHost.querySelector('.topic-card-slot')!;
    dispatchPointer(slot, 'pointerover', 'mouse');
    const reference = FIRST_FRAMES[slug];
    const getLive = () =>
      fixture.cardHost.querySelector<SVGSVGElement>(`.topic-card__figure ${reference.svg}`);
    await expect.poll(getLive, {timeout: 8000}).not.toBeNull();
    const live = getLive()!;
    // Read the card before a page component can load its own stylesheet.
    const firstPaint = getPaint(live.querySelector('text')!);
    const polygonPaint = slug === 'data-on-the-gpu' ? getSelectedPolygonPaint(live) : undefined;
    if (slug === 'building-blocks') expectReadableCompactionLabels(live);
    if (polygonPaint) expect(polygonPaint.strokeWidth).toBe('2.5px');
    fixture.fullRoot.render(await getFullSizeFigure(slug));
    const fullSelector = slug === 'building-blocks' ? FIRST_FRAMES[slug].fullSvg : reference.svg;
    const getFull = () => fixture.fullHost.querySelector<SVGSVGElement>(fullSelector);
    // The full-size figure arrives through a lazy import; a cold module graph can exceed the
    // default one second poll, as in the sweep that failed at 1.2 s while this run took 2 s.
    await expect.poll(getFull, {timeout: 8000}).not.toBeNull();
    const full = getFull()!;
    expect(live.getAttribute('aria-label')).toContain(reference.description);
    if (slug === 'building-blocks') {
      const {flags, packedIds} = FIRST_FRAMES[slug];
      const values = getCompactionValues(live);
      expect(values).toEqual({
        flags,
        packedRows: packedIds.map((id, slot) => ({slot, id}))
      });
      expect(values).toEqual(getCompactionValues(full));
    } else {
      expect(normalizeFrame(live)).toBe(normalizeFrame(full));
      expect(firstPaint).toEqual(getPaint(full.querySelector('text')!));
    }
    if (polygonPaint) expect(polygonPaint).toEqual(getSelectedPolygonPaint(full));
    expect(live.getBoundingClientRect().width).toBeLessThanOrEqual(
      fixture.cardHost.getBoundingClientRect().width
    );
    expect(getComputedStyle(live).pointerEvents).toBe('none');
    const links = fixture.cardHost.querySelectorAll('a');
    expect(links).toHaveLength(1);
    const {left, top, width, height} = live.getBoundingClientRect();
    expect(document.elementFromPoint(left + width / 2, top + height / 2)).toBe(links[0]);

    dispatchPointer(slot, 'pointerout', 'mouse');
    await expect.poll(() => getPoster()?.outerHTML).toBe(poster);
    expect(live.isConnected).toBe(false);
  } finally {
    fixture.destroy();
    if (slug === 'building-blocks') await page.viewport(innerWidth, innerHeight);
  }
});

test('touch keeps the poster, keyboard focus activates it, and an offscreen card releases it', async () => {
  const fixture = mountFixture();
  const slug = 'data-on-the-gpu';
  try {
    fixture.cardRoot.render(
      createElement(
        Fragment,
        null,
        createElement('button', {type: 'button'}, 'Before card'),
        createElement(TopicCardFixture, {slug}),
        createElement('button', {type: 'button'}, 'After card')
      )
    );
    const getFigure = () => fixture.cardHost.querySelector('.topic-card__figure');
    const getLink = () => fixture.cardHost.querySelector('a');
    await expect.poll(getLink).not.toBeNull();
    const slot = fixture.cardHost.querySelector('.topic-card-slot')!;
    dispatchPointer(slot, 'pointerover', 'touch');
    await new Promise(resolve => window.setTimeout(resolve, 150));
    expect(fixture.cardHost.querySelector('.topic-card__thumb-svg svg')).not.toBeNull();
    expect(getFigure()).toBeNull();
    dispatchPointer(slot, 'pointerout', 'touch');

    fixture.cardHost.querySelector('button')?.focus();
    await userEvent.tab();
    expect(document.activeElement).toBe(getLink());
    await expect.poll(getFigure).not.toBeNull();
    const firstFigure = getFigure()!;
    fixture.cardHost.style.left = '-2000px';
    await expect.poll(getFigure).toBeNull();
    expect(firstFigure.isConnected).toBe(false);
    fixture.cardHost.style.left = '16px';
    await expect.poll(getFigure).not.toBeNull();
    await userEvent.tab();
    expect(document.activeElement).toBe(fixture.cardHost.querySelector('button:last-child'));
    await expect.poll(getFigure).toBeNull();
  } finally {
    fixture.destroy();
  }
});

test('reduced motion, late completions, and unavailable figures keep the original poster', async () => {
  const fixture = mountFixture();
  fixture.cardHost.style.height = '175px';
  let reducedMotion = true;
  const media = new EventTarget();
  Object.defineProperty(media, 'matches', {get: () => reducedMotion});
  const matchMedia = vi.spyOn(window, 'matchMedia').mockReturnValue(media as MediaQueryList);
  let finishLoad!: (figure: typeof Figure) => void;
  function Figure() {
    return createElement('svg', {'aria-label': 'Loaded figure'});
  }
  const pending = new Promise<typeof Figure>(resolve => {
    finishLoad = resolve;
  });
  const load = vi
    .fn<() => Promise<typeof Figure | undefined>>()
    .mockReturnValueOnce(pending)
    .mockResolvedValueOnce(undefined)
    .mockRejectedValueOnce(new Error('Figure could not be loaded'))
    .mockResolvedValue(Figure);
  const changeMotion = (reduced: boolean) => {
    reducedMotion = reduced;
    media.dispatchEvent(new Event('change'));
  };
  const nextPaint = () =>
    new Promise<void>(resolve =>
      requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
    );
  try {
    fixture.cardRoot.render(createElement(TopicCardFigure, {load, poster: 'Original poster'}));
    await expect.poll(() => fixture.cardHost.textContent).toBe('Original poster');
    await nextPaint();
    expect(load).not.toHaveBeenCalled();
    changeMotion(false);
    await expect.poll(() => load.mock.calls.length).toBe(1);
    changeMotion(true);
    await nextPaint();
    finishLoad(Figure);
    await nextPaint();
    expect(fixture.cardHost.textContent).toBe('Original poster');

    for (const attempt of [2, 3]) {
      changeMotion(false);
      await expect.poll(() => load.mock.calls.length).toBe(attempt);
      await nextPaint();
      expect(fixture.cardHost.textContent).toBe('Original poster');
      changeMotion(true);
      await nextPaint();
    }
    changeMotion(false);
    await expect
      .poll(() => fixture.cardHost.querySelector('.topic-card__figure svg'))
      .not.toBeNull();
    changeMotion(true);
    await expect.poll(() => fixture.cardHost.textContent).toBe('Original poster');
  } finally {
    fixture.destroy();
    matchMedia.mockRestore();
  }
});
