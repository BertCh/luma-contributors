// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {LadderCoordinator} from '../../../src/computation-views/coordinator/ladder-coordinator';
import {mountLadderLens} from '../../../src/computation-views/hosts/mount-lens';
import {NETWORK_WAVEFRONT_SPACE_TIME_VIEW} from '../../../src/gpu-network/computation-pack/views/index';
import {
  makeArchivedWavefrontRecord,
  makeSparseWavefrontRecord,
  makeWavefrontRegistry
} from './network-wavefront-space-time-fixtures';

test.each([
  'light',
  'dark'
] as const)('space–time lens mounts sparse readbacks and replay on %s ground', ground => {
  const element = document.createElement('div');
  document.body.append(element);
  const record = makeSparseWavefrontRecord();
  // Make edge 1 connect nodes 0 and 2. Its row key is neither endpoint.
  record.captures.snapshots.find(capture => capture.id === 'offsets')!.values = [0, 2, 2, 2, 2];
  const mounted = mountLadderLens(element, {
    record,
    registry: makeWavefrontRegistry(),
    coordinator: new LadderCoordinator(),
    lensId: 'sparse-wavefront',
    rung: 'iterations',
    viewId: NETWORK_WAVEFRONT_SPACE_TIME_VIEW.id,
    params: {keySpace: 'edge'},
    bindings: {entity: 1},
    ground,
    reducedMotion: true
  });
  try {
    const figure = element.querySelector<SVGSVGElement>('[data-wavefront-projection] > svg')!;
    expect(figure).toBeInstanceOf(SVGSVGElement);
    const markers = Array.from(figure.querySelectorAll<SVGCircleElement>('[data-wavefront-node]'));
    expect(markers).toHaveLength(4);
    const arrivals = markers
      .filter(marker => marker.dataset['wavefrontNode'] === 'first-finite')
      .map(marker => [marker.dataset['key'], marker.dataset['iteration']]);
    expect(arrivals).toEqual([
      ['0', '4'],
      ['1', '9'],
      ['2', '11']
    ]);
    const nodeOne = figure.querySelector('[data-wavefront-node][data-key="1"]')!;
    expect(nodeOne.getAttribute('r')).toBe('3');
    expect(nodeOne.hasAttribute('data-state')).toBe(false);
    const middleTick = figure.querySelector('[data-observed-round="9"] line')!;
    // Five of seven elapsed rounds, independent of the number of rendered ticks.
    expect(Number(middleTick.getAttribute('y1'))).toBeCloseTo(166.85714285714286, 8);
    expect(figure.querySelector('[data-observed-round="6"]')).toBeNull();
    expect(
      figure
        .querySelector('[data-first-missing-round="5"][data-last-missing-round="8"]')
        ?.getAttribute('stroke-dasharray')
    ).toBe('3 3');

    const unreached = figure.querySelector<SVGCircleElement>('[data-wavefront-node="unreached"]')!;
    expect(unreached.dataset['key']).toBe('3');
    expect(unreached.getAttribute('fill')).toBe('none');
    expect(unreached.hasAttribute('data-iteration')).toBe(false);
    const replay = element.querySelector('[data-replay-round="6"]')!;
    expect(replay.querySelector('pattern')).toBeInstanceOf(SVGPatternElement);
    const replayOnly = replay.querySelector('[data-key="3"][data-provenance="replay"]')!;
    expect(replayOnly.getAttribute('fill')).toBe(
      'url(#sparse-wavefront-space-time-replay-0-hatched)'
    );
    expect(replay.querySelector('circle[cx="476"][cy="336"]')?.getAttribute('fill')).toBe(
      '#f1f1ef'
    );
    expect(replay.querySelector('[data-key="1"]')).toBeNull();

    unreached.dispatchEvent(new MouseEvent('click', {bubbles: true}));
    expect(mounted.controller.getState().clauses).toMatchObject([
      {keySpace: 'node', predicate: {kind: 'keys', keys: [3]}}
    ]);
    // Mount re-renders the SVG on selection. Pick node 0 from the new replay tree.
    element
      .querySelector('[data-replay-round="6"] [data-key="0"]')!
      .dispatchEvent(new MouseEvent('click', {bubbles: true}));
    expect(mounted.controller.getState().clauses).toMatchObject([
      {keySpace: 'node', predicate: {kind: 'keys', keys: [0]}}
    ]);
  } finally {
    mounted.dispose();
    element.remove();
  }
});

test('archived wavefront preserves replay raster pixels and node picking', async () => {
  const element = document.createElement('div');
  document.body.append(element);
  const mounted = mountLadderLens(element, {
    record: makeArchivedWavefrontRecord(),
    registry: makeWavefrontRegistry(),
    coordinator: new LadderCoordinator(),
    lensId: 'archived-wavefront',
    rung: 'iterations',
    viewId: NETWORK_WAVEFRONT_SPACE_TIME_VIEW.id,
    params: {keySpace: 'edge'},
    ground: 'light',
    bindings: {entity: 1}
  });
  try {
    const nodeOne = '[data-wavefront-node][data-key="1"]';
    const replayNodeOne = '[data-replay-round="18"] [data-key="1"]';
    expect(element.querySelector(nodeOne)).toBeNull();
    expect(element.querySelector(replayNodeOne)).toBeNull();
    expect(element.querySelector('[data-observed-round="270"]')).toBeNull();
    const replay = element.querySelector('[data-replay-round="18"] image')!;
    expect(replay.getAttribute('data-provenance')).toBe('replay');
    const raster = new Image();
    raster.src = replay.getAttribute('href')!;
    await raster.decode();
    expect([raster.naturalWidth, raster.naturalHeight]).toEqual([96, 54]);
    const canvas = document.createElement('canvas');
    canvas.width = 96;
    canvas.height = 54;
    const pixels = canvas.getContext('2d')!;
    pixels.drawImage(raster, 0, 0);
    // Archive node 1 is finite in the replay and at a hatch pixel. Around node 737
    // none of the replay's finite nodes cover its center pixel.
    expect(Array.from(pixels.getImageData(64, 48, 1, 1).data)).toEqual([89, 89, 89, 255]);
    expect(Array.from(pixels.getImageData(33, 8, 1, 1).data)).toEqual([241, 241, 239, 255]);

    // A real node selection retains the sampled-out node in both panels while the edge pin stays active.
    mounted.dispatch({type: 'pick', axis: 'entity', keySpace: 'node', keys: [1]});
    expect(element.querySelector(nodeOne)?.getAttribute('data-iteration')).toBe('32');
    expect(element.querySelector(nodeOne)?.getAttribute('data-state')).toBe('highlight');
    expect(element.querySelector(nodeOne)?.getAttribute('r')).toBe('3');
    element.querySelector(replayNodeOne)!.dispatchEvent(new MouseEvent('click', {bubbles: true}));
    expect(mounted.controller.getState().clauses).toMatchObject([
      {keySpace: 'node', predicate: {kind: 'keys', keys: [1]}}
    ]);
  } finally {
    mounted.dispose();
    element.remove();
  }
});
