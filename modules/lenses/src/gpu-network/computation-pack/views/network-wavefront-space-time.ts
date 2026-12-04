// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUComputationCapture} from '@luma-contributors/analysis/computation-record';
import {CARD_COLORS} from '../../../computation-views/encoding/card-tokens';
import {provenancePatternDefs} from '../../../computation-views/encoding/provenance';
import type {ViewContext} from '../../../computation-views/registry/view-registration';
import {h, type ViewElementNode} from '../../../computation-views/view-node';
import {getDatumKeySpace, getPinnedEntity} from '../../../computation-views/views/record-queries';
import {sampleEvenly} from '../../../computation-views/views/result-view';
import type {NetworkWavefrontModel} from './network-wavefront-view';

export {sampleEvenly};

// Fixed display budgets bound the size of a static twin and the number of pickable DOM marks.
const MAXIMUM_REACHED_MARK_COUNT = 256;
const MAXIMUM_UNREACHED_MARK_COUNT = 96;
const MAXIMUM_EDGE_MARK_COUNT = 512;
const MAXIMUM_ROUND_TICK_COUNT = 40;
const MAXIMUM_GAP_MARK_COUNT = 40;
const MAXIMUM_REPLAY_FRAME_COUNT = 3;
const MAXIMUM_LABELED_GAP_COUNT = 6;
const AXIS_HORIZONTAL = 105;
const BASE_VERTICAL = 350;
const FIRST_ROUND_HEIGHT = 26;
const ITERATION_HEIGHT = 220;

/** Archive evidence for a projection. Missing ranges are inclusive and use actual round numbers. */
export type NetworkWavefrontSpaceTimeModel = {
  wavefront: NetworkWavefrontModel;
  observedRounds: number[];
  missingRounds: {firstRound: number; lastRound: number}[];
  missingRoundCount: number;
  reachedNodeCount: number;
};

/** Keeps one node outside the sampling budget for a pin or a single resolved selection. */
export function getWavefrontNodeFocus(context: ViewContext): {
  pinned: number | undefined;
  retained: number | undefined;
} {
  const pinned = getDatumKeySpace(context) === 'node' ? getPinnedEntity(context) : undefined;
  const highlightedNodes = context.selections?.get('node')?.highlighted;
  const selected = highlightedNodes?.size === 1 ? highlightedNodes.keys().next().value : undefined;
  return {pinned, retained: pinned ?? selected};
}

export function buildNetworkWavefrontSpaceTime(
  wavefront: NetworkWavefrontModel,
  snapshots: readonly GPUComputationCapture[]
): NetworkWavefrontSpaceTimeModel {
  const observedRounds = [...new Set(snapshots.map(snapshot => snapshot.iteration!))];
  const missingRounds: NetworkWavefrontSpaceTimeModel['missingRounds'] = [];
  let missingRoundCount = 0;
  for (let index = 1; index < observedRounds.length; index++) {
    const previousRound = observedRounds[index - 1];
    const round = observedRounds[index];
    if (round - previousRound > 1) {
      missingRounds.push({firstRound: previousRound + 1, lastRound: round - 1});
      missingRoundCount += round - previousRound - 1;
    }
  }
  return {
    wavefront,
    observedRounds,
    missingRounds,
    missingRoundCount,
    reachedNodeCount: wavefront.arrivals.filter(Number.isFinite).length
  };
}

/** Places the first finite readback for each node above a separate network context plane. */
export function renderNetworkWavefrontSpaceTime(
  model: NetworkWavefrontSpaceTimeModel,
  context: ViewContext,
  renderReplay: (capture: GPUComputationCapture, context: ViewContext) => ViewElementNode
): ViewElementNode {
  const {wavefront, observedRounds, missingRounds} = model;
  const colors = CARD_COLORS[context.ground];
  const firstRound = observedRounds[0];
  const lastRound = observedRounds[observedRounds.length - 1];
  const iterationHeight = (round: number, offset = 0) =>
    FIRST_ROUND_HEIGHT +
    (ITERATION_HEIGHT * (round - firstRound + offset)) / (lastRound - firstRound);
  const axisVertical = (round: number, offset = 0) =>
    BASE_VERTICAL - iterationHeight(round, offset);
  // The shared planar fit sets the spatial scale. This affine tilt keeps height independent of XY.
  const projectPlane = (horizontal: number, vertical: number): [number, number] => [
    362 + 0.62 * (horizontal - 320) + 0.16 * (vertical - 180),
    BASE_VERTICAL + 0.34 * (vertical - 180)
  ];
  const planePoints = wavefront.points.map(point =>
    projectPlane(...wavefront.projection.project(...point))
  );
  const pointText = ([horizontal, vertical]: readonly [number, number]) =>
    `${horizontal.toFixed(2)} ${vertical.toFixed(2)}`;
  const drawnEdges = sampleEvenly(wavefront.edges, MAXIMUM_EDGE_MARK_COUNT);
  const reachedNodes: number[] = [];
  const unreachedNodes: number[] = [];
  wavefront.arrivals.forEach((round, node) => {
    (Number.isFinite(round) ? reachedNodes : unreachedNodes).push(node);
  });
  reachedNodes.sort((left, right) => wavefront.arrivals[left] - wavefront.arrivals[right]);
  const displayedNodes = new Set([
    ...sampleEvenly(unreachedNodes, MAXIMUM_UNREACHED_MARK_COUNT),
    ...sampleEvenly(reachedNodes, MAXIMUM_REACHED_MARK_COUNT)
  ]);
  const {pinned, retained} = getWavefrontNodeFocus(context);
  if (retained !== undefined && planePoints[retained]) {
    displayedNodes.delete(retained);
    displayedNodes.add(retained);
  }

  const drawnRounds = sampleEvenly(observedRounds, MAXIMUM_ROUND_TICK_COUNT);
  const drawnGaps = sampleEvenly(missingRounds, MAXIMUM_GAP_MARK_COUNT);
  let previousLabelVertical = Infinity;
  const replayFrames = sampleEvenly(wavefront.replays, MAXIMUM_REPLAY_FRAME_COUNT);
  const gapText = missingRounds
    .slice(0, MAXIMUM_LABELED_GAP_COUNT)
    .map(({firstRound, lastRound}) =>
      firstRound === lastRound ? String(firstRound) : `${firstRound}–${lastRound}`
    );
  if (missingRounds.length > gapText.length) gapText.push('…');
  const missingRoundSummary = missingRounds.length
    ? `${model.missingRoundCount} rounds lack a readback (${gapText.join(', ')}).`
    : 'Every round between the first and last observations has a readback.';
  return h(
    'section',
    {class: 'lens-view lens-network-wavefront', 'data-wavefront-projection': 'space-time'},
    h(
      'svg',
      {
        class: 'cv-figure',
        width: 640,
        height: 440,
        style: 'max-width:100%;height:auto',
        viewBox: '0 0 640 440',
        role: 'img',
        'aria-label': 'First finite network observations by location and iteration'
      },
      h('polygon', {
        points: [
          [0, 0],
          [640, 0],
          [640, 360],
          [0, 360]
        ]
          .map(([horizontal, vertical]) => pointText(projectPlane(horizontal, vertical)))
          .join(' '),
        fill: colors['paper'],
        stroke: colors['frame-border']
      }),
      h('path', {
        d: drawnEdges
          .map(
            ([source, destination]) =>
              `M${pointText(planePoints[source])}L${pointText(planePoints[destination])}`
          )
          .join(''),
        fill: 'none',
        stroke: colors['context-line'],
        'data-provenance': 'readback',
        'data-wavefront-topology': true
      }),
      h('text', {x: 135, y: 430, fill: colors['ink'], 'font-size': 13}, 'Network locations'),
      h(
        'text',
        {x: AXIS_HORIZONTAL, y: 84, fill: colors['ink'], 'font-size': 13, 'text-anchor': 'end'},
        'Iteration'
      ),
      drawnGaps.map(({firstRound: first, lastRound: last}) =>
        h(
          'line',
          {
            x1: AXIS_HORIZONTAL,
            x2: AXIS_HORIZONTAL,
            y1: axisVertical(first, -0.5),
            y2: axisVertical(last, 0.5),
            stroke: colors['muted'],
            'stroke-dasharray': '3 3',
            'data-first-missing-round': first,
            'data-last-missing-round': last
          },
          h(
            'title',
            null,
            first === last ? `Missing round ${first}` : `Missing rounds ${first}–${last}`
          )
        )
      ),
      drawnRounds.map(round => {
        const vertical = axisVertical(round);
        const showLabel =
          round === firstRound ||
          round === lastRound ||
          (previousLabelVertical - vertical >= 16 && vertical - axisVertical(lastRound) >= 16);
        if (showLabel) previousLabelVertical = vertical;
        return h(
          'g',
          {'data-observed-round': round, 'data-provenance': 'readback'},
          h('title', null, `Observed round ${round}`),
          h('line', {
            x1: AXIS_HORIZONTAL - 5,
            x2: AXIS_HORIZONTAL + 5,
            y1: vertical,
            y2: vertical,
            stroke: colors['ink']
          }),
          showLabel &&
            h(
              'text',
              {
                x: AXIS_HORIZONTAL - 9,
                y: vertical + 4,
                fill: colors['ink'],
                'font-size': 11,
                'text-anchor': 'end'
              },
              String(round)
            )
        );
      }),
      [...displayedNodes].map(node => {
        const round = wavefront.arrivals[node];
        const reached = Number.isFinite(round);
        const [horizontal, baseVertical] = planePoints[node];
        const vertical = reached ? baseVertical - iterationHeight(round) : baseVertical;
        const label = reached
          ? `Node ${node}, first finite at observed round ${round}`
          : `Node ${node}, no finite readback`;
        return h(
          'g',
          null,
          pinned === node &&
            reached &&
            h('line', {
              x1: horizontal,
              x2: horizontal,
              y1: baseVertical,
              y2: vertical,
              stroke: colors['highlight'],
              'stroke-dasharray': '2 2'
            }),
          h(
            'circle',
            {
              cx: horizontal,
              cy: vertical,
              r: pinned === node ? 5 : reached ? 3 : 2.5,
              fill: reached ? colors['output'] : 'none',
              stroke:
                pinned === node ? colors['highlight'] : reached ? colors['paper'] : colors['muted'],
              'data-action': 'pick',
              'data-axis': 'entity',
              'data-key-space': 'node',
              'data-key': node,
              'data-provenance': 'readback',
              'data-wavefront-node': reached ? 'first-finite' : 'unreached',
              'data-iteration': reached ? round : undefined,
              'aria-label': label
            },
            h('title', null, label)
          )
        );
      })
    ),
    h(
      'p',
      null,
      'Height shows the first observed round with a finite value. Open circles on the network plane mark nodes with no finite readback.'
    ),
    h('p', null, missingRoundSummary),
    (displayedNodes.size < wavefront.points.length || drawnEdges.length < wavefront.edges.length) &&
      h(
        'p',
        {class: 'cv-note'},
        `Showing ${displayedNodes.size} of ${wavefront.points.length} nodes and ${drawnEdges.length} of ${wavefront.edges.length} edges.`
      ),
    (drawnRounds.length < observedRounds.length || drawnGaps.length < missingRounds.length) &&
      h(
        'p',
        {class: 'cv-note'},
        `Axis shows ${drawnRounds.length} of ${observedRounds.length} observation ticks and ${drawnGaps.length} of ${missingRounds.length} missing ranges.`
      ),
    replayFrames.length > 0 &&
      h(
        'div',
        null,
        h(
          'p',
          null,
          `${replayFrames.length} of ${wavefront.replays.length} replay frames. Hatched marks show finite values in the replay.`
        ),
        h(
          'div',
          {class: 'cv-key-frames lens-key-frames'},
          replayFrames.map((capture, index) => {
            const frameContext = {
              ...context,
              idPrefix: `${context.idPrefix}-space-time-replay-${index}`,
              options: {...context.options, size: 'thumbnail'}
            };
            const label = `Replay · round ${capture.iteration}`;
            return h(
              'figure',
              {'data-replay-round': capture.iteration, 'data-provenance': 'replay'},
              h(
                'svg',
                {viewBox: '0 0 640 360', width: 128, role: 'img', 'aria-label': label},
                provenancePatternDefs(frameContext.idPrefix, context.ground),
                renderReplay(capture, frameContext)
              ),
              h('figcaption', null, label)
            );
          })
        )
      ),
    h('p', null, wavefront.caption),
    h('p', null, wavefront.projection.statement)
  );
}
