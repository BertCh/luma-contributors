// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COORDINATE_SYSTEM, type Layer} from '@deck.gl/core';
import {PathLayer, ScatterplotLayer, TextLayer} from '@deck.gl/layers';
import {GPU_MAP_MATCHING_NONE} from '@luma-contributors/analysis/gpu-network';
import type {SceneContext, SceneInstance} from '../scene';
import {TRACE_FLOW_ZONE_NAMES} from './trace-flow-data';
import {runTraceFlowJourney} from './trace-flow-journey.compute';
import {TRACE_FLOW_COLORS, type TraceFlowJourneyOptions} from './trace-flow-journey.scene';

const STREET_LAYER_ID = 'trace-flow-streets';
const FIX_LAYER_ID = 'trace-flow-fixes';

export async function createTraceFlowJourney(
  context: SceneContext<TraceFlowJourneyOptions>
): Promise<SceneInstance<TraceFlowJourneyOptions>> {
  context.setStatus('Matching walking traces and fitting demand');
  const result = await runTraceFlowJourney(context.device, context.signal);
  const {journey, cleaning, matching, edges, od} = result;
  const retainedBySourceRow = new Map(
    Array.from(cleaning.sourceRows, (row, index) => [row, index] as const)
  );
  const fixes = journey.sourceFixes.map((fix, row) => {
    const retainedRow = retainedBySourceRow.get(row);
    const street =
      retainedRow === undefined ? GPU_MAP_MATCHING_NONE : matching.edgeIds[retainedRow];
    const kind =
      retainedRow === undefined
        ? 'removed'
        : street === GPU_MAP_MATCHING_NONE
          ? 'unmatched'
          : 'matched';
    return {...fix, street, kind} as const;
  });
  const streets = journey.originalEdges.map((edge, row) => ({
    ...edge,
    path: [journey.nodeCoordinates[edge.from], journey.nodeCoordinates[edge.to]],
    observed: edges.observedVolume[row],
    assigned: edges.assignedVolume[row]
  }));
  const zoneLabels = journey.nodeCoordinates
    .map((position, row) => ({position, name: TRACE_FLOW_ZONE_NAMES[row]}))
    .filter(zone => zone.name.length > 0);
  context.setReadout('cleaning', journey.sourceFixes.length - cleaning.sourceRows.length);
  context.setReadout('unmatched', fixes.filter(fix => fix.kind === 'unmatched').length);
  context.setReadout('od-summary', `${result.trips.count} trips in ${od.pairCount} pairs`);
  context.setChart('od-comparison', {
    kind: 'dumbbell',
    aLabel: 'Observed trips',
    bLabel: 'Fitted trips',
    formatX: value => value.toFixed(2),
    rows: Array.from(od.origins, (originSlot, row) => ({
      label: `${TRACE_FLOW_ZONE_NAMES[od.originNodes[originSlot]]} → ${TRACE_FLOW_ZONE_NAMES[od.destinationNodes[row]]}`,
      a: od.flows[row],
      b: od.fitted[row]
    }))
  });
  context.setReadout('coefficient', `${result.fit.summary[0].toFixed(2)} per minute`);
  context.setReadout('assigned', result.assignment.totalLoadedDemand.toFixed(2));
  context.setStatus('');

  let view = context.options.view;
  return {
    getCompiledGraphs: () => [],
    encode() {},
    destroy() {},
    setOption(_option, _value, options) {
      view = options.view;
      context.requestLayers();
    },
    getLayers(): Layer[] {
      const overlay = {depthCompare: 'always', depthWriteEnabled: false} as const;
      const layers: Layer[] = [
        new PathLayer<(typeof streets)[number]>({
          id: STREET_LAYER_ID,
          data: streets,
          coordinateSystem: COORDINATE_SYSTEM.LNGLAT,
          getPath: street => street.path,
          getColor: street =>
            view === 'fixes' || street[view] === 0
              ? [...TRACE_FLOW_COLORS.network]
              : [...TRACE_FLOW_COLORS[view]],
          widthUnits: 'pixels',
          getWidth: street => (view === 'fixes' ? 2 : 2 + 2 * street[view]),
          capRounded: true,
          pickable: true,
          parameters: overlay,
          updateTriggers: {getColor: [view], getWidth: [view]}
        })
      ];
      if (view === 'fixes') {
        layers.push(
          new ScatterplotLayer<(typeof fixes)[number]>({
            id: FIX_LAYER_ID,
            data: fixes,
            coordinateSystem: COORDINATE_SYSTEM.LNGLAT,
            getPosition: fix => fix.position,
            getFillColor: fix => [...TRACE_FLOW_COLORS[fix.kind]],
            radiusUnits: 'pixels',
            getRadius: fix => (fix.kind === 'matched' ? 4 : 7),
            pickable: true,
            parameters: overlay
          })
        );
      }
      layers.push(
        new TextLayer<(typeof zoneLabels)[number]>({
          id: 'trace-flow-zone-labels',
          data: zoneLabels,
          coordinateSystem: COORDINATE_SYSTEM.LNGLAT,
          getPosition: zone => zone.position,
          getText: zone => zone.name,
          getSize: 13,
          getPixelOffset: [0, -12],
          getColor: context.ground() === 'dark' ? [235, 235, 239] : [30, 38, 51],
          parameters: overlay
        })
      );
      return layers;
    },
    getTooltip({info}) {
      if (info.layer?.id === STREET_LAYER_ID) {
        const street = streets[info.index];
        if (!street) return null;
        return {
          title: `Street ${street.id}`,
          rows: [
            {label: 'Observed traversals', value: street.observed},
            {label: 'Assigned demand', value: street.assigned.toFixed(2), unit: 'trips'},
            {label: 'Travel cost', value: street.cost, unit: 'minutes'}
          ]
        };
      }
      if (info.layer?.id === FIX_LAYER_ID) {
        const fix = fixes[info.index];
        if (!fix) return null;
        return {
          title: `Walk ${fix.walkId}`,
          rows: [
            {label: 'Elapsed time', value: fix.seconds, unit: 'seconds'},
            {
              label: 'Matching',
              value:
                fix.kind === 'matched'
                  ? `Street ${fix.street}`
                  : fix.kind === 'removed'
                    ? 'Removed by speed screen'
                    : 'No street in range'
            }
          ]
        };
      }
      return null;
    }
  };
}
