// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readNumericAttribute, type MapFeature} from '../../map/features';
import {createSum} from '../../statistics/numeric';
import type {MapDataset} from '../session';
import {reportProgress} from './motion-progress';
import type {ProcessingTool, ToolRun} from './types';
import {preserveVectorSummary} from './vector-common';

type Hexagons = typeof import('h3-js');
const MAXIMUM_CELLS = 65536;
const AUDIT_FIELDS = ['invalidFlow', 'flowStatus'];

function readIdentifier(value: unknown, hexagons: Hexagons) {
  // h3-js accepts split numbers too, but a single JSON number may already have lost low bits.
  if (typeof value !== 'string' || !/^[0-9a-f]{15}$/i.test(value)) return undefined;
  const identifier = value.toLowerCase();
  return hexagons.isValidCell(identifier) ? identifier : undefined;
}

function localBoundary(coordinates: number[][]) {
  if (
    coordinates.some(
      ([longitude], index) => index > 0 && Math.abs(coordinates[index - 1][0] - longitude) > 180
    )
  )
    throw new Error('Filter out H3 cells crossing the date line before mapping their boundaries.');
  return coordinates;
}

function cellFeature(
  hexagons: Hexagons,
  cell: string,
  properties: MapFeature['properties']
): MapFeature {
  return {
    type: 'Feature',
    properties: {cell, resolution: hexagons.getResolution(cell), ...properties},
    geometry: {type: 'Polygon', coordinates: [localBoundary(hexagons.cellToBoundary(cell, true))]}
  };
}

function readTotal(sum: ReturnType<typeof createSum>) {
  const value = sum.value();
  if (!Number.isFinite(value)) throw new Error('Cell total exceeds numeric range.');
  return value;
}

async function mapHexagons(input: ToolRun) {
  const {rows, layer, values} = input;
  const resolution = Number(values['resolution']);
  const field = String(values['weight'] || '');
  const hexagons = await import('h3-js');
  const cells = new Map<
    string,
    {total: ReturnType<typeof createSum>; count: number; validCount: number}
  >();
  for (const [index, row] of rows.entries()) {
    if (!(index % 4096))
      await reportProgress(input, (0.7 * index) / rows.length, 'Indexing observations');
    const {geometry, properties} = layer.features[row];
    if (geometry.type !== 'Point' && geometry.type !== 'MultiPoint')
      throw new Error('Choose point observations.');
    const value = field ? readNumericAttribute(properties[field]) : 1;
    for (const [longitude, latitude] of geometry.type === 'Point'
      ? [geometry.coordinates]
      : geometry.coordinates) {
      const cell = hexagons.latLngToCell(latitude, longitude, resolution);
      const data = cells.get(cell) ?? {total: createSum(), count: 0, validCount: 0};
      data.count++;
      if (Number.isFinite(value)) {
        data.validCount++;
        data.total.add(value);
      }
      cells.set(cell, data);
      if (cells.size > MAXIMUM_CELLS)
        throw new Error('Over 65,536 occupied H3 cells. Reduce resolution or filter the points.');
    }
  }
  const features: MapFeature[] = [];
  for (const [cell, data] of cells) {
    if (!(features.length % 4096))
      await reportProgress(
        input,
        0.7 + (0.3 * features.length) / cells.size,
        'Drawing occupied cells'
      );
    const sum = data.validCount ? readTotal(data.total) : null;
    features.push(
      cellFeature(hexagons, cell, {
        count: data.count,
        ...(field && {
          validCount: data.validCount,
          sum,
          mean: sum === null ? null : sum / data.validCount
        })
      })
    );
  }
  return {
    name: 'H3 · ' + layer.name,
    source:
      layer.name +
      ' · H3 resolution ' +
      resolution +
      (field ? ' · sum of ' + field : ' · position count'),
    features,
    style: {field: field ? 'sum' : 'count', palette: 'Viridis'}
  };
}

async function mapFlows(input: ToolRun) {
  const {layer, rows, values} = input;
  const output = values['product'];
  const hexagons = await import('h3-js');
  const cells = new Map<
    string,
    {incoming: ReturnType<typeof createSum>; outgoing: ReturnType<typeof createSum>}
  >();
  const borders = new Map<
    string,
    {
      first: string;
      second: string;
      forward: ReturnType<typeof createSum>;
      reverse: ReturnType<typeof createSum>;
    }
  >();
  const features: MapFeature[] = [];
  const resolutions = new Set<number>();
  function getTotals(cell: string) {
    const totals = cells.get(cell) ?? {incoming: createSum(), outgoing: createSum()};
    cells.set(cell, totals);
    if (cells.size > MAXIMUM_CELLS) throw new Error('Filter to 65,536 H3 cells or fewer.');
    return totals;
  }
  let invalid = 0;
  for (const [index, row] of rows.entries()) {
    if (!(index % 2048))
      await reportProgress(input, (0.7 * index) / rows.length, 'Checking cell pairs');
    const feature = layer.features[row];
    const origin = readIdentifier(feature.properties[String(values['origin'])], hexagons);
    const destination = readIdentifier(feature.properties[String(values['destination'])], hexagons);
    const flow = readNumericAttribute(feature.properties[String(values['flow'])]);
    const issue = !origin
      ? 'Invalid origin'
      : !destination
        ? 'Invalid destination'
        : hexagons.getResolution(origin) !== hexagons.getResolution(destination)
          ? 'Different resolutions'
          : !(flow >= 0)
            ? 'Invalid flow'
            : '';
    let adjacent = false;
    if (!issue && origin && destination) {
      resolutions.add(hexagons.getResolution(origin));
      getTotals(origin).outgoing.add(flow);
      getTotals(destination).incoming.add(flow);
      adjacent = origin !== destination && hexagons.areNeighborCells(origin, destination);
      if (adjacent && output === 'borders') {
        const [first, second] =
          origin < destination ? [origin, destination] : [destination, origin];
        const key = first + ':' + second;
        const border = borders.get(key) ?? {
          first,
          second,
          forward: createSum(),
          reverse: createSum()
        };
        (origin === first ? border.forward : border.reverse).add(flow);
        borders.set(key, border);
      }
    } else invalid++;
    if (output === 'audit') {
      features.push({
        ...feature,
        properties: {
          ...feature.properties,
          invalidFlow: Number(Boolean(issue)),
          flowStatus:
            issue || (adjacent ? 'Neighbors' : origin === destination ? 'Same cell' : 'Distant')
        }
      });
    }
  }
  if (output !== 'audit' && resolutions.size > 1)
    throw new Error('Filter to one H3 resolution to avoid overlapping cells.');
  if (output === 'borders') {
    for (const {first, second, forward, reverse} of borders.values()) {
      if (!(features.length % 2048))
        await reportProgress(
          input,
          0.7 + (0.3 * features.length) / borders.size,
          'Mapping shared boundaries'
        );
      const edge = hexagons.cellsToDirectedEdge(first, second);
      const firstToSecond = readTotal(forward);
      const secondToFirst = readTotal(reverse);
      const exchange = firstToSecond + secondToFirst;
      if (!Number.isFinite(exchange)) throw new Error('Combined flow exceeds numeric range.');
      features.push({
        type: 'Feature',
        geometry: {
          type: 'LineString',
          coordinates: localBoundary(hexagons.directedEdgeToBoundary(edge, true))
        },
        properties: {
          first,
          second,
          firstToSecond,
          secondToFirst,
          exchange,
          netToSecond: firstToSecond - secondToFirst
        }
      });
    }
  } else if (output !== 'audit') {
    for (const [cell, {incoming, outgoing}] of cells) {
      if (!(features.length % 2048))
        await reportProgress(
          input,
          0.7 + (0.3 * features.length) / cells.size,
          'Mapping incoming and outgoing totals'
        );
      const inflow = readTotal(incoming);
      const outflow = readTotal(outgoing);
      features.push(cellFeature(hexagons, cell, {inflow, outflow, balance: inflow - outflow}));
    }
  }
  if (!features.length)
    throw new Error('No matching H3 flows. Choose row audit to check IDs, adjacency and amounts.');
  const dataset: MapDataset = {
    name: 'H3 flows · ' + layer.name,
    summary: [
      {label: 'Valid pairs', value: rows.length - invalid},
      {label: 'Rejected pairs', value: invalid},
      {label: 'Distinct cells', value: cells.size}
    ],
    source:
      layer.name +
      ' · ' +
      rows.length +
      ' pairs · ' +
      invalid +
      ' invalid · ' +
      (output === 'borders'
        ? 'Adjacent exchanges only'
        : output === 'audit'
          ? 'All selected pairs'
          : 'All valid pairs'),
    features,
    style:
      output === 'audit'
        ? {field: 'invalidFlow', palette: 'Ember'}
        : output === 'borders'
          ? {field: 'exchange', size: 5, palette: 'Viridis'}
          : {field: 'balance', method: 'symmetric' as const, palette: 'Diverging'}
  };
  return output === 'audit' ? preserveVectorSummary(layer, dataset, AUDIT_FIELDS) : dataset;
}

export const hexagonTools: ProcessingTool[] = [
  {
    id: 'h3-aggregate',
    name: 'H3 hexagon bins',
    group: 'Movement',
    question: 'Where are individual observations concentrated?',
    description:
      'Count every position, including each part of a multipoint. Optionally total and average finite measurements. Up to 65,536 local cells.',
    output: 'Occupied H3 polygons with exact cell IDs and counts',
    contributors: ['GPUPointToCell', 'GPUCellGeometry'],
    engine: 'CPU',
    kinds: ['point'],
    fields: [
      {
        key: 'resolution',
        label: 'H3 resolution',
        type: 'number',
        min: 0,
        max: 15,
        step: 1,
        default: 8
      },
      {key: 'weight', label: 'Measurement', type: 'numeric', optional: true}
    ],
    run: mapHexagons
  },
  {
    id: 'cell-flow-topology',
    name: 'H3 cell flows',
    group: 'Movement',
    question: 'Which neighboring cells exchange the most flow?',
    description:
      'Use exact 15-digit hexadecimal text IDs at one resolution and nonnegative amounts. Self and distant trips affect totals. Only adjacent cells share a mapped edge. Audit retains invalid records.',
    output: 'Cell balances, shared borders or a status per original row',
    engine: 'CPU',
    templates: ['cell-flow-topology'],
    contributors: ['addCellFlowTopologyRecipe'],
    fields: [
      {key: 'origin', label: 'Origin H3 ID', type: 'field', default: 'Origin'},
      {key: 'destination', label: 'Destination H3 ID', type: 'field', default: 'Destination'},
      {key: 'flow', label: 'Flow amount', type: 'numeric', default: 'Flow'},
      {
        key: 'product',
        label: 'Map',
        type: 'select',
        default: 'cells',
        options: [
          {value: 'cells', label: 'Inflow minus outflow'},
          {value: 'borders', label: 'Exchange across each border'},
          {value: 'audit', label: 'Row audit'}
        ]
      }
    ],
    validate: (_, values) =>
      values['origin'] === values['destination']
        ? 'Choose different origin and destination fields.'
        : undefined,
    run: mapFlows
  }
];
