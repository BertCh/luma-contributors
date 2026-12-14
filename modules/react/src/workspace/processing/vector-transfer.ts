// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../map/features';
import {createSum} from '../../statistics/numeric';
import {getGrid, getBand, gridPolygon, cellCenter} from './raster-grid';
import type {ProcessingTool, ToolRun, ToolField, ToolInput, ToolValues} from './types';
import {
  createCandidateBudget,
  createCheckpoint,
  getOutputFieldConflict,
  getTarget,
  preserveVectorSummary
} from './vector-common';
import {loadTopology, type Topology, type TopologyGeometry} from './vector-topology';

// Integrate sin(latitude) d(longitude) along straight lon/lat segments. In contrast
// to a trapezoid rule this is additive when the overlay splits a sloping edge.
// Only area ratios are used, so angular units and the common radius cancel.
function ringArea(ring: number[][]) {
  const radians = Math.PI / 180;
  const reference = Math.sin(ring[0][1] * radians);
  const sum = createSum();
  for (let index = 1; index < ring.length; index++) {
    const [start, first] = ring[index - 1];
    const [end, second] = ring[index];
    const half = ((second - first) * radians) / 2;
    const average = Math.sin(((first + second) * radians) / 2) * (half ? Math.sin(half) / half : 1);
    sum.add((end - start) * (average - reference));
  }
  return Math.abs(sum.value());
}

function area(topology: Topology, shape: TopologyGeometry) {
  const geometry = topology.write(shape, 2);
  if (!geometry) return 0;
  const polygons =
    geometry.type === 'Polygon'
      ? [geometry.coordinates]
      : geometry.type === 'MultiPolygon'
        ? geometry.coordinates
        : [];
  let total = 0;
  for (const polygon of polygons) {
    for (const [index, ring] of polygon.entries()) total += (index ? -1 : 1) * ringArea(ring);
  }
  return total;
}

type PolygonIndex = ReturnType<Topology['buildIndex']>;

async function checkPartitions(input: ToolRun, partitions: {index: PolygonIndex; name: string}[]) {
  const charge = createCandidateBudget(
    500_000,
    'More than 500,000 partition candidates. Filter the source areas or use fewer target zones.'
  );
  const checkpoint = createCheckpoint(input, 'Checking transfer partitions');
  const total = partitions.reduce((count, {index}) => count + index.shapes.length, 0);
  const queries: number[][] = [];
  for (const {index} of partitions) {
    for (const shape of index.shapes) {
      await checkpoint(queries.length, total * 3);
      const nearby = index.query(shape);
      charge(nearby.length);
      queries.push(nearby);
    }
  }
  let completed = 0;
  for (const {index, name} of partitions) {
    for (const [row, shape] of index.shapes.entries()) {
      await checkpoint(total + completed, total * 3);
      const nearby = queries[completed++];
      for (const [position, other] of nearby.entries()) {
        if (other >= row) break;
        if (position > 0 && position % 1024 === 0)
          await checkpoint(total + completed - 1 + position / nearby.length, total * 3);
        if (shape.relate(index.shapes[other], '2********'))
          throw new Error(`Overlapping areas in ${name}. Use non-overlapping zones for transfers.`);
      }
    }
  }
}

function showsLedger(values: ToolValues, weighted: boolean) {
  return Boolean(values['ledger']) && (weighted || values['mode'] !== 'rate');
}

function transferFields(weighted: boolean, ledger: boolean) {
  return ledger
    ? ['coverage', 'allocated', 'unallocated']
    : ['transferred', weighted ? 'sourceShares' : 'coverage'];
}

function getTransferConflict(input: ToolInput, values: ToolValues, weighted: boolean) {
  const ledger = showsLedger(values, weighted);
  return getOutputFieldConflict(
    ledger ? input.layer : getTarget(input, values),
    transferFields(weighted, ledger)
  );
}

function getDensity(input: ToolRun, topology: Topology, targets: PolygonIndex) {
  const layer = getTarget(input, input.values, 'ancillary');
  const grid = getGrid({
    layer,
    kind: layer.kind,
    layers: input.layers,
    rows: layer.features.map((_, row) => row)
  });
  const band = getBand(layer, grid, input.values['density']);
  const {
    width,
    height,
    spacing,
    origin: [west, north]
  } = grid;
  const east = west + width * spacing[0];
  const south = north - height * spacing[1];
  const cells = Array.from(
    grid.rows,
    (_, index): MapFeature => ({
      type: 'Feature',
      geometry: gridPolygon([west, south, east, north], width, height, index),
      properties: {}
    })
  );
  const owners = new Map<number, number>();
  const charge = createCandidateBudget(
    500_000,
    'More than 500,000 cell ownership candidates. Use fewer cells or target zones.'
  );
  function owner(index: number) {
    const saved = owners.get(index);
    if (saved !== undefined) return saved;
    const point = topology.read({type: 'Point', coordinates: cellCenter(grid, index)});
    const nearby = targets.query(point);
    charge(nearby.length);
    const found = nearby.find(row => targets.shapes[row].intersects(point)) ?? -1;
    owners.set(index, found);
    return found;
  }
  return {band, owner, cells: topology.buildIndex(cells), layer};
}

async function transfer(input: ToolRun, weighted: boolean) {
  const {values, layer, rows} = input;
  const target = getTarget(input, values);
  const conflict = getTransferConflict(input, values, weighted);
  if (conflict) throw new Error(conflict);
  const column = layer.columns.find(item => item.key === values['field']);
  if (!column) throw new Error('Choose a numeric source field.');
  const topology = await loadTopology(input);
  const sources = topology.buildIndex(rows.map(row => layer.features[row]));
  const targets = topology.buildIndex(target.features);
  const totalRows = rows.length + targets.shapes.length;
  await checkPartitions(input, [
    {index: sources, name: layer.name},
    {index: targets, name: target.name}
  ]);
  const checkpoint = createCheckpoint(input, 'Transferring values');
  const cells = weighted ? getDensity(input, topology, targets) : undefined;
  const recipients = cells?.cells ?? targets;
  const rate = !weighted && values['mode'] === 'rate';
  const showLedger = showsLedger(values, weighted);
  const results = targets.shapes.map(() => ({
    total: createSum(),
    weights: createSum(),
    overlap: createSum()
  }));
  const ledger: MapFeature[] = [];
  const unassigned = createSum();
  const charge = createCandidateBudget(
    500_000,
    'More than 500,000 candidate pairs. Filter the source or use fewer cells.'
  );

  for (const [index, shape] of sources.shapes.entries()) {
    await checkpoint(totalRows * 2 + index, totalRows * 3);
    const value = column.values[rows[index]];
    if (!Number.isFinite(value) || (weighted && value < 0))
      throw new Error(
        'Filter out missing source values. Density redistribution also needs nonnegative totals.'
      );
    const sourceArea = area(topology, shape);
    if (!(sourceArea > 0)) throw new Error('Each source area must have positive area.');
    const contributions = new Map<number, number>();
    const denominator = createSum();
    const covered = createSum();
    const nearby = recipients.query(shape);
    charge(nearby.length);
    for (const [position, row] of nearby.entries()) {
      if (position > 0 && position % 1024 === 0)
        await checkpoint(totalRows * 2 + index + position / nearby.length, totalRows * 3);
      const overlap = area(topology, shape.intersection(recipients.shapes[row]));
      if (!(overlap > 0)) continue;
      const density = cells ? cells.band[row] : 1;
      if (!Number.isFinite(density) || density < 0)
        throw new Error('Density must be finite and nonnegative in every overlapping cell.');
      const weight = density * overlap;
      denominator.add(weight);
      covered.add(overlap);
      const owner = cells ? cells.owner(row) : row;
      if (owner < 0) continue;
      contributions.set(owner, (contributions.get(owner) ?? 0) + weight);
      results[owner].overlap.add(overlap);
    }
    const coverage = Math.min(1, covered.value() / sourceArea);
    if (!Number.isFinite(denominator.value()))
      throw new Error('Density weights exceed numeric range.');
    const assigned = createSum();
    for (const [owner, weight] of contributions) {
      const share = denominator.value() ? (weight / denominator.value()) * coverage : 0;
      const amount = value * share;
      results[owner].total.add(amount);
      results[owner].weights.add(share);
      assigned.add(amount);
    }
    const source = layer.features[rows[index]];
    unassigned.add(value - assigned.value());
    if (showLedger) {
      ledger.push({
        ...source,
        properties: {
          ...source.properties,
          coverage,
          allocated: assigned.value(),
          unallocated: value - assigned.value()
        }
      });
    }
  }

  const features: MapFeature[] = [];
  for (const [row, feature] of target.features.entries()) {
    await checkpoint(totalRows * 2 + rows.length + row, totalRows * 3);
    const {total, weights, overlap} = results[row];
    const amount = rate
      ? weights.value()
        ? total.value() / weights.value()
        : null
      : total.value();
    if (amount !== null && !Number.isFinite(amount))
      throw new Error('Transferred value exceeds numeric range.');
    features.push({
      ...feature,
      properties: {
        ...feature.properties,
        transferred: amount,
        ...(cells
          ? {sourceShares: weights.value()}
          : {coverage: Math.min(1, overlap.value() / area(topology, targets.shapes[row]))})
      }
    });
  }
  const name = showLedger ? 'Allocation ledger' : weighted ? 'Redistributed' : 'Transferred';
  const method = cells
    ? 'density from ' + cells.layer.name + ' · ' + values['density']
    : rate
      ? 'share-weighted rate'
      : 'area share';
  return preserveVectorSummary(
    showLedger ? layer : target,
    {
      name: name + ' · ' + column.key,
      source:
        `${layer.name} → ${target.name} · ${method} · planar overlays, spherical area` +
        (rate ? '' : ' · unallocated ' + unassigned.value().toLocaleString()),
      features: showLedger ? ledger : features,
      style: {field: showLedger ? 'unallocated' : 'transferred'}
    },
    transferFields(weighted, showLedger)
  );
}

const sourceField: ToolField = {key: 'field', label: 'Source value', type: 'numeric'};
const targetField: ToolField = {
  key: 'target',
  label: 'Target zones',
  type: 'layer',
  kinds: ['polygon']
};
const ledgerField: ToolField = {
  key: 'ledger',
  label: 'Show allocation ledger by source',
  type: 'boolean',
  default: false
};

export const transferTools: ProcessingTool[] = [
  {
    id: 'change-of-support',
    name: 'Areal interpolation',
    group: 'Overlay',
    question: 'How do I transfer values to different boundaries?',
    description:
      'Intersect non-overlapping zones in longitude and latitude. Split totals by spherical area share, retaining uncovered mass, or average rates using source shares. Filter missing values first.',
    output: 'Target layer with transferred values and coverage fractions, or a source ledger.',
    engine: 'CPU',
    kinds: ['polygon'],
    templates: ['change-of-support'],
    contributors: ['addChangeOfSupportRecipe'],
    fields: [
      sourceField,
      targetField,
      {
        key: 'mode',
        type: 'select',
        label: 'Measure',
        default: 'total',
        options: [
          {value: 'total', label: 'Total · split by area'},
          {value: 'rate', label: 'Rate · weighted average'}
        ]
      },
      {...ledgerField, when: {key: 'mode', value: 'total'}}
    ],
    validate: (input, values) => getTransferConflict(input, values, false),
    run: input => transfer(input, false)
  },
  {
    id: 'dasymetric-redistribution',
    name: 'Dasymetric redistribution',
    group: 'Overlay',
    question: 'How do I allocate totals using a density grid?',
    description:
      'Weight source overlaps by cell area and density. Whole cells belong to the zone containing their center, with boundary ties going to the first zone. Mass outside the grid, without a target or with zero total weight stays unallocated.',
    output: 'Totals by target or a ledger of allocated and unallocated mass by source.',
    engine: 'CPU',
    kinds: ['polygon'],
    templates: ['dasymetric-redistribution'],
    contributors: ['addDasymetricRedistributionRecipe'],
    fields: [
      {...sourceField, label: 'Nonnegative total'},
      targetField,
      {
        type: 'layer',
        key: 'ancillary',
        label: 'Density grid',
        kinds: ['polygon', 'point'],
        hint: 'Use regular points or rectangular cells, with no gaps over the source areas.'
      },
      {type: 'numeric', key: 'density', label: 'Density', from: 'ancillary'},
      ledgerField
    ],
    validate: (input, values) =>
      values['target'] === values['ancillary']
        ? 'Choose a separate density grid and target layer.'
        : getTransferConflict(input, values, true),
    run: input => transfer(input, true)
  }
];
