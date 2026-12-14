// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../map/features';
import type {MapLayer} from '../session';
import {getFloat32Summary} from './gpu/gv-7-precision';
import type {ToolRun, ProcessingTool} from './types';
import {
  createCheckpoint,
  getAttributeJoinSummary,
  getPrefix,
  getTarget,
  getVectorFloat32Fields
} from './vector-common';
import {checkWorkflowStepOutput, createWorkflowBudget} from './workflow-model';

export function createVectorOutputBudget({outputLimits}: ToolRun) {
  // Standalone publication uses the workspace cell cap. The workflow runner can
  // also supply its remaining row, cell and memory limits.
  return createWorkflowBudget({
    rows: Number.MAX_SAFE_INTEGER,
    estimatedBytes: Number.MAX_SAFE_INTEGER,
    ...outputLimits
  });
}

function splitParts(geometry: MapFeature['geometry']): MapFeature['geometry'][] {
  switch (geometry.type) {
    case 'MultiPoint':
      return geometry.coordinates.map(coordinates => ({type: 'Point', coordinates}));
    case 'MultiLineString':
      return geometry.coordinates.map(coordinates => ({type: 'LineString', coordinates}));
    case 'MultiPolygon':
      return geometry.coordinates.map(coordinates => ({type: 'Polygon', coordinates}));
    default:
      return [geometry];
  }
}

function boundary(geometry: MapFeature['geometry']): MapFeature['geometry'] {
  if (geometry.type !== 'MultiPolygon' && geometry.type !== 'Polygon')
    throw new Error('Boundary extraction requires polygons.');
  const rings = geometry.type === 'Polygon' ? geometry.coordinates : geometry.coordinates.flat();
  return rings.length === 1
    ? {type: 'LineString', coordinates: rings[0]}
    : {type: 'MultiLineString', coordinates: rings};
}

function getKey(feature: MapFeature, field: string, ignoreCase: boolean) {
  if (!Object.hasOwn(feature.properties, field)) return undefined;
  const value = feature.properties[field];
  if (value == null || (typeof value === 'number' && !Number.isFinite(value))) return undefined;
  if (typeof value === 'object') throw new Error('Join keys must be text, numbers or booleans.');
  const key = String(value).trim();
  if (!key) return undefined;
  return ignoreCase ? key.toLowerCase() : key;
}

function getMergedFloat32Summary(layer: MapLayer, rows: readonly number[], target: MapLayer) {
  const sourcePrecision = new Set(getVectorFloat32Fields(layer));
  const targetPrecision = new Set(getVectorFloat32Fields(target));
  if (!sourcePrecision.size && !targetPrecision.size) return undefined;
  const conflictingSourceFields = new Set<string>();
  if (targetPrecision.size) {
    for (const row of rows) {
      for (const field of Object.keys(layer.features[row].properties)) {
        if (targetPrecision.has(field) && !sourcePrecision.has(field)) {
          conflictingSourceFields.add(field);
        }
      }
    }
  }
  const targetKeys = new Set(target.keys);
  const retained = [
    ...[...sourcePrecision].filter(field => !targetKeys.has(field) || targetPrecision.has(field)),
    ...[...targetPrecision].filter(field => !conflictingSourceFields.has(field))
  ];
  return retained.length ? getFloat32Summary({...layer, keys: []}, retained) : undefined;
}

async function join(input: ToolRun) {
  const {layer, rows, values} = input;
  const checkpoint = createCheckpoint(input, 'Joining attributes');
  const target = getTarget(input, values);
  const prefix = getPrefix(layer.keys, 'joined');
  const field = String(values['field']);
  const foreign = String(values['foreign']);
  const ignoreCase = Boolean(values['ignoreCase']);
  const index = new Map<string, MapFeature[]>();
  const total = target.count + 2 * rows.length;
  for (const [row, feature] of target.features.entries()) {
    if (row % 512 === 0) await checkpoint(row, total);
    const key = getKey(feature, foreign, ignoreCase);
    if (key === undefined) continue;
    const matches = index.get(key) ?? [];
    if (matches.length && values['duplicates'] === 'reject')
      throw new Error('The lookup key is not unique. Choose the first match or keep all matches.');
    if (!matches.length || values['duplicates'] === 'all') matches.push(feature);
    index.set(key, matches);
  }
  const selected: {feature: MapFeature; matches?: MapFeature[]}[] = [];
  const unmatchedOnly = values['mode'] === 'unmatched';
  let outputCount = 0;
  let matched = 0;
  for (const [position, row] of rows.entries()) {
    if (position % 512 === 0) await checkpoint(target.count + position, total);
    const feature = layer.features[row];
    const key = getKey(feature, field, ignoreCase);
    const matches = key === undefined ? undefined : index.get(key);
    if (matches) matched++;
    if (unmatchedOnly ? matches : !matches && values['mode'] === 'inner') continue;
    selected.push({feature, matches});
    outputCount += matches?.length ?? 1;
  }
  if (!outputCount)
    throw new Error('No features in the result. Check the keys or choose a different join.');
  if (
    !unmatchedOnly &&
    (outputCount > 100_000 || outputCount * (target.keys.length + layer.keys.length) > 5_000_000)
  )
    throw new Error(
      'The join exceeds 100,000 features or five million cells. Filter the input or choose a single match.'
    );
  const lookupColumns = unmatchedOnly ? 0 : target.keys.length;
  createVectorOutputBudget(input).check(
    outputCount,
    outputCount * (1 + 2 * (lookupColumns + layer.keys.length)),
    () => {
      const emittedFields = new Set<string>();
      for (const {feature} of selected) {
        for (const key of Object.keys(feature.properties)) emittedFields.add(key);
      }
      return outputCount * (1 + 2 * (lookupColumns + emittedFields.size));
    }
  );
  const features: MapFeature[] = [];
  const empty = unmatchedOnly
    ? {}
    : Object.fromEntries(target.keys.map(key => [prefix + key, null]));
  for (const [position, {feature, matches}] of selected.entries()) {
    const processed = target.count + rows.length + position;
    if (position % 512 === 0) await checkpoint(processed, total);
    if (unmatchedOnly) {
      features.push(feature);
      continue;
    }
    const lookup = matches ?? [null];
    for (const [index, match] of lookup.entries()) {
      if (index > 0 && index % 512 === 0)
        await checkpoint(processed + index / lookup.length, total);
      const properties = {...feature.properties, ...empty};
      if (match) {
        for (const [key, value] of Object.entries(match.properties))
          properties[prefix + key] = value;
      }
      features.push({...feature, properties});
    }
  }
  return {
    name: 'Join · ' + target.name,
    source: `${layer.name}.${field} × ${target.name}.${foreign} · ${matched} of ${rows.length} source rows matched`,
    features,
    summary: getAttributeJoinSummary(
      layer,
      unmatchedOnly ? undefined : target,
      prefix,
      outputCount === selected.length && new Set(rows).size === rows.length
    ),
    style: layer.style
  };
}

export const rowTools: ProcessingTool[] = [
  {
    id: 'explode',
    name: 'Split multipart features',
    group: 'Geometry',
    engine: 'CPU',
    question: 'How can I work with each island, path or point separately?',
    description:
      'Split multipart geometries into single features. Polygon holes stay with their shell. Attributes repeat for every part, including any totals.',
    output: 'Single geometries with source row, source ID and one-based part number.',
    fields: [],
    run(input) {
      const {layer, rows, signal, values} = input;
      signal.throwIfAborted();
      checkWorkflowStepOutput('explode', input, values, createVectorOutputBudget(input));
      const prefix = getPrefix(layer.keys, 'part');
      const features = rows.flatMap(row => {
        const feature = layer.features[row];
        return splitParts(feature.geometry).map(
          (geometry, index): MapFeature => ({
            type: 'Feature',
            geometry,
            properties: {
              ...feature.properties,
              [prefix + 'row']: row + 1,
              [prefix + 'id']: feature.id ?? null,
              [prefix + 'number']: index + 1
            }
          })
        );
      });
      return {
        name: 'Parts · ' + layer.name,
        source: layer.name,
        features,
        style: layer.style,
        summary: getFloat32Summary(layer)
      };
    }
  },
  {
    id: 'boundaries',
    name: 'Polygon boundaries',
    group: 'Geometry',
    engine: 'CPU',
    kinds: ['polygon'],
    question: 'Which lines enclose each area?',
    description:
      'Convert every outer ring and hole into a closed line. Shared edges appear once per adjacent polygon.',
    output: 'One line or multipart line per feature with original attributes.',
    fields: [],
    run({layer, rows, signal}) {
      signal.throwIfAborted();
      const features = rows.map(row => {
        const feature = layer.features[row];
        return {...feature, geometry: boundary(feature.geometry)};
      });
      return {
        name: 'Boundaries · ' + layer.name,
        source: layer.name,
        features,
        style: {field: layer.style.field},
        summary: getFloat32Summary(layer)
      };
    }
  },
  {
    id: 'merge-layers',
    name: 'Merge layers',
    group: 'Fields and scores',
    engine: 'CPU',
    question: 'How can I append observations from a second layer?',
    description:
      'Append all features from another layer to the current selection, aligning attributes by exact name. Mixed geometry types are allowed.',
    output: 'A combined layer with source layer, original row and feature ID.',
    fields: [{type: 'layer', key: 'target', label: 'Layer to append'}],
    run(input) {
      input.signal.throwIfAborted();
      const {layer, rows} = input;
      const target = getTarget(input, input.values);
      checkWorkflowStepOutput(
        'merge-layers',
        {...input, layers: [target]},
        input.values,
        createVectorOutputBudget(input)
      );
      const prefix = getPrefix([...layer.keys, ...target.keys], 'source');
      function copy(feature: MapFeature, name: string, row: number): MapFeature {
        return {
          type: 'Feature',
          geometry: feature.geometry,
          properties: {
            ...feature.properties,
            [prefix + 'layer']: name,
            [prefix + 'row']: row + 1,
            [prefix + 'id']: feature.id ?? null
          }
        };
      }
      const features = [
        ...rows.map(row => copy(layer.features[row], layer.name, row)),
        ...target.features.map((feature, row) => copy(feature, target.name, row))
      ];
      return {
        name: 'Merged · ' + layer.name,
        source: layer.name + ' + ' + target.name,
        features,
        summary: getMergedFloat32Summary(layer, rows, target)
      };
    }
  },
  {
    id: 'join-attributes',
    name: 'Join by attribute',
    group: 'Fields and scores',
    engine: 'CPU',
    question: 'How do I attach another layer’s fields using a shared identifier?',
    description:
      'Compare trimmed text, preserving leading zeros. Blank and missing keys never match. Keep the original geometry and prefix lookup attributes with “joined.”',
    output: 'Enriched source features, or just the features missing from the lookup.',
    fields: [
      {type: 'field', key: 'field', label: 'Input key'},
      {type: 'layer', key: 'target', label: 'Lookup layer'},
      {type: 'field', key: 'foreign', from: 'target', label: 'Lookup key'},
      {
        type: 'select',
        key: 'mode',
        label: 'Keep',
        default: 'left',
        options: [
          {value: 'left', label: 'All input rows'},
          {value: 'inner', label: 'Matches only'},
          {value: 'unmatched', label: 'Unmatched only'}
        ]
      },
      {
        type: 'select',
        key: 'duplicates',
        label: 'Repeated lookup keys',
        default: 'reject',
        options: [
          {value: 'reject', label: 'Require unique keys'},
          {value: 'first', label: 'Use first match'},
          {value: 'all', label: 'One row per match'}
        ]
      },
      {type: 'boolean', key: 'ignoreCase', label: 'Ignore case', default: false}
    ],
    run: join
  }
];
