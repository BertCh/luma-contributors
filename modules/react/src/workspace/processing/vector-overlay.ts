// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../map/features';
import {getFloat32Summary} from './gpu/gv-7-precision';
import type {ProcessingTool, ToolRun, ToolField} from './types';
import {
  getTarget,
  getPrefix,
  createCheckpoint,
  getAttributeJoinSummary,
  getOutputFieldConflict,
  getVectorFloat32Fields,
  preserveVectorSummary,
  requireOutputFields
} from './vector-common';
import {loadTopology} from './vector-topology';
import {createVectorOutputBudget} from './vector-rows';

type Transform = 'check-validity' | 'repair' | 'simplify' | 'interior-point' | 'centroid';
type Overlay = 'clip' | 'difference' | 'intersection' | 'select-intersecting';
const VALIDITY_FIELDS = ['invalid', 'validityIssue'];

function finish(input: ToolRun, name: string, features: MapFeature[], source: string, field = '') {
  if (!features.length)
    throw new Error('No features remain. Check the layer extents and selection.');
  return {
    name: name + ' · ' + input.layer.name,
    source: input.layer.name + ' · ' + source + ' · planar longitude/latitude',
    features,
    style: {field}
  };
}

async function transform(input: ToolRun, method: Transform, name: string) {
  if (method === 'check-validity') requireOutputFields(input.layer, VALIDITY_FIELDS);
  const {engine, read, write} = await loadTopology(input);
  const checkpoint = createCheckpoint(input, name);
  const features: MapFeature[] = [];
  for (const row of input.rows) {
    await checkpoint(features.length, input.rows.length);
    const feature = input.layer.features[row];
    const shape = read(feature.geometry, method !== 'repair' && method !== 'check-validity');
    if (method === 'check-validity') {
      const problem = new engine.operation.valid.IsValidOp(shape).getValidationError();
      features.push({
        ...feature,
        properties: {
          ...feature.properties,
          invalid: Number(Boolean(problem)),
          validityIssue: problem?.toString().replace(', NaN)', ')') ?? null
        }
      });
      continue;
    }
    const result =
      method === 'centroid'
        ? shape.getCentroid()
        : method === 'interior-point'
          ? shape.getInteriorPoint()
          : method === 'simplify'
            ? engine.simplify.TopologyPreservingSimplifier.simplify(
                shape,
                Number(input.values['tolerance'])
              )
            : shape.isValid()
              ? shape
              : shape.buffer(0);
    const geometry = write(result);
    if (!geometry || !result.isValid())
      throw new Error(
        `Unable to produce valid geometry at row ${row + 1}. Check the source geometry.`
      );
    features.push({...feature, bbox: undefined, geometry});
  }
  const dataset = finish(
    input,
    name,
    features,
    method === 'simplify' ? name + ' · ' + input.values['tolerance'] + '°' : name,
    method === 'check-validity' ? 'invalid' : input.layer.style.field
  );
  if (method === 'check-validity')
    return preserveVectorSummary(input.layer, dataset, VALIDITY_FIELDS);
  return {...dataset, summary: getFloat32Summary(input.layer)};
}

async function combine(input: ToolRun, hull: boolean) {
  const {collect, write} = await loadTopology(input);
  const field = input.values['field'];
  const name = hull ? 'Convex hull' : 'Dissolve';
  const groups = new Map<unknown, MapFeature[]>();
  for (const row of input.rows) {
    const feature = input.layer.features[row];
    const value =
      field && Object.hasOwn(feature.properties, String(field))
        ? (feature.properties[String(field)] ?? null)
        : null;
    if (value !== null && typeof value === 'object')
      throw new Error('Choose a grouping field containing simple values.');
    const group = groups.get(value) ?? [];
    group.push(feature);
    groups.set(value, group);
  }
  const checkpoint = createCheckpoint(input, name);
  const features: MapFeature[] = [];
  for (const [value, group] of groups) {
    await checkpoint(features.length, groups.size);
    const collection = collect(group);
    if (!hull && !collection.isValid())
      throw new Error('Repair invalid polygons before dissolving.');
    const combined = hull ? collection.convexHull() : collection.union();
    const geometry = write(combined);
    if (!geometry || !combined.isValid())
      throw new Error('Unable to combine the selected geometries.');
    const properties: Record<string, unknown> = {featureCount: group.length};
    if (field) {
      if (field === 'featureCount') properties['group'] = value;
      else Object.defineProperty(properties, String(field), {value, enumerable: true});
    }
    features.push({type: 'Feature', geometry, properties});
  }
  const dataset = finish(
    input,
    name,
    features,
    name + (field ? ' by ' + field : ''),
    'featureCount'
  );
  const group = String(field);
  if (!field || !getVectorFloat32Fields(input.layer).includes(group)) return dataset;
  const publishedField = group === 'featureCount' ? 'group' : group;
  return {...dataset, summary: getFloat32Summary({...input.layer, keys: []}, [publishedField])};
}

async function overlay(input: ToolRun, method: Overlay, name: string) {
  const {read, write, collect, buildIndex} = await loadTopology(input);
  const checkpoint = createCheckpoint(input, name);
  const target = getTarget(input, input.values);
  const index = buildIndex(target.features);
  const features: MapFeature[] = [];
  const {layer, rows} = input;
  const prefix = getPrefix(layer.keys, 'overlay');
  const outputBudget = method === 'intersection' ? createVectorOutputBudget(input) : undefined;
  const outputFields = new Set<string>();
  let candidates = 0;
  for (const [position, row] of rows.entries()) {
    await checkpoint(position, rows.length);
    const feature = layer.features[row];
    const shape = read(feature.geometry);
    const nearby = index.query(shape);
    candidates += nearby.length;
    if (candidates > 500000)
      throw new Error(
        'Too many overlay pairs. Filter the active layer or choose a smaller target.'
      );
    if (method === 'select-intersecting') {
      if (nearby.some(candidate => shape.intersects(index.shapes[candidate])))
        features.push(feature);
    } else if (outputBudget) {
      for (const candidate of nearby) {
        const geometry = write(shape.intersection(index.shapes[candidate]), shape.getDimension());
        if (!geometry) continue;
        const targetProperties = target.features[candidate].properties;
        for (const key of Object.keys(feature.properties)) outputFields.add(key);
        for (const key of Object.keys(targetProperties)) outputFields.add(prefix + key);
        const count = features.length + 1;
        outputBudget.check(count, count * (1 + 2 * outputFields.size));
        const properties = {...feature.properties};
        for (const [key, value] of Object.entries(targetProperties)) {
          properties[prefix + key] = value;
        }
        features.push({type: 'Feature', geometry, properties});
      }
    } else if (nearby.length) {
      const mask =
        nearby.length === 1
          ? index.shapes[nearby[0]]
          : collect(nearby.map(candidate => target.features[candidate])).union();
      const result = method === 'clip' ? shape.intersection(mask) : shape.difference(mask);
      const geometry = write(result, shape.getDimension());
      if (geometry) features.push({...feature, bbox: undefined, geometry});
    } else if (method === 'difference') features.push(feature);
  }
  const dataset = finish(input, name, features, name + ' × ' + target.name, layer.style.field);
  if (method === 'select-intersecting') return preserveVectorSummary(layer, dataset);
  return {
    ...dataset,
    summary:
      method === 'intersection'
        ? getAttributeJoinSummary(layer, target, prefix, false)
        : getFloat32Summary(layer)
  };
}

const grouping: ToolField[] = [
  {
    key: 'field',
    label: 'Group by',
    type: 'field',
    optional: true,
    hint: 'Leave blank to combine all matching features.'
  }
];
const polygons: ToolField[] = [
  {key: 'target', label: 'Overlay polygons', type: 'layer', kinds: ['polygon']}
];
const geometry = 'Geometry';
const overlayGroup = 'Overlay';
const planar = ' Planar longitude and latitude, 2D only. Split date-line crossings first.';

type Definition = Omit<ProcessingTool, 'run' | 'engine' | 'group'>;

function shapeTool(tool: Definition & {id: Transform}): ProcessingTool {
  return {
    ...tool,
    description: tool.description + planar,
    engine: 'CPU',
    group: geometry,
    run: input => transform(input, tool.id, tool.name)
  };
}

function overlayTool(tool: Definition & {id: Overlay}): ProcessingTool {
  return {
    ...tool,
    description: tool.description + planar,
    engine: 'CPU',
    group: overlayGroup,
    run: input => overlay(input, tool.id, tool.name)
  };
}

export const overlayTools: ProcessingTool[] = [
  {
    id: 'dissolve',
    name: 'Dissolve polygons',
    group: overlayGroup,
    engine: 'CPU',
    question: 'How do I remove internal boundaries?',
    description:
      'Merge adjoining and overlapping polygons within each group. Only the group key and input count are retained.' +
      planar,
    output: 'One polygon or multipart geometry per group.',
    contributors: ['GPUPolygonOverlay'],
    kinds: ['polygon'],
    fields: grouping,
    run: input => combine(input, false)
  },
  {
    id: 'convex-hull',
    name: 'Convex hull',
    group: geometry,
    engine: 'CPU',
    question: 'What is the smallest convex outline around these features?',
    description:
      'Enclose all vertices within each group. Collinear and coincident points can produce a line or a point.' +
      planar,
    output: 'One enclosing geometry per group.',
    fields: grouping,
    run: input => combine(input, true)
  },
  shapeTool({
    id: 'centroid',
    name: 'Centroids',
    question: 'Where is the geometric center of each feature?',
    description:
      'Find the center of mass using area, length or point count. A centroid may lie outside its polygon.',
    output: 'One point per feature with original attributes.',
    fields: []
  }),
  shapeTool({
    id: 'interior-point',
    name: 'Interior points',
    kinds: ['polygon'],
    question: 'Where can I place a label inside each polygon?',
    description:
      'Choose a representative location within each polygon, respecting holes and separate parts.',
    output: 'One point per feature with original attributes.',
    fields: []
  }),
  shapeTool({
    id: 'simplify',
    name: 'Simplify geometry',
    kinds: ['polygon', 'line'],
    question: 'How can I reduce the vertex count?',
    description:
      'Remove vertices within a degree tolerance while preserving topology inside each feature. Adjacent polygons can develop gaps or overlaps.',
    output: 'Simplified lines or polygons with original attributes.',
    contributors: ['GPULineSimplification'],
    fields: [
      {
        type: 'number',
        key: 'tolerance',
        label: 'Tolerance (degrees)',
        min: 0,
        max: 180,
        default: 0.001
      }
    ]
  }),
  shapeTool({
    id: 'check-validity',
    name: 'Check validity',
    question: 'Which features contain geometry errors?',
    description:
      'Check geometry validity for each row, including self-intersecting polygon rings and misplaced holes. Shared boundaries are checked independently.',
    output: 'Original features with invalid flag and first validityIssue.',
    contributors: ['GPUGeometryValidity'],
    validate: ({layer}) => getOutputFieldConflict(layer, VALIDITY_FIELDS),
    fields: []
  }),
  shapeTool({
    id: 'repair',
    name: 'Repair polygons',
    kinds: ['polygon'],
    question: 'Can I clean invalid polygons?',
    description:
      'Apply a zero-width buffer to invalid rows. Small parts or self-crossing lobes can be lost. Inspect the result before use.',
    output: 'A valid polygon layer or a row-specific error.',
    contributors: ['GPUMakeValid'],
    fields: []
  }),
  overlayTool({
    id: 'clip',
    name: 'Clip to polygons',
    question: 'Which portions fall inside my study area?',
    description:
      'Keep portions inside the union of the target areas. Ignore contacts of lower dimension.',
    output: 'Clipped features with original attributes.',
    fields: polygons,
    contributors: ['GPUPolygonOverlay']
  }),
  overlayTool({
    id: 'difference',
    name: 'Erase by polygons',
    question: 'Which portions remain outside the mask?',
    description: 'Take the geometric difference against the union of all target polygons.',
    output: 'Remaining features with original attributes.',
    fields: polygons,
    contributors: ['GPUPolygonOverlay']
  }),
  overlayTool({
    id: 'intersection',
    name: 'Intersect layers',
    question: 'Which features overlap and what are their combined attributes?',
    description:
      'Intersect each input feature with each polygon. Keep overlaps of the input dimension. Overlapping targets can produce multiple results.',
    output: 'One feature per overlap. Target fields start with “overlay.”',
    fields: polygons,
    contributors: ['GPUPolygonOverlay']
  }),
  overlayTool({
    id: 'select-intersecting',
    name: 'Select by location',
    question: 'Which whole features touch or overlap another layer?',
    description:
      'Keep every input feature that intersects any target, including single boundary contacts.',
    output: 'Whole matching features with unchanged attributes.',
    fields: [{key: 'target', label: 'Intersecting layer', type: 'layer'}],
    contributors: ['GPUSpatialPredicateJoin']
  })
];
