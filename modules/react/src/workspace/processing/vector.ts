// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {assignGridCell} from '../../map/features';
import {
  EARTH_CIRCUMFERENCE_METERS,
  greatCircleDistance,
  type Coordinate
} from '../../map/projection';
import {getAnalysisInput, getAnalysisOptions} from '../analysis-options';
import {
  compileAttributeQuery,
  FIELD_OPERATIONS,
  getFieldNameProblem,
  type AttributeRule
} from '../attributes';
import {
  getSuitabilityScores,
  getResultField,
  runMapAnalysis,
  type MapOperation
} from '../operations';
import {createSphereSearch, getProximityConflict} from '../proximity';
import type {ProcessingTool, ToolInput, ToolValues, ToolField, ToolRun} from './types';
import {
  createCheckpoint,
  getOutputFieldConflict,
  getPointPositions,
  getTarget,
  preserveVectorSummary,
  requireOutputFields
} from './vector-common';
import {getPointZoneJoinConflict, runPointZoneJoin, zoneTools} from './vector-zones';
import {overlayTools} from './vector-overlay';
import {transferTools} from './vector-transfer';
import {createVectorOutputBudget, rowTools} from './vector-rows';
import {hasCrossingEdges} from './vector-topology';

const MEASUREMENT_FIELDS = ['lengthMeters', 'areaSquareMeters'];
const DISTANCE_COUNT_FIELDS = ['count'];
const NEAREST_FIELDS = ['nearestIndex', 'nearestLabel', 'nearestMeters'];
const CATCHMENT_FIELDS = ['nearbyValid', 'nearbySum', 'nearbyMean', 'nearbyMin', 'nearbyMax'];

// Eligibility comes from the same row checks as Analyze and Quick find. Cache the shared
// scan for sibling tools, invalidating when the active data or secondary layers change.
const inspections = new WeakMap<
  readonly number[],
  {
    layer: ToolInput['layer'];
    layers: ToolInput['layers'];
    options: ReturnType<typeof getAnalysisOptions>;
  }
>();

function getOptions({layer, layers, rows}: ToolInput) {
  const previous = inspections.get(rows);
  if (previous?.layer === layer && previous.layers === layers) return previous.options;
  const options = getAnalysisOptions(layer, layers, getAnalysisInput(layer, rows));
  inspections.set(rows, {layer, layers, options});
  return options;
}

type MapTool = Omit<ProcessingTool, 'check' | 'engine' | 'run' | 'validate'> & {
  id: MapOperation['type'] | 'join-areas';
  operation: (input: ToolInput, values: ToolValues) => MapOperation;
};

function validateOperation(input: ToolInput, operation: MapOperation) {
  const {layer, rows} = input;
  if (operation.type === 'join') {
    const conflict = getPointZoneJoinConflict(input, operation.target);
    if (conflict) return conflict;
  }
  const option = getOptions(input).find(item => item.type === operation.type)!;
  if (option.reason) return option.reason;
  if ('target' in operation && !option.targets.includes(operation.target))
    return 'Choose a compatible target layer.';
  switch (operation.type) {
    case 'measure':
      return getOutputFieldConflict(layer, MEASUREMENT_FIELDS);
    case 'suitability':
      getSuitabilityScores(layer, operation, rows);
      break;
    case 'calculate':
      return getFieldNameProblem(layer, operation.field);
    case 'catchment':
      return getProximityConflict(layer, 'catchment', operation.field !== undefined);
    case 'rank':
    case 'lag':
    case 'standardize':
      if (layer.keys.includes(getResultField(operation)))
        return 'This result field already exists.';
      if (!option.fields.some(item => item.key === operation.field))
        return operation.type === 'standardize'
          ? 'Choose a field with different values.'
          : 'Choose a numeric field with enough observations in the current rows.';
      break;
  }
  return undefined;
}

function getComputedFields(operation: MapOperation): readonly string[] | undefined {
  switch (operation.type) {
    case 'extract':
      return [];
    case 'rank':
    case 'standardize':
    case 'lag':
      return [getResultField(operation)];
    case 'calculate':
      return [operation.field.trim()];
    case 'suitability':
      return ['suitabilityScore'];
    case 'measure':
      return MEASUREMENT_FIELDS;
    case 'nearest':
      return NEAREST_FIELDS;
    case 'catchment':
      return operation.field === undefined ? ['nearbyCount'] : ['nearbyCount', ...CATCHMENT_FIELDS];
    default:
      return undefined;
  }
}

async function checkGridOutput(input: ToolRun, meters: number) {
  if (!input.outputLimits) return;
  if (!Number.isFinite(meters) || meters <= 0)
    throw new Error('Cell size must be a positive finite number of meters.');
  const latitudeBands = Math.max(1, Math.round(EARTH_CIRCUMFERENCE_METERS / (2 * meters)));
  if (!Number.isSafeInteger(2 * latitudeBands)) throw new Error('Cell size is too small.');
  const {layer, rows} = input;
  const checkpoint = createCheckpoint(input, 'Checking occupied grid cells');
  const budget = createVectorOutputBudget(input);
  const occupied = new Set<string>();

  // Match aggregateGrid's geographic bands and shared edge rule. Count only occupied
  // cells so a sparse selection spanning a wide area can still use the CPU fallback.
  function countColumns(south: number, north: number) {
    const scale = Math.cos(((south + north) * Math.PI) / 360);
    return Math.max(1, Math.round((EARTH_CIRCUMFERENCE_METERS * scale) / meters));
  }

  for (const [index, row] of rows.entries()) {
    await checkpoint(index, rows.length);
    const positions = getPointPositions(layer.features[row]);
    for (const [position, point] of positions.entries()) {
      if (position > 0 && position % 1024 === 0)
        await checkpoint(index + position / positions.length, rows.length);
      const cell = assignGridCell(
        point,
        [-180, -90, 180, 90],
        countColumns,
        latitudeBands,
        'south'
      );
      const key = `${cell.row},${cell.column}`;
      if (occupied.has(key)) continue;
      const count = occupied.size + 1;
      budget.check(count, count * 3);
      occupied.add(key);
    }
  }
}

function createMapTool({operation, ...tool}: MapTool): ProcessingTool {
  const type = tool.id === 'join-areas' ? 'join' : tool.id;
  return {
    ...tool,
    engine: 'CPU',
    check: input => getOptions(input).find(item => item.type === type)?.reason,
    validate(input, values) {
      try {
        return validateOperation(input, operation(input, values));
      } catch (error) {
        return error instanceof Error ? error.message : String(error);
      }
    },
    async run(input) {
      const {layer, rows, values, signal, progress} = input;
      const settings = operation(input, values);
      if (settings.type === 'join') return runPointZoneJoin(input, settings.target, settings.field);
      if (settings.type === 'measure') requireOutputFields(layer, MEASUREMENT_FIELDS);
      if (settings.type === 'grid') await checkGridOutput(input, settings.meters);
      const dataset = await runMapAnalysis(layer, settings, rows, {
        signal,
        onProgress: (done, count) => progress?.(done / count, tool.name)
      });
      if (settings.type === 'buffer') {
        const crossing = dataset.features.findIndex(feature => hasCrossingEdges(feature.geometry));
        if (crossing >= 0)
          throw new Error(
            `The buffer for feature ${crossing + 1} crosses the antimeridian. Use a smaller buffer or a great-circle distance query for points.`
          );
      }
      const computedFields = getComputedFields(settings);
      return computedFields ? preserveVectorSummary(layer, dataset, computedFields) : dataset;
    }
  };
}

function distance(label: string, meters: number): ToolField {
  return {type: 'number', key: 'meters', label, min: 0.01, default: meters};
}

const geometry = 'Geometry';
const scores = 'Fields and scores';
const summaries = 'Proximity and summaries';
const numeric: ToolField = {type: 'numeric', key: 'field', label: 'Value'};
const nearby: ToolField = {
  key: 'target',
  label: 'Search layer',
  type: 'layer',
  allowSelf: true,
  hint: 'On the input layer, search only matching rows and omit the feature itself. Other layers use every row.'
};

function joinTool(activePoints: boolean) {
  return createMapTool({
    id: activePoints ? 'join-areas' : 'join',
    name: activePoints ? 'Group points by polygon' : 'Summarize points in polygons',
    group: summaries,
    question: 'How many observations fall inside each area?',
    description:
      'Count positions or summarize a point field. A point on a shared boundary counts in both areas. Existing attributes with summary names must be renamed before joining. Summaries from live point joins can be refreshed.',
    output: 'Polygons with count and optional validCount, sum, mean, min and max.',
    kinds: [activePoints ? 'point' : 'polygon'],
    contributors: ['GPUPointInPolygonJoin'],
    templates: ['count-by-area'],
    fields: [
      {
        key: 'target',
        label: activePoints ? 'Areas' : 'Observations',
        type: 'layer',
        kinds: [activePoints ? 'polygon' : 'point']
      },
      {
        ...numeric,
        label: 'Point value',
        optional: true,
        from: activePoints ? undefined : 'target',
        hint: 'Leave blank for counts only.'
      }
    ],
    operation: (input, values) => ({
      type: 'join',
      target: getTarget(input, values),
      field: values['field'] ? String(values['field']) : undefined
    })
  });
}

async function countWithinRadius(input: ToolRun) {
  const {layer, rows, values, progress} = input;
  const checkpoint = createCheckpoint(input, 'Counting nearby positions');
  requireOutputFields(layer, DISTANCE_COUNT_FIELDS);
  const meters = Number(values['meters']);
  if (!Number.isFinite(meters) || meters <= 0)
    throw new RangeError('Enter a positive radius in meters.');
  const origins = rows.map(row => layer.features[row]);
  const target = values['target'] ? getTarget(input, values) : layer;
  const points = target === layer ? origins : target.features;
  const positions = points.flatMap(feature =>
    getPointPositions(feature).map(([longitude, latitude]): Coordinate => [longitude, latitude])
  );
  const search = createSphereSearch(positions);
  const candidates: number[] = [];
  const features = [];
  for (const [row, origin] of origins.entries()) {
    await checkpoint(row, origins.length);
    const locations = getPointPositions(origin);
    const counted = locations.length > 1 ? new Set<number>() : undefined;
    let count = 0;
    for (const [location, [longitude, latitude]] of locations.entries()) {
      if (location > 0 && location % 1024 === 0)
        await checkpoint(row + location / locations.length, origins.length);
      const center: Coordinate = [longitude, latitude];
      const size = search(center, meters, candidates);
      for (let position = 0; position < size; position++) {
        if (position > 0 && position % 1024 === 0)
          await checkpoint(row + (location + position / size) / locations.length, origins.length);
        const candidate = candidates[position];
        if (counted?.has(candidate) || greatCircleDistance(center, positions[candidate]) > meters)
          continue;
        count++;
        counted?.add(candidate);
      }
    }
    features.push({...origin, properties: {...origin.properties, count}});
  }
  progress?.(1, 'Counting nearby positions');
  return preserveVectorSummary(
    layer,
    {
      name: `Point count within ${meters} m`,
      source: `${layer.name} × ${target.name} · inclusive great-circle radius`,
      features,
      style: {field: 'count', palette: 'Ocean'}
    },
    DISTANCE_COUNT_FIELDS
  );
}

function getRule(values: ToolValues): AttributeRule {
  const field = String(values['field']);
  const operator = values['operator'];
  const value = String(values['value'] ?? '');
  switch (operator) {
    case 'missing':
    case 'present':
      return {field, operator};
    case 'equals':
    case 'contains':
    case 'startsWith':
    case 'notEqual':
      if (!value.trim()) throw new Error('Enter a comparison value.');
      return {field, operator, value};
    case 'above':
    case 'below':
    case 'atLeast':
    case 'atMost':
      if (!value.trim() || !Number.isFinite(Number(value)))
        throw new Error('Enter a finite numeric threshold.');
      return {field, operator, value: Number(value)};
    default:
      throw new Error('Choose a comparison.');
  }
}

export const vectorTools: ProcessingTool[] = [
  createMapTool({
    id: 'extract',
    name: 'Extract filtered features',
    group: geometry,
    question: 'How can I keep just this selection?',
    description:
      'Copy matching rows to an independent layer, retaining geometry, attributes and styling.',
    output: 'A subset of the original features.',
    fields: [],
    operation: () => ({type: 'extract'})
  }),
  createMapTool({
    id: 'centers',
    name: 'Bounding box centers',
    group: geometry,
    question: 'Where is the midpoint of each feature’s extent?',
    description:
      'Use the center of each geographic bounding box. For concave shapes this point can lie outside the feature.',
    output: 'One point per feature with original attributes.',
    fields: [],
    operation: () => ({type: 'centers'})
  }),
  createMapTool({
    id: 'measure',
    name: 'Measure geometry',
    group: geometry,
    question: 'How long are these lines or how large are these areas?',
    description:
      'Measure spherical lengths, perimeters and areas. Interior rings add perimeter and subtract area. Elevation is ignored.',
    output: 'Original features with lengthMeters and areaSquareMeters.',
    contributors: ['GPUGeometryMeasures'],
    kinds: ['line', 'polygon', 'mixed'],
    fields: [],
    operation: () => ({type: 'measure'})
  }),
  createMapTool({
    id: 'buffer',
    name: 'Buffer',
    group: geometry,
    question: 'What lies within a distance of each feature?',
    description:
      'Expand each geometry independently using a local projection. Use on regional data away from the date line.',
    output: 'One buffer per feature, retaining input properties.',
    fields: [distance('Distance (m)', 1000)],
    operation: (_, values) => ({type: 'buffer', meters: Number(values['meters'])})
  }),
  createMapTool({
    id: 'grid',
    name: 'Aggregate to grid',
    group: summaries,
    question: 'Where are the largest counts of points?',
    description:
      'Count positions in approximately square geographic cells. Cell width varies by latitude band. Empty cells are omitted.',
    output: 'Occupied polygons with a count field.',
    kinds: ['point'],
    fields: [distance('Cell size (m)', 10000)],
    operation: (_, values) => ({type: 'grid', meters: Number(values['meters'])})
  }),
  createMapTool({
    id: 'rank',
    name: 'Rank values',
    group: scores,
    question: 'Where do features rank from lowest to highest?',
    description:
      'Assign ascending ranks starting at one. Equal values receive the average of their ranks. Missing observations stay blank.',
    output: 'A new rank field on matching features.',
    fields: [numeric],
    operation: (_, values) => ({type: 'rank', field: String(values['field'])})
  }),
  createMapTool({
    id: 'standardize',
    name: 'Standardize values',
    group: scores,
    question: 'Which observations are far from the mean?',
    description:
      'Compute population z-scores from finite values in the selected rows. Positive values are above the mean.',
    output: 'A signed z-score field in standard deviations.',
    minimumRows: 2,
    fields: [numeric],
    operation: (_, values) => ({type: 'standardize', field: String(values['field'])})
  }),
  createMapTool({
    id: 'lag',
    name: 'Spatial lag',
    group: summaries,
    question: 'What is the average among nearby features?',
    description:
      'Average other finite values within a spherical radius of each bounding-box center. Up to one million directed neighbor links.',
    output: 'Neighbor mean or blank for isolated features.',
    contributors: ['GPUSpatialLag'],
    minimumRows: 2,
    fields: [numeric, distance('Search radius (m)', 100000)],
    operation: (_, values) => ({
      type: 'lag',
      field: String(values['field']),
      meters: Number(values['meters'])
    })
  }),
  createMapTool({
    id: 'calculate',
    name: 'Calculate a field',
    group: scores,
    question: 'How do two measures combine or compare?',
    description:
      'Apply arithmetic to finite pairs. Undefined ratios and incomplete pairs stay blank.',
    output: 'A new numeric field on matching features.',
    fields: [
      {...numeric, key: 'left', label: 'First value'},
      {
        type: 'select',
        key: 'operator',
        label: 'Calculation',
        default: 'subtract',
        options: Object.entries(FIELD_OPERATIONS).map(([value, label]) => ({value, label}))
      },
      {...numeric, key: 'right', label: 'Second value'},
      {type: 'text', key: 'field', label: 'Result field', default: 'Calculated value'}
    ],
    operation: (_, values) => ({
      type: 'calculate',
      field: String(values['field']),
      expression: {
        operator: values['operator'] as keyof typeof FIELD_OPERATIONS,
        left: {field: String(values['left'])},
        right: {field: String(values['right'])}
      }
    })
  }),
  createMapTool({
    id: 'suitability',
    name: 'Weighted suitability',
    group: scores,
    question: 'Which features best balance two criteria?',
    description:
      'Rescale two measures to their observed ranges across complete pairs. The second weight is the remainder of 100%.',
    output: 'A suitabilityScore between 0 and 100.',
    minimumRows: 2,
    fields: [
      {...numeric, key: 'first', label: 'First criterion'},
      {type: 'boolean', key: 'invertFirst', label: 'Prefer lower first values', default: false},
      {...numeric, key: 'second', label: 'Second criterion'},
      {type: 'boolean', key: 'invertSecond', label: 'Prefer lower second values', default: false},
      {type: 'number', key: 'firstWeight', label: 'First weight (%)', min: 0, max: 100, default: 50}
    ],
    operation: (_, values) => ({
      type: 'suitability',
      first: String(values['first']),
      second: String(values['second']),
      firstWeight: Number(values['firstWeight']),
      invertFirst: Boolean(values['invertFirst']),
      invertSecond: Boolean(values['invertSecond'])
    })
  }),
  createMapTool({
    id: 'nearest',
    name: 'Nearest feature',
    group: summaries,
    question: 'Which feature is closest to each location?',
    description:
      'Compare bounding-box centers using spherical distance. Ties favor the first target row.',
    output: 'Nearest label, original zero-based index and distance in meters.',
    contributors: ['GPUNearestFeatureJoin'],
    fields: [nearby],
    operation: (input, values) => ({type: 'nearest', target: getTarget(input, values)})
  }),
  createMapTool({
    id: 'catchment',
    name: 'Radius catchment',
    group: summaries,
    question: 'How many features are nearby?',
    description:
      'Compare bounding-box centers using spherical distance and summarize targets within the radius.',
    output: 'Nearby counts and optional field summaries.',
    fields: [
      nearby,
      distance('Radius (m)', 10000),
      {...numeric, label: 'Target value', from: 'target', optional: true}
    ],
    operation: (input, values) => ({
      type: 'catchment',
      target: getTarget(input, values),
      meters: Number(values['meters']),
      field: values['field'] ? String(values['field']) : undefined
    })
  }),
  joinTool(false),
  joinTool(true),
  {
    id: 'count-within-distance',
    name: 'Count points within distance',
    group: summaries,
    engine: 'CPU',
    question: 'How many point locations are within this radius?',
    description:
      'Count individual positions within an inclusive great-circle radius. A multipart origin counts each target position once. When searching the current selection, each origin is included.',
    output: 'Original points with a count field.',
    kinds: ['point'],
    fields: [
      distance('Radius (m)', 1000),
      {
        key: 'target',
        label: 'Search points',
        type: 'layer',
        kinds: ['point'],
        allowSelf: true,
        optional: true,
        hint: 'Leave blank to search the current selection.'
      }
    ],
    validate: ({layer}) => getOutputFieldConflict(layer, DISTANCE_COUNT_FIELDS),
    run: countWithinRadius
  },
  {
    id: 'filter',
    name: 'Filter by attribute',
    group: scores,
    engine: 'CPU',
    question: 'Which features meet a condition?',
    description:
      'Extract matching records. Text comparisons ignore case. Numeric comparisons exclude missing values and treat a float32-rounded threshold value as equal to the entered threshold.',
    output: 'Matching rows, preserving the original fields.',
    fields: [
      {type: 'field', key: 'field', label: 'Attribute'},
      {
        type: 'select',
        key: 'operator',
        label: 'Condition',
        default: 'equals',
        options: Object.entries({
          equals: 'Equals',
          notEqual: 'Does not equal',
          contains: 'Contains',
          startsWith: 'Starts with',
          above: 'Above',
          atLeast: 'At least',
          below: 'Below',
          atMost: 'At most',
          missing: 'Missing',
          present: 'Present'
        }).map(([value, label]) => ({value, label}))
      },
      {
        type: 'text',
        key: 'value',
        label: 'Comparison value',
        optional: true,
        hint: 'Leave blank for Missing or Present.'
      }
    ],
    validate(_, values) {
      try {
        getRule(values);
        return undefined;
      } catch (error) {
        return (error as Error).message;
      }
    },
    async run({layer, rows, signal, values}) {
      signal.throwIfAborted();
      const matches = compileAttributeQuery(layer, {match: 'all', rules: [getRule(values)]});
      const filtered = rows.filter(matches);
      if (!filtered.length) throw new Error('No features match this condition.');
      const dataset = await runMapAnalysis(layer, {type: 'extract'}, filtered, {signal});
      return preserveVectorSummary(layer, dataset);
    }
  },
  ...zoneTools,
  ...rowTools,
  ...overlayTools,
  ...transferTools
];
