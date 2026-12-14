// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolInput, ToolValues} from './types';
import {getAnalysisInput, getFieldChoices} from '../analysis-options';
import {getResultField} from '../operations';
import {getToolDefaults, getToolIssue} from './parameters';
import {pointTools} from './points';
import {emptyWorkflow, type WorkflowStep} from './workflow-model';

const interpolationTool = pointTools.find(tool => tool.id === 'idw-surface');

function step(
  number: number,
  toolId: string,
  name: string,
  source = 0,
  keep = false,
  values: ToolValues = {}
): WorkflowStep {
  return {
    id: 'step-' + number,
    toolId,
    name: name.slice(0, 256),
    source: source ? 'step-' + source : 'active',
    keep,
    values
  };
}

export function workflowPresets(input: ToolInput) {
  const {kind, layer, rows} = input;
  const sourceKeys = new Set(layer.keys);
  const hasSelectedField = (key: string) =>
    sourceKeys.has(key) && rows.some(row => Object.hasOwn(layer.features[row].properties, key));
  const presets = [];
  const facilities = input.layers.find(
    item => item.kind === 'point' && item.keys.includes('capacity')
  );
  const demand = input.layers.find(
    item => item.kind === 'point' && item.keys.includes('residents')
  );
  if (
    kind === 'line' &&
    facilities &&
    demand &&
    facilities !== demand &&
    ['closed', 'minutes', 'oneWay'].every(key => layer.keys.includes(key))
  ) {
    const travel = {
      cost: 'field',
      minutes: 'minutes',
      oneWay: 'oneWay',
      facilities: facilities.id,
      demand: demand.id
    };
    presets.push({
      ...emptyWorkflow('Bridge closure scenario'),
      steps: [
        step(1, 'network-catchment', 'Residents within five minutes', 0, true, {
          ...travel,
          weight: 'residents',
          budget: 5
        }),
        step(2, 'network-disruption', 'Access after closure', 0, true, {
          ...travel,
          closure: 'closed',
          opportunities: 'capacity',
          budget: 5
        })
      ]
    });
  }
  if (layer.columns.some(column => column.key === 'Elevation (m)')) {
    presets.push({
      ...emptyWorkflow('Terrain and flow'),
      steps: [
        step(1, 'raster-fill', 'Conditioned surface', 0, false, {
          field: 'Elevation (m)',
          passes: 5,
          minimum: 1
        }),
        step(2, 'terrain-derivatives', 'Slope and aspect', 1, true, {field: 'Filled'}),
        step(3, 'drainage-network', 'Drainage basins', 1, true, {field: 'Filled'})
      ]
    });
  }
  if (kind === 'point' && layer.keys.includes('Track') && layer.keys.includes('Time')) {
    const values = {track: 'Track', time: 'Time'};
    presets.push({
      ...emptyWorkflow('Fleet movements'),
      steps: [
        step(1, 'track-quality', 'Check observations', 0, true, values),
        step(2, 'track-paths', 'Journey paths', 0, true, values),
        step(3, 'track-stops', 'Stationary periods', 0, true, values)
      ]
    });
  }
  if (rows.length && (kind === 'polygon' || kind === 'line')) {
    const areas = kind === 'polygon';
    const measurementFields = ['areaSquareMeters', 'lengthMeters'];
    const rankedFields = areas ? measurementFields : ['lengthMeters'];
    const rankOutputs = rankedFields.map(field => getResultField({type: 'rank', field}));
    if (![...measurementFields, ...rankOutputs].some(hasSelectedField)) {
      // Measure checks the input layer schema. Extract first when only excluded rows
      // contain one of its output fields so a valid selection can still be measured.
      const extractFirst = measurementFields.some(field => sourceKeys.has(field));
      const measureStep = extractFirst ? 2 : 1;
      presets.push({
        ...emptyWorkflow(areas ? 'Area and perimeter' : 'Length and rank'),
        steps: [
          ...(extractFirst ? [step(1, 'extract', 'Matching rows')] : []),
          step(measureStep, 'measure', 'Geometry measures', extractFirst ? 1 : 0),
          step(
            measureStep + 1,
            'rank',
            areas ? 'Largest areas' : 'Longest lines',
            measureStep,
            true,
            {
              field: rankedFields[0]
            }
          ),
          step(
            measureStep + 2,
            areas ? 'rank' : 'centers',
            areas ? 'Longest perimeters' : 'Line centers',
            measureStep,
            true,
            areas ? {field: 'lengthMeters'} : {}
          )
        ]
      });
    }
  }
  if (kind === 'point') {
    presets.push({
      ...emptyWorkflow('Counts and ranks'),
      steps: [
        step(1, 'grid', 'Occupied cells', 0, true, {meters: 10000}),
        step(2, 'rank', 'Cell ranks', 1, true, {field: 'count'})
      ]
    });
  } else {
    presets.push({
      ...emptyWorkflow('Concentration of centers'),
      steps: [
        step(1, 'centers', 'Feature centers'),
        step(2, 'grid', 'Occupied cells', 1, true, {meters: 50000}),
        step(3, 'rank', 'Cell ranks', 2, true, {field: 'count'})
      ]
    });
  }
  const numeric =
    layer.columns.find(column => column.key === layer.style.field) ?? layer.columns[0];
  if (
    kind === 'point' &&
    interpolationTool &&
    numeric &&
    input.rows.length >= 3 &&
    /elevation|height|altitude/i.test(numeric.key) &&
    !getToolIssue(
      interpolationTool,
      input,
      getToolDefaults(interpolationTool, input, {field: numeric.key})
    )
  ) {
    presets.push({
      ...emptyWorkflow('Interpolate elevation and shade relief'),
      steps: [
        step(1, 'idw-surface', 'Interpolated elevation', 0, false, {field: numeric.key}),
        step(2, 'terrain-derivatives', 'Shaded relief', 1, true, {field: 'Estimate'})
      ]
    });
  }
  const {fields} = getAnalysisInput(layer, rows);
  const outputNames = fields.flatMap(({key}) => [
    getResultField({type: 'rank', field: key}),
    getResultField({type: 'standardize', field: key})
  ]);
  const conflicts = new Set(outputNames.filter(hasSelectedField));
  const {rank, standardize} = getFieldChoices(fields, conflicts);
  const shared = standardize.filter(field => rank.includes(field));
  const score = shared.find(field => field.key === layer.style.field) ?? shared[0];
  if (score) {
    presets.push({
      ...emptyWorkflow('Rank and standardize'),
      steps: [
        step(1, 'extract', 'Matching rows'),
        step(2, 'rank', 'Rank by ' + score.key, 1, true, {field: score.key}),
        step(3, 'standardize', 'Standardized ' + score.key, 1, true, {field: score.key})
      ]
    });
  }
  if (rows.length && (kind === 'point' || kind === 'polygon') && !hasSelectedField('count')) {
    presets.push({
      ...emptyWorkflow('Neighbors within 1 km'),
      steps: [
        step(1, kind === 'point' ? 'extract' : 'centers', 'Selected points'),
        step(2, 'count-within-distance', 'Counts including each origin', 1, true, {meters: 1000})
      ]
    });
  }
  return presets;
}
