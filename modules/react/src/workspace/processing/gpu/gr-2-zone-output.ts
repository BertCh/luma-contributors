// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapDataset, MapLayer} from '../../session';
import {getGrid, getTarget} from '../raster-grid';
import type {ToolRun} from '../types';
import {createWorkflowBudget, measureWorkflowOutput} from '../workflow-model';
import {publishGridPrecision} from './gr-1-precision';
import {getFloat32Summary} from './gv-7-precision';

type ZoneMeasures = {
  assigned: Uint32Array;
  observed: Uint32Array;
  sum: Float32Array;
  mean: Float32Array;
  minimum: Float32Array;
  maximum: Float32Array;
  above: Float32Array;
  area: Float32Array;
};

type PopulationMeasures = {
  known: Uint32Array;
  jointlyKnown: Uint32Array;
  total: Float32Array;
  observed: Float32Array;
  exposed: Float32Array;
};

function getZoneFields(change: boolean, population: boolean) {
  const field = change ? 'Mean change' : 'Zone mean';
  const areaField = change ? 'Changed km²' : 'Above threshold km²';
  const float32Bands = [field, 'Zone sum', 'Zone minimum', 'Zone maximum', areaField];
  const exactFields = ['Assigned cells', 'Observed cells', 'Coverage (%)', 'Above threshold'];
  if (population) {
    float32Bands.push('Total population', 'Observed population', 'Exposed population');
    exactFields.push('Population cells', 'Exposed share (%)');
  }
  return {field, areaField, float32Bands, exactFields};
}

export function checkZoneOutput(
  {outputLimits}: ToolRun,
  zones: MapLayer,
  change: boolean,
  population: boolean
) {
  if (!outputLimits) return;
  const {float32Bands, exactFields} = getZoneFields(change, population);
  const keys = [...new Set([...zones.keys, ...float32Bands, ...exactFields])];
  const {rows, cells} = measureWorkflowOutput({...zones, keys, table: undefined});
  createWorkflowBudget(outputLimits).check(rows, cells);
}

function publishZoneGrid(
  dataset: MapDataset,
  zones: MapLayer,
  float32Bands: string[],
  otherFields: string[]
) {
  let grid: ReturnType<typeof getGrid>;
  try {
    grid = getGrid({
      layer: zones,
      layers: [zones],
      kind: zones.kind,
      rows: zones.features.map((_, row) => row)
    });
  } catch {
    const copiedFields = zones.keys.filter(field => !otherFields.includes(field));
    const precision = getFloat32Summary({...zones, keys: copiedFields}, float32Bands);
    return {...dataset, summary: [...(dataset.summary ?? []), ...(precision ?? [])]};
  }
  return publishGridPrecision(
    dataset,
    grid,
    [...float32Bands, ...otherFields],
    float32Bands,
    zones
  );
}

export function assembleZones(
  input: ToolRun,
  zones: MapLayer,
  threshold: number,
  contributors: readonly string[],
  measures: ZoneMeasures,
  change: boolean,
  population?: PopulationMeasures
) {
  if (!measures.assigned.some(Boolean))
    throw new Error('No selected cell centers fell inside the zones. Check the extents.');
  if (!measures.observed.some(Boolean)) throw new Error('Zones contain no valid observations.');
  const {field, areaField, float32Bands, exactFields} = getZoneFields(change, Boolean(population));
  const features = zones.features.map((zone, row) => {
    const assigned = measures.assigned[row];
    const observed = measures.observed[row];
    if (
      observed &&
      ![measures.mean[row], measures.sum[row], measures.area[row]].every(Number.isFinite)
    )
      throw new Error('Zone sum exceeds float32 range. Choose CPU.');
    const knownPopulation = population?.known[row] ?? 0;
    const observedPopulation = population?.observed[row] ?? 0;
    const exposedPopulation = population?.exposed[row] ?? 0;
    if (
      population &&
      ![population.total[row], observedPopulation, exposedPopulation].every(Number.isFinite)
    )
      throw new Error('Zone population sum exceeds float32 range. Choose CPU.');
    return {
      ...zone,
      properties: {
        ...zone.properties,
        'Assigned cells': assigned,
        'Observed cells': observed,
        'Coverage (%)': assigned ? (100 * observed) / assigned : null,
        [field]: observed ? measures.mean[row] : null,
        'Zone sum': observed ? measures.sum[row] : null,
        'Zone maximum': observed ? measures.maximum[row] : null,
        'Zone minimum': observed ? measures.minimum[row] : null,
        'Above threshold': observed ? measures.above[row] : null,
        [areaField]: observed ? measures.area[row] : null,
        ...(population && {
          'Total population':
            assigned && knownPopulation === assigned ? population.total[row] : null,
          'Population cells': knownPopulation,
          'Observed population': knownPopulation ? observedPopulation : null,
          'Exposed population': population.jointlyKnown[row] ? exposedPopulation : null,
          'Exposed share (%)':
            observedPopulation > 0 ? (100 * exposedPopulation) / observedPopulation : null
        })
      }
    };
  });
  return publishZoneGrid(
    {
      name: (change ? 'Regional change' : 'Grid summary') + ' · ' + zones.name,
      features,
      style: {
        field,
        palette: change ? 'Diverging' : 'Ocean',
        method: change ? ('symmetric' as const) : ('quantile' as const)
      },
      source:
        input.layer.name +
        ' · ' +
        input.values['field'] +
        (change
          ? ' against ' + getTarget(input, 'before').name + ' · ' + input.values['earlier']
          : '') +
        ' · center assignment · threshold ≥ ' +
        threshold +
        ' · WebGPU (' +
        contributors.join(', ') +
        ')'
    },
    zones,
    float32Bands,
    exactFields
  );
}
