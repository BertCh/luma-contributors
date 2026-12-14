// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  MapWorkspaceView,
  type MapDataset,
  type MapSample,
  type MapWorkspaceViewProps
} from '@luma-contributors/react/workspace';
import type {MapContext, MapFeature} from '@luma-contributors/react/map';
import type {GPUAnalysisOperatorIdentity} from '@luma-contributors/analysis';
import counties from '../../spatial-analysis-showcase/public/data/us-counties/counties.geojson?raw';
import countyNames from '../../spatial-analysis-showcase/public/data/us-counties/names.json';
import states from '../../spatial-analysis-showcase/public/data/us-states/states.geojson?raw';
import countries from '../../spatial-analysis-showcase/public/data/natural-earth/ne_110m_admin_0_countries.geojson?raw';
import lakes from '../../spatial-analysis-showcase/public/data/natural-earth/ne_110m_lakes.geojson?raw';
import earthquakes from '../../../../website/src/gpu/data/japan-earthquakes.json';
import rainfall from '../../../../website/src/gpu/data/helene-rain.json';
import earthquakeCalendar from './japan-earthquakes-utc-days.json';

const columns = import.meta.glob<string>(
  '../../spatial-analysis-showcase/public/data/us-counties/{medianHouseholdIncome,population,poverty150,noInternet,unemploymentRate2023,places_diabetes_ageAdj,popDensity}.bin',
  {eager: true, query: '?url&inline', import: 'default'}
);
const names: Record<string, string> = {
  medianHouseholdIncome: 'Median income ($)',
  population: 'Population',
  poverty150: 'Below 150% of poverty (%)',
  noInternet: 'No internet (%)',
  unemploymentRate2023: 'Unemployment 2023 (%)',
  places_diabetes_ageAdj: 'Diabetes (%)',
  popDensity: 'People per km²'
};
function countyDataset(): MapDataset {
  const features: MapFeature[] = JSON.parse(counties).features;
  const records = new Map(countyNames.fips.map((code, index) => [code, index]));
  const data = Object.entries(columns).map(([path, url]) => {
    const key = path.split('/').at(-1)!.split('.')[0];
    const values = new Float32Array(
      Uint8Array.from(atob(url.split(',')[1]), character => character.charCodeAt(0)).buffer
    );
    if (values.length !== records.size) throw new Error('County column size mismatch: ' + key);
    return {field: names[key], values};
  });
  for (const feature of features) {
    const {name, state, fips} = feature.properties;
    const index = records.get(String(fips));
    if (index === undefined) throw new Error('Missing county ' + fips);
    feature.properties = {name: name + ', ' + state, state, FIPS: fips};
    for (const {field, values} of data) {
      feature.properties[field] = Number.isFinite(values[index])
        ? Number(values[index].toFixed(2))
        : null;
    }
  }
  return {
    name: 'US counties',
    features,
    style: {field: names.medianHouseholdIncome, palette: 'Ocean', opacity: 0.97, classes: 7},
    source:
      'US Census Bureau · SAIPE 2022, ACS 2018–22, CDC/ATSDR SVI, PLACES and BLS via USDA ERS.'
  };
}
function observationDataset(seismic: boolean): MapDataset {
  const {
    data,
    bounds: [west, south, east, north]
  } = seismic ? earthquakes : rainfall;
  const buffer = Uint8Array.from(atob(data), character => character.charCodeAt(0));
  const view = new DataView(buffer.buffer);
  const utcDays = seismic
    ? new DataView(
        Uint8Array.from(atob(earthquakeCalendar.utcDays), character => character.charCodeAt(0))
          .buffer
      )
    : null;
  const features = Array.from({length: buffer.length / 8}, (_, index): MapFeature => {
    const read = (offset: number) => view.getUint16(index * 8 + offset, true);
    const longitude = west + ((east - west) * read(0)) / 10000,
      latitude = south + ((north - south) * read(2)) / 10000;
    return {
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [longitude, latitude]},
      properties: utcDays
        ? {
            name: 'Event ' + (index + 1),
            Magnitude: read(4) / 100,
            Day: new Date(utcDays.getUint16(index * 2, true) * 86_400_000)
              .toISOString()
              .slice(0, 10),
            'Elapsed days': read(6)
          }
        : {
            name: 'Station ' + (index + 1),
            'Sep 27 (mm)': read(4) / 10,
            'Sep 26 (mm)': read(6) === 65535 ? null : read(6) / 10
          }
    };
  });
  return {
    name: seismic ? 'Japan earthquakes' : 'Helene rainfall',
    features,
    source: seismic
      ? 'USGS ComCat via poopdeck.gl · 2020–24. Day is the UTC calendar date. Elapsed days start at the archive origin.'
      : 'NOAA GHCN-Daily · September 26–27, 2024, in millimeters.',
    style: {
      field: seismic ? 'Magnitude' : 'Sep 27 (mm)',
      palette: seismic ? 'Ember' : 'Ocean',
      size: seismic ? 3.5 : 3,
      opacity: 0.8,
      method: 'equal'
    }
  };
}
const national = countyDataset();
export const INITIAL_LAYERS = [national];
const context: MapContext = {
  land: JSON.parse(countries).features,
  water: JSON.parse(lakes).features,
  borders: JSON.parse(states).features,
  credit: 'Natural Earth · US Census',
  labels: (
    [
      ['Seattle', -122.33, 47.61],
      ['San Francisco', -122.42, 37.77],
      ['Los Angeles', -118.24, 34.05],
      ['Denver', -104.99, 39.74],
      ['Dallas', -96.8, 32.77],
      ['Chicago', -87.63, 41.88],
      ['New York', -74.01, 40.71],
      ['Miami', -80.19, 25.76],
      ['Atlanta', -84.39, 33.75],
      ['Minneapolis', -93.27, 44.98],
      ['Phoenix', -112.07, 33.45],
      ['Kansas City', -94.58, 39.1],
      ['Washington', -77.04, 38.9],
      ['Boston', -71.06, 42.36],
      ['Houston', -95.37, 29.76],
      ['Portland', -122.68, 45.52],
      ['Salt Lake City', -111.89, 40.76],
      ['New Orleans', -90.07, 29.95],
      ['Toronto', -79.38, 43.65],
      ['Montréal', -73.57, 45.5],
      ['Vancouver', -123.12, 49.28],
      ['Mexico City', -99.13, 19.43],
      ['Monterrey', -100.31, 25.69],
      ['Nashville', -86.78, 36.16],
      ['Charlotte', -80.84, 35.23],
      ['Asheville', -82.55, 35.6],
      ['Charleston', -79.93, 32.78],
      ['Tampa', -82.46, 27.95],
      ['Tokyo', 139.69, 35.69],
      ['Osaka', 135.5, 34.69],
      ['Sendai', 140.87, 38.27],
      ['Fukuoka', 130.4, 33.59],
      ['Sapporo', 141.35, 43.06],
      ['Nagoya', 136.9, 35.18],
      ['Hiroshima', 132.46, 34.39],
      ['Seoul', 126.98, 37.57],
      ['Busan', 129.07, 35.18]
    ] as [string, number, number][]
  ).map(([name, longitude, latitude]) => ({name, point: [longitude, latitude], minimumZoom: 3}))
};
const samples: MapSample[] = [
  {
    name: 'Chicago census tracts',
    description: '791 tracts · income, health and mobility',
    async load() {
      const [{default: geometry}, {default: manifest}, {fields, getCommunity, getTract}] =
        await Promise.all([
          import('../../spatial-analysis-showcase/public/data/chicago-tracts/tracts.geojson?raw'),
          import('../../spatial-analysis-showcase/public/data/chicago-tracts/manifest.json'),
          import('./explorer-data')
        ]);
      const features: MapFeature[] = JSON.parse(geometry).features;
      const records = new Map(manifest.geoid.map((code, index) => [code, index]));
      for (const feature of features) {
        const identifier = String(feature.properties['GEOID']);
        const row = records.get(identifier);
        if (row === undefined) throw new Error('Missing census tract ' + identifier);
        feature.properties = {
          name: getCommunity(row) + ' · ' + getTract(row),
          GEOID: identifier,
          Community: getCommunity(row)
        };
        for (const {label, values} of fields) {
          feature.properties[label] = Number.isFinite(values[row])
            ? Number(values[row].toFixed(2))
            : null;
        }
      }
      return {
        name: 'Chicago census tracts',
        source: 'US Census ACS 2020–24 · CDC/ATSDR SVI 2018–22 · CDC PLACES 2025.',
        features,
        style: {field: 'Median household income', palette: 'Viridis'}
      };
    }
  },
  {
    name: 'Japan earthquakes',
    description: '3,930 events · USGS ComCat, 2020–24',
    load: () => observationDataset(true)
  },
  {
    name: 'Helene rainfall',
    description: '6,135 stations · NOAA, September 2024',
    load: () => observationDataset(false)
  },
  {
    name: 'US counties',
    description: '3,109 counties · income, population and health',
    load: () => national
  },
  {
    name: 'US states',
    description: 'Contiguous states and DC · US Census Bureau',
    load: () => ({
      name: 'US states',
      features: context.borders!,
      style: {field: '', opacity: 0.35},
      source: 'US Census Bureau · 2022'
    })
  },
  {
    name: 'World countries',
    description: 'Country polygons · Natural Earth 1:110m',
    load: () => ({
      name: 'World countries',
      features: context.land!,
      source: 'Natural Earth · 1:110m'
    })
  }
];

export default function GIS({
  onInspect,
  ...props
}: Pick<
  MapWorkspaceViewProps,
  | 'workspace'
  | 'brand'
  | 'actions'
  | 'renderAnalysis'
  | 'renderResults'
  | 'catalogBridge'
  | 'labRequest'
> & {
  onInspect: (identity: GPUAnalysisOperatorIdentity) => void;
}) {
  return (
    <MapWorkspaceView
      {...props}
      context={context}
      samples={samples}
      onExplore={kind =>
        onInspect({
          package: '@luma-contributors/analysis/gpu-spatial-analysis',
          exportName:
            kind === 'point'
              ? 'GPUKernelDensity'
              : kind === 'polygon'
                ? 'GPULocalMoran'
                : kind === 'line'
                  ? 'GPULineDensity'
                  : 'GPUAffineTransform'
        })
      }
    />
  );
}
