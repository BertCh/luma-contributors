// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import tracts from '../../spatial-analysis-showcase/public/data/chicago-tracts/manifest.json';
import communities from '../../spatial-analysis-showcase/public/data/chicago-community-areas/manifest.json';
import {chicago, variables} from './chicago';

export const PALETTES = {
  Viridis: [
    '#45216e',
    '#423c91',
    '#345dac',
    '#277fa3',
    '#159b93',
    '#35b97d',
    '#87d353',
    '#cfe948',
    '#ffed64'
  ],
  Ember: [
    '#31215f',
    '#542483',
    '#823095',
    '#ab388d',
    '#d14478',
    '#ed625c',
    '#fc9155',
    '#fdbe76',
    '#ffe69c'
  ],
  Ocean: [
    '#e3f6f6',
    '#bceae7',
    '#8edcd5',
    '#59c9c6',
    '#2bb0b9',
    '#168da8',
    '#196b95',
    '#174977',
    '#142b5d'
  ],
  Diverging: [
    '#363494',
    '#4f71bc',
    '#82aed9',
    '#c0dcf0',
    '#fff6df',
    '#fcd2a1',
    '#f58d63',
    '#db4542',
    '#9e183f'
  ]
};

const SURVEY = 'CDC/ATSDR SVI · 2018–22';
const indicators = [
  {
    column: 'medianHouseholdIncome',
    label: 'Median household income',
    source: 'US Census ACS · 2020–24'
  },
  ...variables,
  {column: 'noVehiclePct', label: 'Households without a vehicle', source: SURVEY},
  {column: 'unemployedPct', label: 'Unemployment rate', source: SURVEY},
  {column: 'population', label: 'Population', source: SURVEY}
];

export const fields = indicators.map(({column, label, source}) => {
  const money = column === 'medianHouseholdIncome';
  const percent = column !== 'population' && !money;
  const formatter = new Intl.NumberFormat('en-US', {maximumFractionDigits: percent ? 1 : 0});
  return {
    key: column,
    label,
    source,
    values: chicago.columns[column],
    format: (value: number) =>
      Number.isFinite(value)
        ? `${money ? '$' : ''}${formatter.format(value)}${percent ? '%' : ''}`
        : 'No data'
  };
});
export type Field = (typeof fields)[number];
export type ChicagoView = {
  column: string;
  setColumn: (column: string) => void;
  selected: number | null;
  setSelected: (row: number | null) => void;
};
export const rows = Array.from({length: chicago.count}, (_, index) => index);

export function getCommunity(row: number) {
  return communities.names[chicago.columns['communityArea'][row] - 1] ?? 'Chicago';
}

export function getTract(row: number) {
  const code = tracts.geoid[row].slice(-6);
  return String(Number(code.slice(0, 4))) + (code.endsWith('00') ? '' : `.${code.slice(4)}`);
}

export function downloadRows(indices: readonly number[]) {
  const csv = [
    ['GEOID', 'Community area', ...fields.map(field => field.label)],
    ...indices.map(row => [
      tracts.geoid[row],
      getCommunity(row),
      ...fields.map(({values}) =>
        Number.isFinite(values[row]) ? Number(values[row].toFixed(2)) : ''
      )
    ])
  ]
    .map(line => line.join(','))
    .join('\r\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([csv], {type: 'text/csv;charset=utf-8'}));
  link.download = 'chicago-tracts.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
