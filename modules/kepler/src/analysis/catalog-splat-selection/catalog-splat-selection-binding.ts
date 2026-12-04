// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {CatalogOperationBinding} from '../catalog-binding-types';
import {validateCatalogTableInput} from '../catalog-data-input';
import type {CatalogOutputTable} from '../catalog-geojson';
import {
  runCatalogSplatSelection,
  SPLAT_SELECTION_STATUS_TABLE_ID,
  SPLAT_SELECTION_TABLE_ID
} from './catalog-splat-selection';
import {
  MAXIMUM_CATALOG_SPLAT_ROWS,
  MISSING_SPLAT_SOURCE_ID,
  prepareCatalogSplatSelection,
  SPLAT_SCENE_COLUMNS,
  SPLAT_SELECTION_ID,
  validateCatalogSplatRowCount
} from './catalog-splat-selection-input';

function getNumericColumn(table: CatalogOutputTable, name: string) {
  validateRequirement(
    SPLAT_SELECTION_ID,
    Object.hasOwn(table.columns, name) &&
      (table.columnTypes[name] === 'float64' || table.columnTypes[name] === 'int32'),
    `scene.columns.${name} must be a numeric column with scene.rowCount values`
  );
  return table.columns[name];
}

function packFloatColumns(table: CatalogOutputTable, names: readonly string[]): Float32Array {
  const columns = names.map(name => getNumericColumn(table, name));
  const packed = new Float32Array(table.rowCount * columns.length);
  for (let row = 0; row < table.rowCount; row++) {
    for (let component = 0; component < columns.length; component++) {
      const value = columns[component][row];
      // Missing or nonnumeric Gaussian values are invalid on the GPU after mask evaluation.
      packed[row * columns.length + component] = typeof value === 'number' ? value : NaN;
    }
  }
  return packed;
}

function packUnsignedColumn(table: CatalogOutputTable, name: 'source_id' | 'mask'): Uint32Array {
  return Uint32Array.from(getNumericColumn(table, name), (value, row) => {
    if (name === 'source_id' && value === null) return MISSING_SPLAT_SOURCE_ID;
    const numericValue = typeof value === 'number' ? value : NaN;
    validateCapacity(
      SPLAT_SELECTION_ID,
      `scene.columns.${name}[${row}]`,
      numericValue,
      0,
      0xffffffff
    );
    return numericValue;
  });
}

/** Catalog bridge for a bounded scalar table. For already uploaded columns use the resident entry. */
export const SPLAT_SELECTION_BINDING: CatalogOperationBinding = {
  id: SPLAT_SELECTION_ID,
  title: 'Select splats in a sphere',
  domain: 'analysis',
  summary: 'Selects Gaussian centres inside a closed sphere in a calibrated local scene.',
  capabilityIds: ['splat-scene-preparation'],
  contributorNames: ['GPUSplatSelection'],
  gpuContributorNames: ['GPUSplatSelection'],
  contributorIdentities: [
    {package: '@luma-contributors/analysis/splat-analysis', exportName: 'GPUSplatSelection'}
  ],
  engine: 'gpu',
  inputs: [
    {
      name: 'scene',
      label: 'Decoded Gaussian scene',
      dataKind: 'table',
      accepts: [],
      maximumFeatures: MAXIMUM_CATALOG_SPLAT_ROWS,
      maximumVertices: 0
    }
  ],
  parameters: [
    {
      name: 'center',
      label: 'Sphere centre (local scene units)',
      kind: 'number-list',
      maximumLength: 3,
      defaultValue: [0, 0, 0]
    },
    {
      name: 'radiusMeters',
      label: 'Sphere radius',
      kind: 'number',
      unit: 'm',
      nonzero: true,
      minimum: 0,
      defaultValue: 1
    },
    {
      name: 'metersPerUnit',
      label: 'Meters per scene unit',
      kind: 'number',
      nonzero: true,
      minimum: 0
    }
  ],
  outputs: [
    {
      tableId: SPLAT_SELECTION_TABLE_ID,
      label: 'Selected splats',
      geometry: 'none',
      identityColumns: ['source_row', 'source_id'],
      maximumRows: MAXIMUM_CATALOG_SPLAT_ROWS
    },
    {
      tableId: SPLAT_SELECTION_STATUS_TABLE_ID,
      label: 'Splat selection counts',
      geometry: 'none',
      identityColumns: [],
      maximumRows: 1
    }
  ],
  cleanup:
    'The scoped catalog GPU session releases its resources. Kepler publishes the plain result tables in the analysis report.',
  declaredBehavior: [
    'Supply x, y, z, scale_x, scale_y, scale_z, rotation_w, rotation_x, rotation_y, rotation_z, opacity and source_id as numeric columns. The optional uint32 mask excludes rows with value zero.',
    'The required metersPerUnit calibrates all three scene axes. The closed sphere uses radiusMeters divided by metersPerUnit.',
    'Retained valid centres are published in source-row order with local coordinates, local metres and exact uint32 identities. The missing identity word 0xffffffff is published as null.',
    'The count table includes the total input rows, selected rows, unmasked invalid Gaussian rows and scene scale, including for an empty selection.'
  ],
  limitation:
    'One bounded local Cartesian scene of decoded Gaussian columns. Centre selection uses float32 and requires a positive radius.',
  runDataGpu: async (context, inputs, values) => {
    context.signal?.throwIfAborted();
    const input = inputs['scene'];
    validateRequirement(
      SPLAT_SELECTION_ID,
      input?.type === 'table',
      'scene must be a geometry-free table'
    );
    const {table} = input;
    validateRequirement(
      SPLAT_SELECTION_ID,
      table.coordinateSystem === undefined || table.coordinateSystem === 'planar',
      'scene.table.coordinateSystem must be planar or omitted for local Cartesian coordinates'
    );
    const {rowCount} = table;
    validateCatalogSplatRowCount(rowCount);
    validateCatalogTableInput(SPLAT_SELECTION_ID, input, MAXIMUM_CATALOG_SPLAT_ROWS);
    const settings = prepareCatalogSplatSelection(
      values['metersPerUnit'] as number,
      values['center'] as readonly number[] | undefined,
      values['radiusMeters'] as number
    );
    const positions = packFloatColumns(table, SPLAT_SCENE_COLUMNS.positions);
    const scales = packFloatColumns(table, SPLAT_SCENE_COLUMNS.scales);
    const rotations = packFloatColumns(table, SPLAT_SCENE_COLUMNS.rotations);
    const opacities = packFloatColumns(table, SPLAT_SCENE_COLUMNS.opacities);
    const sourceIds = packUnsignedColumn(table, SPLAT_SCENE_COLUMNS.sourceIds[0]);
    const mask = Object.hasOwn(table.columns, 'mask')
      ? packUnsignedColumn(table, 'mask')
      : undefined;
    return runCatalogSplatSelection(context, settings, rowCount, session => ({
      positions: session.input('positions', positions, 'float32x3'),
      scales: session.input('scales', scales, 'float32x3'),
      rotations: session.input('rotations', rotations, 'float32x4'),
      opacities: session.input('opacities', opacities, 'float32'),
      sourceIds: session.input('source-ids', sourceIds, 'uint32'),
      ...(mask ? {mask: session.input('mask', mask, 'uint32')} : {})
    }));
  }
};
