// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUSplatSelectionParameterValues,
  GPUSplatSelection
} from '@luma-contributors/analysis/splat-analysis';
import {GPUCompaction, GPUGather} from '@luma.gl/graph/gpu-core';
import type {CatalogGpuContext, CatalogRunOutput, CatalogRunResult} from '../catalog-binding-types';
import {addCatalogDiagnostic, appendCatalogRow, makeCatalogTable} from '../catalog-geojson';
import {withCatalogGpuSession, type CatalogGpuSession} from '../catalog-gpu-session';
import {
  importResidentSplatColumns,
  MISSING_SPLAT_SOURCE_ID,
  prepareCatalogSplatSelection,
  SPLAT_SELECTION_ID,
  validateCatalogSplatRowCount,
  validateResidentSplatColumns,
  type CatalogResidentSplatScene,
  type CatalogSplatSceneViews,
  type CatalogSplatSelectionSettings,
  type CatalogSplatSphere
} from './catalog-splat-selection-input';

export const SPLAT_SELECTION_TABLE_ID = 'selected-splats';
export const SPLAT_SELECTION_STATUS_TABLE_ID = 'splat-selection-status';

/** Runs the same selector and result publication for borrowed and session-owned columns. */
export async function runCatalogSplatSelection(
  {device, signal}: CatalogGpuContext,
  settings: CatalogSplatSelectionSettings,
  rowCount: number,
  getScene: (session: CatalogGpuSession) => CatalogSplatSceneViews
): Promise<CatalogRunOutput> {
  signal?.throwIfAborted();
  const result = await withCatalogGpuSession(device, SPLAT_SELECTION_ID, async session => {
    const {sourceIds, ...scene} = getScene(session);
    const criteria = {sphere: true};
    const parameters = session.input(
      'sphere-parameters',
      getGPUSplatSelectionParameterValues(criteria, {
        sphere: {center: settings.center, radius: settings.radius}
      }),
      'uint32'
    );
    const mask = session.output('selection-mask', 'uint32', rowCount);
    const keptCount = session.output('kept-count', 'uint32', 1);
    const invalidCount = session.output('invalid-count', 'uint32', 1);
    session.graph.add(
      new GPUSplatSelection({
        scene,
        criteria,
        regionMode: 'centers',
        parameters,
        output: {
          mask: mask.view,
          status: {keptCount: keptCount.view, invalidCount: invalidCount.view}
        }
      })
    );

    const sourceRows = session.input(
      'source-rows',
      Uint32Array.from({length: rowCount}, (_, row) => row),
      'uint32'
    );
    const selectedRows = session.output('selected-rows', 'uint32', rowCount);
    const selectedCount = session.output('selected-count', 'uint32', 1);
    session.graph.add(
      new GPUCompaction({
        id: 'compact-selected-rows',
        input: sourceRows,
        flags: mask.view,
        output: selectedRows.view,
        count: selectedCount.view
      })
    );
    // The gathers run over capacity. Only the stable compact prefix is published.
    const selectedIds = session.output('selected-ids', 'uint32', rowCount);
    const selectedPositions = session.output('selected-positions', 'float32x3', rowCount);
    session.graph.add(
      new GPUGather({
        id: 'gather-selected-ids',
        source: sourceIds,
        indices: selectedRows.view,
        output: selectedIds.view
      })
    );
    session.graph.add(
      new GPUGather({
        id: 'gather-selected-positions',
        source: scene.positions,
        indices: selectedRows.view,
        output: selectedPositions.view
      })
    );
    await session.compile(signal);
    session.run(signal);

    const count = await session.readScalar(selectedCount);
    signal?.throwIfAborted();
    const excluded = await session.readScalar(invalidCount);
    signal?.throwIfAborted();
    const retained = await session.readScalar(keptCount);
    signal?.throwIfAborted();
    validateRequirement(
      SPLAT_SELECTION_ID,
      count <= rowCount && retained === count && excluded <= rowCount - count,
      'selection status must agree with the compact count and fit scene.rowCount'
    );

    const table = makeCatalogTable(SPLAT_SELECTION_TABLE_ID, 'Selected splats', {
      source_row: 'int32',
      source_id: 'float64',
      validity: 'int32',
      x: 'float64',
      y: 'float64',
      z: 'float64',
      x_meters: 'float64',
      y_meters: 'float64',
      z_meters: 'float64'
    });
    if (count > 0) {
      const rows = await session.readUint32(selectedRows, count);
      signal?.throwIfAborted();
      const identities = await session.readUint32(selectedIds, count);
      signal?.throwIfAborted();
      const positions = await session.readFloat32(selectedPositions, count);
      signal?.throwIfAborted();
      for (let row = 0; row < count; row++) {
        const coordinateOffset = row * 3;
        const x = positions[coordinateOffset];
        const y = positions[coordinateOffset + 1];
        const z = positions[coordinateOffset + 2];
        const identity = identities[row];
        appendCatalogRow(table, {
          source_row: rows[row],
          source_id: identity === MISSING_SPLAT_SOURCE_ID ? null : identity,
          validity: 1,
          x,
          y,
          z,
          x_meters: x * settings.metersPerUnit,
          y_meters: y * settings.metersPerUnit,
          z_meters: z * settings.metersPerUnit
        });
      }
    }
    const status = makeCatalogTable(SPLAT_SELECTION_STATUS_TABLE_ID, 'Splat selection counts', {
      row_count: 'int32',
      count: 'int32',
      invalid_count: 'int32',
      meters_per_unit: 'float64'
    });
    appendCatalogRow(status, {
      row_count: rowCount,
      count,
      invalid_count: excluded,
      meters_per_unit: settings.metersPerUnit
    });
    const diagnostics: CatalogRunOutput['diagnostics'] = [];
    if (excluded > 0) {
      addCatalogDiagnostic(
        diagnostics,
        'invalid-splat-rows',
        'warning',
        'The selector excluded unmasked rows with invalid Gaussian columns.',
        excluded
      );
    }
    return {
      tables: [table, status],
      diagnostics,
      summary: {rowCount, count, invalidCount: excluded, metersPerUnit: settings.metersPerUnit},
      dispatchedContributors: ['GPUSplatSelection']
    };
  });
  signal?.throwIfAborted();
  return result;
}

/**
 * Selects splat centres in a closed metric sphere using borrowed buffers on the caller's device.
 * Publishes the bounded result as Kepler catalog tables, ordered by source row. Coordinates
 * stay in the scene's local Cartesian frame. A cancelled run rejects after scoped GPU cleanup.
 */
export async function runCatalogResidentSplatSelection(
  {device, signal}: CatalogGpuContext,
  inputScene: CatalogResidentSplatScene,
  sphere: CatalogSplatSphere
): Promise<CatalogRunResult> {
  signal?.throwIfAborted();
  validateRequirement(SPLAT_SELECTION_ID, inputScene != null, 'scene must be given');
  validateRequirement(SPLAT_SELECTION_ID, sphere != null, 'sphere must be given');
  const {rowCount, metersPerUnit, positions, scales, rotations, opacities, sourceIds, mask} =
    inputScene;
  const scene = {rowCount, metersPerUnit, positions, scales, rotations, opacities, sourceIds, mask};
  validateCatalogSplatRowCount(rowCount);
  const settings = prepareCatalogSplatSelection(metersPerUnit, sphere.center, sphere.radiusMeters);
  validateResidentSplatColumns(device, scene);
  const output = await runCatalogSplatSelection({device, signal}, settings, rowCount, session =>
    importResidentSplatColumns(session, scene)
  );
  signal?.throwIfAborted();
  return {
    ...output,
    operationId: SPLAT_SELECTION_ID,
    engine: 'gpu',
    parameters: {
      center: settings.center,
      radiusMeters: settings.radiusMeters,
      metersPerUnit: settings.metersPerUnit
    },
    dispatchedContributors: ['GPUSplatSelection']
  };
}
