// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {GPU_CLASSIFICATION_AGREEMENT_STATUS} from '@luma-contributors/analysis/dataframe-analysis';
import {exportGeoArrowResult} from '@luma-contributors/analysis/geospatial-analysis';
import {GPU_PREDICTION_RECONCILIATION_NO_ROW} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {materializeGPURasterMaskPolygonsGeoArrow} from '@luma-contributors/analysis/raster-analysis';
import * as arrow from 'apache-arrow';
import {submitGraph} from '../../../../spatial-analysis-shared/graph-buffers';
import {SpatialAnalysisResources} from '../../engine/resources';
import {
  MAP_UPDATE_ID,
  prepareMapUpdateInputs,
  type MapUpdateAttribution,
  type MapUpdateJourneyOptions
} from './map-update-inputs';
import {createMapUpdateGraph} from './map-update-graph';

/**
 * Runs one imagery window. Readback begins only after the map-update graph has been submitted.
 * A failed stage leaves its status available and withholds the dependent report or export.
 */
export async function runMapUpdateJourney(
  device: Device,
  options: MapUpdateJourneyOptions,
  signal?: AbortSignal
) {
  signal?.throwIfAborted();
  const input = await prepareMapUpdateInputs(options, signal);
  const resources = new SpatialAnalysisResources(device, MAP_UPDATE_ID);
  try {
    const pipeline = createMapUpdateGraph(resources, input);
    const {
      graph,
      words,
      floats,
      readStatus,
      polygons,
      regularized,
      reconciliation,
      agreement,
      stages
    } = pipeline;
    signal?.throwIfAborted();
    const compiled = resources.track(await graph.compileAsync());
    signal?.throwIfAborted();
    submitGraph(device, compiled);

    const [
      window,
      inference,
      mask,
      simplification,
      regularization,
      referenceCoverage,
      referenceMembership,
      observedMembership,
      reconciliationStatus,
      agreementStatus,
      labels,
      validity
    ] = await Promise.all([
      readStatus(stages.window),
      readStatus(stages.inference),
      readStatus(stages.mask),
      readStatus(stages.simplification),
      readStatus(stages.regularization),
      readStatus(stages.referenceCoverage),
      readStatus(stages.referenceMembership),
      readStatus(stages.observedMembership),
      readStatus(stages.reconciliation),
      readStatus(stages.agreement),
      words(pipeline.labels),
      words(pipeline.validity)
    ]);
    signal?.throwIfAborted();
    const imageComplete =
      window.complete === 1 && inference.complete === 1 && inference.approximation === 0;
    const geometryComplete = imageComplete && regularization.complete === 1;
    const pixelReport =
      imageComplete && referenceCoverage.overflow === 0 && agreementStatus.complete === 1
        ? await readPixelReport()
        : null;
    const observationsComplete = [referenceMembership, observedMembership].every(
      stage => stage.overflow === 0 && stage.uncertainCount === 0
    );
    const objectReport =
      geometryComplete && observationsComplete && reconciliationStatus.complete === 1
        ? await readObjectReport(regularization.count)
        : null;
    signal?.throwIfAborted();

    const status = {
      complete: Number(pixelReport !== null && objectReport !== null),
      stages: {
        window,
        inference,
        mask,
        simplification,
        regularization,
        referenceCoverage,
        referenceMembership,
        observedMembership,
        reconciliation: reconciliationStatus,
        agreement: agreementStatus
      }
    };
    let featureTable: arrow.Table | null = null;
    let geoParquet: ArrayBuffer | null = null;
    if (pixelReport && objectReport) {
      const {count, ringCount, vertexCount} = regularization;
      const [positions, ringOffsets, polygonOffsets] = await Promise.all([
        floats(polygons.positions, 2 * vertexCount),
        words(polygons.ringOffsets, ringCount + 1),
        words(polygons.polygonOffsets, count + 1)
      ]);
      signal?.throwIfAborted();
      const materialized = materializeGPURasterMaskPolygonsGeoArrow(
        {
          positions,
          ringOffsets,
          polygonOffsets,
          count,
          ringCount,
          vertexCount
        },
        {localOrigin: input.localOrigin}
      );
      featureTable = makeExportTable(
        materialized,
        objectReport,
        input.attribution,
        input.coordinateSystem?.definition,
        status
      );
      geoParquet = await exportGeoArrowResult(featureTable, {
        format: 'geoparquet',
        sourceDatasetIds: input.attribution.map(dataset => dataset.id),
        computationRecord: {id: MAP_UPDATE_ID, runId: input.runId}
      });
      signal?.throwIfAborted();
    }
    return {
      grid: input.grid,
      labels,
      validity,
      pixelReport,
      objectReport,
      featureTable,
      geoParquet,
      attribution: input.attribution,
      status
    };

    async function readPixelReport() {
      const [
        confusionMatrix,
        support,
        precision,
        recall,
        f1,
        intersectionOverUnion,
        metricValidity,
        overallAccuracy,
        kappa
      ] = await Promise.all([
        floats(agreement.confusionMatrix),
        floats(agreement.support),
        floats(agreement.precision),
        floats(agreement.recall),
        floats(agreement.f1),
        floats(agreement.intersectionOverUnion),
        words(agreement.validity),
        floats(agreement.overallAccuracy),
        floats(agreement.kappa)
      ]);
      const {code} = agreementStatus;
      const {success, undefinedKappa} = GPU_CLASSIFICATION_AGREEMENT_STATUS;
      return {
        classOrder: [0, 1] as const,
        confusionMatrix,
        support,
        precision,
        recall,
        f1,
        intersectionOverUnion,
        metricValidity,
        overallAccuracy: code === success || code === undefinedKappa ? overallAccuracy[0] : null,
        kappa: code === success ? kappa[0] : null
      };
    }

    async function readObjectReport(count: number) {
      const [
        sourceCells,
        regularizedRows,
        matchRows,
        changeFlags,
        objectCounts,
        referenceMatchRows,
        rasterCellCounts,
        validCellCounts
      ] = await Promise.all([
        words(polygons.sourceFeatureRows, count),
        words(regularized, count),
        words(reconciliation.prediction.matchRows, count),
        words(reconciliation.prediction.changeFlags, count),
        words(reconciliation.summary.counts),
        words(reconciliation.reference.matchRows),
        words(pipeline.referenceCellCount),
        words(pipeline.observedCellCount)
      ]);
      const predictions = Array.from(sourceCells, (sourceCell, row) => ({
        sourceCell,
        referenceId:
          matchRows[row] === GPU_PREDICTION_RECONCILIATION_NO_ROW
            ? null
            : input.referenceIds[matchRows[row]],
        changeFlags: changeFlags[row],
        regularized: regularizedRows[row]
      }));
      const missingReferenceIds: string[] = [];
      const unobservedReferenceIds: string[] = [];
      const partiallyObservedReferenceIds: string[] = [];
      input.referenceIds.forEach((referenceId, row) => {
        if (referenceMatchRows[row] !== GPU_PREDICTION_RECONCILIATION_NO_ROW) return;
        if (validCellCounts[row] === 0) {
          unobservedReferenceIds.push(referenceId);
        } else if (
          input.storedReferenceWithinWindow[row] === 0 ||
          validCellCounts[row] !== rasterCellCounts[row]
        ) {
          partiallyObservedReferenceIds.push(referenceId);
        } else {
          missingReferenceIds.push(referenceId);
        }
      });
      return {
        predictions,
        missingReferenceIds,
        unobservedReferenceIds,
        partiallyObservedReferenceIds,
        counts: Uint32Array.of(objectCounts[0], missingReferenceIds.length, objectCounts[2]),
        referenceObservations: input.referenceIds.map((referenceId, row) => ({
          referenceId,
          cellCount: rasterCellCounts[row],
          validCellCount: validCellCounts[row],
          withinWindow: input.storedReferenceWithinWindow[row] === 1
        }))
      };
    }
  } finally {
    resources.destroy();
  }
}

export type MapUpdateJourneyResult = Awaited<ReturnType<typeof runMapUpdateJourney>>;

type MapUpdateFeature = {
  sourceCell: number;
  referenceId: string | null;
  changeFlags: number;
  regularized: number;
};

function makeExportTable(
  geometry: arrow.Table,
  objectReport: {
    predictions: readonly MapUpdateFeature[];
    missingReferenceIds: readonly string[];
    unobservedReferenceIds: readonly string[];
    partiallyObservedReferenceIds: readonly string[];
  },
  attribution: readonly MapUpdateAttribution[],
  coordinateSystem: Readonly<Record<string, unknown>> | undefined,
  status: unknown
): arrow.Table {
  const {
    predictions: features,
    missingReferenceIds,
    unobservedReferenceIds,
    partiallyObservedReferenceIds
  } = objectReport;
  const geometryField = geometry.schema.fields[0];
  const geometryMetadata = new Map(geometryField.metadata);
  geometryMetadata.set('ARROW:extension:metadata', JSON.stringify({crs: coordinateSystem ?? null}));
  const sourceCell = arrow.makeVector(Uint32Array.from(features, feature => feature.sourceCell));
  const referenceId = arrow.vectorFromArray(
    features.map(feature => feature.referenceId),
    new arrow.Utf8()
  );
  const changeFlags = arrow.makeVector(Uint32Array.from(features, feature => feature.changeFlags));
  const regularized = arrow.makeVector(Uint32Array.from(features, feature => feature.regularized));
  const fields = [
    geometryField.clone({metadata: geometryMetadata}),
    new arrow.Field('source_cell', sourceCell.type, false),
    new arrow.Field('reference_id', referenceId.type, true),
    new arrow.Field('change_flags', changeFlags.type, false),
    new arrow.Field('regularized', regularized.type, false)
  ];
  const schema = new arrow.Schema(
    fields,
    new Map([
      ['luma-contributors:attribution', JSON.stringify(attribution)],
      ['luma-contributors:geometry-status', JSON.stringify(status)],
      ['luma-contributors:missing-reference-ids', JSON.stringify(missingReferenceIds)],
      ['luma-contributors:unobserved-reference-ids', JSON.stringify(unobservedReferenceIds)],
      [
        'luma-contributors:partially-observed-reference-ids',
        JSON.stringify(partiallyObservedReferenceIds)
      ]
    ])
  );
  if (features.length === 0) return new arrow.Table(schema);
  const children = [
    geometry.batches[0].data.children[0],
    sourceCell.data[0],
    referenceId.data[0],
    changeFlags.data[0],
    regularized.data[0]
  ];
  const batch = new arrow.RecordBatch(
    schema,
    arrow.makeData({
      type: new arrow.Struct(fields),
      length: features.length,
      children
    })
  );
  return new arrow.Table(schema, [batch]);
}
