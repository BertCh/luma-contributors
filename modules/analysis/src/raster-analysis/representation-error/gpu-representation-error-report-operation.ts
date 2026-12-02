// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  resolveRasterOperationBand,
  snapshotRasterOperationBand
} from '../raster-grid/raster-operation-band';
import {
  captureRepresentationErrorStatus,
  GPURepresentationErrorReport,
  snapshotRepresentationErrorGrid,
  validateRepresentationErrorBandMetadata,
  type GPURepresentationErrorReportProps
} from './gpu-representation-error-report';
import {
  getRepresentationErrorTileLayout,
  REPRESENTATION_ERROR_REPORT_ID
} from './representation-error-parameters';

/** Buffer raster band expressed with logical graph value names. */
export type RepresentationErrorReportOperationBand = Omit<
  GPURasterBufferBand,
  'storage' | 'validity'
> & {
  storage: {kind: 'buffer'; values: string};
  validity?: string;
};

type RepresentationErrorReportTableValues = {
  metrics: string;
  counts: string;
  diagnostics: string;
};

/** Logical graph names for the same buffer layout used by GPURepresentationErrorReport. */
export type RepresentationErrorReportOperationProps = Pick<
  GPURepresentationErrorReportProps,
  'id' | 'grid' | 'tileSize'
> & {
  reference: RepresentationErrorReportOperationBand;
  reconstructed: RepresentationErrorReportOperationBand;
  parameters: string;
  output: {
    tiles: RepresentationErrorReportTableValues;
    global: RepresentationErrorReportTableValues;
    status: {validity: string; complete: string; invalidCount: string};
  };
};

/** Command operation form for buffer raster bands. */
export class GPURepresentationErrorReportOperation extends GPUContributorOperation {
  constructor(props: RepresentationErrorReportOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'tileSize',
      'reference',
      'reconstructed',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? REPRESENTATION_ERROR_REPORT_ID;
    const grid = snapshotRepresentationErrorGrid(id, captured.grid);
    const {tileSize, parameters} = captured;
    const {tileCount} = getRepresentationErrorTileLayout(id, grid.width, grid.height, tileSize);
    const reference = snapshotRasterOperationBand(captured.reference);
    const reconstructed = snapshotRasterOperationBand(captured.reconstructed);
    validateRepresentationErrorBandMetadata(id, 'reference', reference);
    validateRepresentationErrorBandMetadata(id, 'reconstructed', reconstructed);
    const {tiles, global, status} = captureConstructionFields(captured.output, [
      'tiles',
      'global',
      'status'
    ]);
    const tileValues = captureConstructionFields(tiles, ['metrics', 'counts', 'diagnostics']);
    const globalValues = captureConstructionFields(global, ['metrics', 'counts', 'diagnostics']);
    const statusValues = captureRepresentationErrorStatus(id, status);

    super({
      id,
      inputs: {
        referenceValues: reference.storage.values,
        reconstructedValues: reconstructed.storage.values,
        ...(reference.validity !== undefined ? {referenceValidity: reference.validity} : {}),
        ...(reconstructed.validity !== undefined
          ? {reconstructedValidity: reconstructed.validity}
          : {}),
        parameters
      },
      outputs: {
        tileMetrics: {value: tileValues.metrics, format: 'float32x4', length: tileCount},
        tileCounts: {value: tileValues.counts, format: 'uint32x4', length: tileCount},
        tileDiagnostics: {value: tileValues.diagnostics, format: 'uint32x4', length: tileCount},
        globalMetrics: {value: globalValues.metrics, format: 'float32x4', length: 1},
        globalCounts: {value: globalValues.counts, format: 'uint32x4', length: 1},
        globalDiagnostics: {value: globalValues.diagnostics, format: 'uint32x4', length: 1},
        validity: {value: statusValues.validity, format: 'uint32', length: 1},
        complete: {value: statusValues.complete, format: 'uint32', length: 1},
        invalidCount: {value: statusValues.invalidCount, format: 'uint32', length: 1}
      },
      createContributor: getView =>
        new GPURepresentationErrorReport({
          id,
          grid,
          tileSize,
          parameters: getView('parameters', 'float32'),
          reference: resolveRasterOperationBand(reference, (port, format) =>
            getView(port === 'values' ? 'referenceValues' : 'referenceValidity', format)
          ),
          reconstructed: resolveRasterOperationBand(reconstructed, (port, format) =>
            getView(port === 'values' ? 'reconstructedValues' : 'reconstructedValidity', format)
          ),
          output: {
            tiles: {
              metrics: getView<'float32x4'>('tileMetrics'),
              counts: getView<'uint32x4'>('tileCounts'),
              diagnostics: getView<'uint32x4'>('tileDiagnostics')
            },
            global: {
              metrics: getView<'float32x4'>('globalMetrics'),
              counts: getView<'uint32x4'>('globalCounts'),
              diagnostics: getView<'uint32x4'>('globalDiagnostics')
            },
            status: {
              validity: getView<'uint32'>('validity'),
              complete: getView<'uint32'>('complete'),
              invalidCount: getView<'uint32'>('invalidCount')
            }
          }
        })
    });
  }
}
