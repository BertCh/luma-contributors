// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationViewGetter
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  CROSS_VIEW_POINT_QUERY_ID,
  CROSS_VIEW_STATUS_FIELDS,
  MAXIMUM_CROSS_VIEW_QUERY_COUNT
} from './cross-view-point-query-parameters';
import {
  captureCrossViewGrid,
  GPUCrossViewPointQuery,
  type GPUCrossViewPointQueryProps,
  validateCrossViewLinePort,
  validateCrossViewProvenancePort
} from './gpu-cross-view-point-query';

type DepthPorts = {values: string; validity?: string};

/** Logical GPUGraph value names for the packed cross-view query contributor. */
export type CrossViewPointQueryOperationProps = Pick<
  GPUCrossViewPointQueryProps,
  'id' | 'firstGrid' | 'secondGrid' | 'spatialContext'
> & {
  queryCount: number;
  queryPixels: string;
  firstDepth: DepthPorts;
  secondDepth?: DepthPorts;
  secondDepthPropagatedFraction?: string;
  viewAToViewB: string;
  viewAToViewBValidity?: string;
  parameters: string;
  output: {
    pixels: string;
    rowStatus: string;
    epipolarLines?: string;
    status: {complete: string; approximation: string};
  };
};

/** Cross-view queries as a command operation in a published GPUGraph. */
export class GPUCrossViewPointQueryOperation extends GPUContributorOperation {
  constructor(props: CrossViewPointQueryOperationProps) {
    validateRequirement(
      CROSS_VIEW_POINT_QUERY_ID,
      typeof props === 'object' && props !== null,
      'props must be an object'
    );
    const fields = captureConstructionFields(props, [
      'id',
      'firstGrid',
      'secondGrid',
      'spatialContext',
      'queryCount',
      'queryPixels',
      'firstDepth',
      'secondDepth',
      'secondDepthPropagatedFraction',
      'viewAToViewB',
      'viewAToViewBValidity',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? CROSS_VIEW_POINT_QUERY_ID;
    const firstGrid = captureCrossViewGrid(id, 'firstGrid', fields.firstGrid);
    const secondGrid = captureCrossViewGrid(id, 'secondGrid', fields.secondGrid);
    validateRequirement(
      id,
      fields.spatialContext === undefined ||
        (typeof fields.spatialContext === 'object' && fields.spatialContext !== null),
      'spatialContext must be an object when provided'
    );
    const spatialContext =
      fields.spatialContext && snapshotConstructionSpatialContext(fields.spatialContext);
    const {queryCount, queryPixels, viewAToViewB, viewAToViewBValidity, parameters} = fields;
    validateCapacity(id, 'queryCount', queryCount, 1, MAXIMUM_CROSS_VIEW_QUERY_COUNT);
    validateRequirement(
      id,
      typeof fields.firstDepth === 'object' && fields.firstDepth !== null,
      'firstDepth must supply a values name in an object'
    );
    validateRequirement(
      id,
      fields.secondDepth === undefined ||
        (typeof fields.secondDepth === 'object' && fields.secondDepth !== null),
      'secondDepth must supply a values name in an object when provided'
    );
    const firstDepth = captureConstructionFields(fields.firstDepth, ['values', 'validity']);
    const secondDepth =
      fields.secondDepth === undefined
        ? undefined
        : captureConstructionFields(fields.secondDepth, ['values', 'validity']);
    const {secondDepthPropagatedFraction} = fields;
    validateCrossViewProvenancePort(
      id,
      secondDepthPropagatedFraction !== undefined,
      secondDepth?.validity !== undefined
    );

    validateRequirement(
      id,
      typeof fields.output === 'object' && fields.output !== null,
      'output must supply pixels, rowStatus and status names in an object'
    );
    const output = captureConstructionFields(fields.output, [
      'pixels',
      'rowStatus',
      'epipolarLines',
      'status'
    ]);
    validateCrossViewLinePort(id, secondDepth !== undefined, output.epipolarLines !== undefined);
    validateRequirement(
      id,
      typeof output.status === 'object' && output.status !== null,
      'output.status must supply complete and approximation names in an object'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      CROSS_VIEW_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );

    super({
      id,
      inputs: {
        queryPixels,
        parameters,
        viewAToViewB,
        firstDepthValues: firstDepth.values,
        ...(firstDepth.validity === undefined ? {} : {firstDepthValidity: firstDepth.validity}),
        ...(secondDepth === undefined ? {} : {secondDepthValues: secondDepth.values}),
        ...(secondDepth?.validity === undefined ? {} : {secondDepthValidity: secondDepth.validity}),
        ...(secondDepthPropagatedFraction === undefined ? {} : {secondDepthPropagatedFraction}),
        ...(viewAToViewBValidity === undefined ? {} : {viewAToViewBValidity})
      },
      outputs: {
        pixels: {value: output.pixels, format: 'float32x2', length: queryCount},
        rowStatus: {value: output.rowStatus, format: 'uint32', length: queryCount},
        ...(output.epipolarLines === undefined
          ? {}
          : {
              epipolarLines: {value: output.epipolarLines, format: 'float32x3', length: queryCount}
            }),
        complete: {value: status.complete, format: 'uint32', length: 1},
        approximation: {value: status.approximation, format: 'uint32', length: 1}
      },
      createContributor: getView => {
        const queries = getView('queryPixels', 'float32x2');
        validateRequirement(
          id,
          queries.length === queryCount,
          `queryPixels must have ${queryCount} rows`
        );
        return new GPUCrossViewPointQuery({
          id,
          firstGrid,
          secondGrid,
          spatialContext,
          queryPixels: queries,
          parameters: getView('parameters', 'float32'),
          viewAToViewB: getView('viewAToViewB', 'float32'),
          viewAToViewBValidity:
            viewAToViewBValidity === undefined
              ? undefined
              : getView('viewAToViewBValidity', 'uint32'),
          firstDepth: bindDepth(getView, 'firstDepth', firstDepth.validity !== undefined),
          secondDepth:
            secondDepth === undefined
              ? undefined
              : bindDepth(getView, 'secondDepth', secondDepth.validity !== undefined),
          secondDepthPropagatedFraction:
            secondDepthPropagatedFraction === undefined
              ? undefined
              : getView('secondDepthPropagatedFraction', 'float32'),
          output: {
            pixels: getView<'float32x2'>('pixels'),
            rowStatus: getView<'uint32'>('rowStatus'),
            epipolarLines:
              output.epipolarLines === undefined
                ? undefined
                : getView<'float32x3'>('epipolarLines'),
            status: {
              complete: getView<'uint32'>('complete'),
              approximation: getView<'uint32'>('approximation')
            }
          }
        });
      }
    });
  }
}

function bindDepth(
  getView: GPUContributorOperationViewGetter,
  side: 'firstDepth' | 'secondDepth',
  hasValidity: boolean
): GPURasterBufferBand<'float32'> {
  return {
    id: side,
    format: 'float32',
    storage: {kind: 'buffer', values: getView(`${side}Values`, 'float32')},
    validity: hasValidity ? getView(`${side}Validity`, 'uint32') : undefined
  };
}
