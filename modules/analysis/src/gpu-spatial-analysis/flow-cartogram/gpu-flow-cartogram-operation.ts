// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {snapshotRasterGrid} from '../../raster-analysis/raster-band-utils';
import {FLOW_CARTOGRAM_ID, validateFlowCartogramGrid} from './flow-cartogram-parameters';
import {
  captureFlowCartogramStatus,
  GPUFlowCartogram,
  MAXIMUM_FLOW_CARTOGRAM_VERTEX_COUNT,
  resolveFlowCartogramEdgeSubdivisionCount,
  type GPUFlowCartogramProps,
  type GPUFlowCartogramStatus
} from './gpu-flow-cartogram';

export type GPUFlowCartogramOperationProps = Pick<
  GPUFlowCartogramProps,
  | 'id'
  | 'spatialContext'
  | 'grid'
  | 'maximumIterations'
  | 'maximumCorrections'
  | 'crossingCapacity'
  | 'edgeSubdivisionCount'
> & {
  vertexCount: number;
  featureCount: number;
  ringCount: number;
  positions: string;
  featureOffsets: string;
  polygonOffsets: string;
  ringOffsets: string;
  values: string;
  parameters: string;
  /** Optional float32 buffer band, named by graph values. */
  densityRaster?: {
    values: string;
    validity?: string;
    scale?: number;
    offset?: number;
    noDataValue?: number;
  };
  output: {
    positions: string;
    ringOffsets: string;
    displacement: string;
    sourceFeatureRows: string;
    maxAreaError: string;
    status: {[Field in keyof GPUFlowCartogramStatus]: string};
  };
};

/** Runs the cartogram as a vector operation in a published GPUGraph. */
export class GPUFlowCartogramOperation extends GPUContributorOperation {
  constructor(input: GPUFlowCartogramOperationProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'spatialContext',
      'grid',
      'maximumIterations',
      'maximumCorrections',
      'crossingCapacity',
      'edgeSubdivisionCount',
      'vertexCount',
      'featureCount',
      'ringCount',
      'positions',
      'featureOffsets',
      'polygonOffsets',
      'ringOffsets',
      'values',
      'parameters',
      'densityRaster',
      'output'
    ]);
    const props = {
      ...captured,
      grid: snapshotRasterGrid(captured.grid),
      spatialContext: captured.spatialContext
        ? snapshotConstructionSpatialContext(captured.spatialContext)
        : undefined
    };
    const id = props.id ?? FLOW_CARTOGRAM_ID;
    validateFlowCartogramGrid(id, props.grid);
    validateCapacity(id, 'vertexCount', props.vertexCount, 3, MAXIMUM_FLOW_CARTOGRAM_VERTEX_COUNT);
    validateCapacity(id, 'ringCount', props.ringCount, 1, Math.floor(props.vertexCount / 3));
    validateCapacity(id, 'featureCount', props.featureCount, 1, props.ringCount);
    const edgeSubdivisionCount = resolveFlowCartogramEdgeSubdivisionCount(
      id,
      props.edgeSubdivisionCount
    );
    const output = captureConstructionFields(props.output, [
      'positions',
      'ringOffsets',
      'displacement',
      'sourceFeatureRows',
      'maxAreaError',
      'status'
    ]);
    const status = captureFlowCartogramStatus(id, output.status);
    const band = props.densityRaster
      ? captureConstructionFields(props.densityRaster, [
          'values',
          'validity',
          'scale',
          'offset',
          'noDataValue'
        ])
      : undefined;
    super({
      id,
      inputs: {
        positions: props.positions,
        featureOffsets: props.featureOffsets,
        polygonOffsets: props.polygonOffsets,
        ringOffsets: props.ringOffsets,
        values: props.values,
        parameters: props.parameters,
        ...(band ? {densityValues: band.values} : {}),
        ...(band?.validity !== undefined ? {densityValidity: band.validity} : {})
      },
      outputs: {
        movedPositions: {
          value: output.positions,
          format: 'float32x2',
          length: props.vertexCount * edgeSubdivisionCount
        },
        movedRingOffsets: {
          value: output.ringOffsets,
          format: 'uint32',
          length: props.ringCount + 1
        },
        displacement: {
          value: output.displacement,
          format: 'float32x2',
          length: props.grid.width * props.grid.height
        },
        sourceFeatureRows: {
          value: output.sourceFeatureRows,
          format: 'uint32',
          length: props.featureCount
        },
        maxAreaError: {value: output.maxAreaError, format: 'float32', length: 1},
        validity: {value: status.validity, format: 'uint32', length: 1},
        iterationCount: {value: status.iterationCount, format: 'uint32', length: 1},
        converged: {value: status.converged, format: 'uint32', length: 1},
        iterationLimitReached: {value: status.iterationLimitReached, format: 'uint32', length: 1},
        candidateOverflow: {value: status.candidateOverflow, format: 'uint32', length: 1},
        approximation: {value: status.approximation, format: 'uint32', length: 1},
        unresolvedCount: {value: status.unresolvedCount, format: 'uint32', length: 1},
        crossingDetected: {value: status.crossingDetected, format: 'uint32', length: 1}
      },
      createContributor: getView =>
        new GPUFlowCartogram({
          id,
          spatialContext: props.spatialContext,
          grid: props.grid,
          maximumIterations: props.maximumIterations,
          maximumCorrections: props.maximumCorrections,
          crossingCapacity: props.crossingCapacity,
          edgeSubdivisionCount,
          positions: getView('positions', 'float32x2'),
          featureOffsets: getView('featureOffsets', 'uint32'),
          polygonOffsets: getView('polygonOffsets', 'uint32'),
          ringOffsets: getView('ringOffsets', 'uint32'),
          values: getView('values', 'float32'),
          parameters: getView('parameters', 'float32'),
          densityRaster: band
            ? {
                id: 'density',
                format: 'float32',
                storage: {kind: 'buffer', values: getView('densityValues', 'float32')},
                validity:
                  band.validity === undefined ? undefined : getView('densityValidity', 'uint32'),
                scale: band.scale,
                offset: band.offset,
                noDataValue: band.noDataValue
              }
            : undefined,
          output: {
            positions: getView<'float32x2'>('movedPositions'),
            ringOffsets: getView<'uint32'>('movedRingOffsets'),
            displacement: getView<'float32x2'>('displacement'),
            sourceFeatureRows: getView<'uint32'>('sourceFeatureRows'),
            maxAreaError: getView<'float32'>('maxAreaError'),
            status: {
              validity: getView<'uint32'>('validity'),
              iterationCount: getView<'uint32'>('iterationCount'),
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached'),
              candidateOverflow: getView<'uint32'>('candidateOverflow'),
              approximation: getView<'uint32'>('approximation'),
              unresolvedCount: getView<'uint32'>('unresolvedCount'),
              crossingDetected: getView<'uint32'>('crossingDetected')
            }
          }
        })
    });
  }
}
