// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationProps,
  type GPUContributorOperationViewGetter
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  BLOCK_COMPRESSED_STATISTICS_ID,
  GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_COUNT,
  GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_RADIUS,
  resolveBlockCompressedStatisticsGrid,
  resolveBlockCompressedStatisticsParameters
} from './block-compressed-statistics-parameters';
import {
  GPURasterBlockCompressedStatistics,
  type GPURasterBlockCompressedBilinearProps,
  type GPURasterBlockCompressedFocalProps,
  type GPURasterBlockCompressedZonalProps
} from './gpu-raster-block-compressed-statistics';

type NamedEvidence = {
  maximumError: string;
  validity: string;
  status?: {approximation?: string};
};

type NamedSummary = NamedEvidence & {
  minimum: string;
  maximum: string;
  mean: string;
  validCount: string;
};

/** Named graph values and one result per zonal membership range. */
export type GPURasterBlockCompressedZonalOperationProps = Omit<
  GPURasterBlockCompressedZonalProps,
  'compressed' | 'maximumError' | 'zoneOffsets' | 'cellIndices' | 'output'
> & {
  compressed: string;
  maximumError: string;
  zoneOffsets: string;
  cellIndices: string;
  zoneCount: number;
  output: NamedSummary;
};

/** Named graph values and one result per cell of the supplied grid. */
export type GPURasterBlockCompressedFocalOperationProps = Omit<
  GPURasterBlockCompressedFocalProps,
  'compressed' | 'maximumError' | 'output'
> & {
  compressed: string;
  maximumError: string;
  output: NamedSummary;
};

/** Named graph values and one result per query position. */
export type GPURasterBlockCompressedBilinearOperationProps = Omit<
  GPURasterBlockCompressedBilinearProps,
  'compressed' | 'maximumError' | 'positions' | 'parameters' | 'output'
> & {
  compressed: string;
  maximumError: string;
  positions: string;
  parameters?: string;
  pointCount: number;
  output: NamedEvidence & {values: string};
};

export type GPURasterBlockCompressedStatisticsOperationProps =
  | GPURasterBlockCompressedZonalOperationProps
  | GPURasterBlockCompressedFocalOperationProps
  | GPURasterBlockCompressedBilinearOperationProps;

/** Named-value form of {@link GPURasterBlockCompressedStatistics} for a luma.gl GPUGraph. */
export class GPURasterBlockCompressedStatisticsOperation extends GPUContributorOperation {
  constructor(props: GPURasterBlockCompressedStatisticsOperationProps) {
    super(getBlockCompressedStatisticsOperationProps(props));
  }
}

function getBlockCompressedStatisticsOperationProps(
  props: GPURasterBlockCompressedStatisticsOperationProps
): GPUContributorOperationProps {
  const common = captureConstructionFields(props, [
    'id',
    'grid',
    'compressed',
    'maximumError',
    'output'
  ]);
  const id = common.id ?? BLOCK_COMPRESSED_STATISTICS_ID;
  const mode = props.mode;
  validateRequirement(
    id,
    mode === 'zonal' || mode === 'focal' || mode === 'bilinear',
    'mode must be zonal, focal or bilinear'
  );
  const {grid, layout} = resolveBlockCompressedStatisticsGrid(id, common.grid);
  const inputs = {compressed: common.compressed, blockError: common.maximumError};
  const readCodec = (getView: GPUContributorOperationViewGetter) => ({
    id,
    grid,
    compressed: getView('compressed', 'uint32'),
    maximumError: getView('blockError', 'float32')
  });
  validateRequirement(
    id,
    common.output !== null && typeof common.output === 'object',
    'output must be a graph value name map'
  );
  const evidence = captureConstructionFields(common.output, ['maximumError', 'validity', 'status']);
  let approximation: string | undefined;
  if (evidence.status !== undefined) {
    validateRequirement(
      id,
      evidence.status !== null && typeof evidence.status === 'object',
      'output.status must be an approximation status map'
    );
    ({approximation} = captureWritableStatusFields(
      id,
      evidence.status,
      ['approximation'],
      'output.status',
      'resource-names'
    ));
  }
  const readEvidence = (getView: GPUContributorOperationViewGetter) => ({
    maximumError: getView('maximumError', 'float32'),
    validity: getView('validity', 'uint32'),
    status:
      approximation === undefined ? undefined : {approximation: getView('approximation', 'uint32')}
  });
  const evidencePorts = (length: number): GPUContributorOperationProps['outputs'] => ({
    maximumError: {value: evidence.maximumError, format: 'float32', length},
    validity: {value: evidence.validity, format: 'uint32', length},
    ...(approximation === undefined
      ? {}
      : {approximation: {value: approximation, format: 'uint32', length: 1}})
  });
  const maximumCount = GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_COUNT;

  if (mode === 'bilinear') {
    const {positions, pointCount, parameters, spatialContext} = captureConstructionFields(props, [
      'positions',
      'pointCount',
      'parameters',
      'spatialContext'
    ]);
    const {values} = captureConstructionFields(
      common.output as GPURasterBlockCompressedBilinearOperationProps['output'],
      ['values']
    );
    const context =
      spatialContext == null ? undefined : snapshotConstructionSpatialContext(spatialContext);
    validateCapacity(id, 'pointCount', pointCount, 1, maximumCount);
    resolveBlockCompressedStatisticsParameters(id, grid, context);
    return {
      id,
      inputs: {...inputs, positions, ...(parameters === undefined ? {} : {parameters})},
      outputs: {
        ...evidencePorts(pointCount),
        values: {value: values, format: 'float32', length: pointCount}
      },
      createContributor: getView => {
        const positionView = getView('positions', 'float32x2');
        validateViewLength(id, 'positions', positionView, pointCount);
        return new GPURasterBlockCompressedStatistics({
          ...readCodec(getView),
          mode,
          spatialContext: context,
          positions: positionView,
          parameters: parameters === undefined ? undefined : getView('parameters', 'float32'),
          output: {...readEvidence(getView), values: getView('values', 'float32')}
        });
      }
    };
  }

  const summary = captureConstructionFields(common.output as NamedSummary, [
    'minimum',
    'maximum',
    'mean',
    'validCount'
  ]);
  const summaryPorts = (length: number): GPUContributorOperationProps['outputs'] => ({
    ...evidencePorts(length),
    minimum: {value: summary.minimum, format: 'float32', length},
    maximum: {value: summary.maximum, format: 'float32', length},
    mean: {value: summary.mean, format: 'float32', length},
    validCount: {value: summary.validCount, format: 'uint32', length}
  });
  const readSummary = (getView: GPUContributorOperationViewGetter) => ({
    ...readEvidence(getView),
    minimum: getView('minimum', 'float32'),
    maximum: getView('maximum', 'float32'),
    mean: getView('mean', 'float32'),
    validCount: getView('validCount', 'uint32')
  });
  if (mode === 'focal') {
    const {radius} = captureConstructionFields(props, ['radius']);
    validateCapacity(
      id,
      'radius',
      radius,
      0,
      GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_RADIUS
    );
    return {
      id,
      inputs,
      outputs: summaryPorts(layout.cellCount),
      createContributor: getView =>
        new GPURasterBlockCompressedStatistics({
          ...readCodec(getView),
          mode,
          radius,
          output: readSummary(getView)
        })
    };
  }
  const {zoneOffsets, cellIndices, zoneCount} = captureConstructionFields(props, [
    'zoneOffsets',
    'cellIndices',
    'zoneCount'
  ]);
  validateCapacity(id, 'zoneCount', zoneCount, 1, maximumCount);
  return {
    id,
    inputs: {...inputs, zoneOffsets, cellIndices},
    outputs: summaryPorts(zoneCount),
    createContributor: getView => {
      const offsetView = getView('zoneOffsets', 'uint32');
      validateViewLength(id, 'zoneOffsets', offsetView, zoneCount + 1);
      return new GPURasterBlockCompressedStatistics({
        ...readCodec(getView),
        mode,
        zoneOffsets: offsetView,
        cellIndices: getView('cellIndices', 'uint32'),
        output: readSummary(getView)
      });
    }
  };
}
