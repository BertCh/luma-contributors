// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';

/** Raster depth values already in their evaluation units. Missing rows use band validity. */
export type GPUPerceptionDepthBand = GPURasterBufferBand<'float32'>;

export type GPUPerceptionDepthAlignment = 'none' | 'median' | 'least-squares';

export type GPUPerceptionNormalRows = {
  /** Packed oriented normals in the same basis, one vector per aligned sample. */
  values: GraphDataView<'float32x3'>;
  validity?: GraphDataView<'uint32'>;
};

export type GPUPerceptionPointCoordinateConvention = 'pixel-centre' | 'pixel-edge';

/** Resident compact point predictions, structurally compatible with a pointing producer's views. */
export type GPUPerceptionCompactPointRows = {
  /** Packed [x, y, xNormalized, yNormalized]. Only x and y are read. */
  points: GraphDataView<'float32x4'>;
  /** Live rows with unavailable confidence rank after finite scores, in input row order. */
  confidence: GraphDataView<'float32'>;
  /** Convention of x and y, which must be declared at the producer boundary. */
  coordinateConvention: GPUPerceptionPointCoordinateConvention;
  /** Only rows in the live prefix are read. Supplied loss flags inform the output certificate. */
  status: Required<Pick<GPUBoundedResultStatusPort, 'count'>> &
    Partial<
      Pick<
        GPUBoundedResultStatusPort,
        'complete' | 'requiredCount' | 'overflow' | 'candidateOverflow' | 'invalidCount'
      >
    >;
};

export type GPUPerceptionBoxRows = {
  /** Center x, y, z and right-handed yaw in radians, about the common +z gravity axis. */
  centerYaw: GraphDataView<'float32x4'>;
  /**
   * Positive full extent along local x, local y and +z.
   * Horizontal aspect ratio must not exceed MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO.
   */
  size: GraphDataView<'float32x3'>;
  /** Optional scene IDs, supplied on both sides. 0xffffffff denotes an absent row. */
  sceneIds?: GraphDataView<'uint32'>;
};

type DenseOutput = {
  metrics: GraphDataView<'float32x4'>;
  /** One row, exact number of samples included in the score. */
  validCount: GraphDataView<'uint32'>;
  /** One row. Nonzero when the summary is defined and finite. */
  validity: GraphDataView<'uint32'>;
};

type DepthOutput = DenseOutput & {
  /** One row: AbsRel, RMSE in reference units, fraction with ratio < 1.25, applied scale. */
  metrics: GraphDataView<'float32x4'>;
};

type NormalOutput = DenseOutput & {
  /** One row: mean angle in degrees, fractions strictly under 11.25, 22.5 and 30 degrees. */
  metrics: GraphDataView<'float32x4'>;
};

type MaskOutput = {
  /** One IoU per instance. A known empty union scores 1. A wholly unknown instance publishes NaN. */
  iou: GraphDataView<'float32'>;
};

type PointOutput = {
  /** One row: precision, recall and F1. Both-empty queries score 1 for all three. */
  metrics: GraphDataView<'float32x3'>;
  /** One row: matched, unmatched predictions, unmatched references. */
  pairCounts: GraphDataView<'uint32x3'>;
};

type CompactPointOutput = PointOutput & {
  status: {
    /** One only if the supplied producer certificate is valid and no input loss was reported. */
    complete: GraphDataView<'uint32'>;
  };
};

type PointProps = {
  metric: 'points';
  /** One instance-major uint32 plane per annotated object, in row-major order. */
  reference: GraphDataView<'uint32'>;
  width: number;
  height: number;
} & (
  | {
      /** Packed [column, row, score] in integer-centre coordinates by default. */
      prediction: GraphDataView<'float32x3'>;
      /** Declare edge-origin XY when supplying converted external data. */
      coordinateConvention?: GPUPerceptionPointCoordinateConvention;
      compactPrediction?: never;
      output: PointOutput;
    }
  | {
      prediction?: never;
      coordinateConvention?: never;
      compactPrediction: GPUPerceptionCompactPointRows;
      output: CompactPointOutput;
    }
);

type BoxOutput = {
  /**
   * Prediction-major matrix, one column per reference. Invalid or out-of-range boxes and absent IDs yield NaN.
   * Pairs across different scenes yield zero.
   */
  iou: GraphDataView<'float32'>;
  /** If averagePrecision is requested, one score per threshold. No usable references yields NaN. */
  averagePrecision?: GraphDataView<'float32'>;
};

export type GPUPerceptionMetricsOutput =
  | DepthOutput
  | NormalOutput
  | MaskOutput
  | PointOutput
  | CompactPointOutput
  | BoxOutput;

/** Choose one metric family per graph contributor. All views are packed and caller-owned. */
export type GPUPerceptionMetricsProps = {id?: string} & (
  | {
      metric: 'depth';
      prediction: GPUPerceptionDepthBand;
      reference: GPUPerceptionDepthBand;
      alignment?: GPUPerceptionDepthAlignment;
      output: DepthOutput;
    }
  | {
      metric: 'normals';
      prediction: GPUPerceptionNormalRows;
      reference: GPUPerceptionNormalRows;
      /** Optional row-aligned evaluation mask. Zero excludes the row regardless of availability. */
      mask?: GraphDataView<'uint32'>;
      /** Penalize unavailable predictions with 180° (default), or exclude them from paired-only scores. */
      missingPrediction?: 'penalize' | 'exclude';
      output: NormalOutput;
    }
  | {
      metric: 'masks';
      /** Optional cell-aligned comparison mask. Zero omits an unknown reference cell. */
      mask?: GraphDataView<'uint32'>;
      /** Number of row-major cells per instance. */
      cellCount: number;
      /** Instance-major uint32 mask stacks, nonzero denotes foreground. */
      prediction: GraphDataView<'uint32'>;
      reference: GraphDataView<'uint32'>;
      output: MaskOutput;
    }
  | PointProps
  | {
      metric: 'boxes';
      prediction: GPUPerceptionBoxRows;
      reference: GPUPerceptionBoxRows;
      spatialContext?: GPUSpatialContext;
      /** Paired AP inputs; supply with output.averagePrecision. Single class across all scenes. */
      averagePrecision?: {
        scores: GraphDataView<'float32'>;
        /** One positive IoU threshold in [2^-126, 1] per result row. */
        thresholds: GraphDataView<'float32'>;
      };
      output: BoxOutput;
    }
);

export type PerceptionMetricProps<Metric extends GPUPerceptionMetricsProps['metric']> = Extract<
  GPUPerceptionMetricsProps,
  {metric: Metric}
>;
