// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {resolveGPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createDenseMetricNodes, createMaskMetricNodes} from './perception-dense-nodes';
import {createBoxMetricNodes, createPointMetricNodes} from './perception-sparse-nodes';
import {
  MAXIMUM_PERCEPTION_METRIC_INSTANCES,
  MAXIMUM_PERCEPTION_METRIC_ROWS,
  MAXIMUM_PERCEPTION_METRIC_THRESHOLDS,
  MAXIMUM_PERCEPTION_POINT_PREDICTIONS
} from './perception-metrics-parameters';
import type {GPUPerceptionBoxRows, GPUPerceptionMetricsProps} from './perception-metrics-types';

const POINT_INPUT_LOSS_FIELDS = [
  'complete',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'invalidCount'
] as const;

type MetricFormat = 'uint32' | 'uint32x3' | 'float32' | 'float32x3' | 'float32x4';

/**
 * Evaluates aligned perception outputs in a command graph. Points and AP3D use reference-tier
 * bounded exhaustive candidates and serial greedy assignment; depth, normals and masks use
 * published parallel reductions and sorting. All summaries stay GPU-resident.
 *
 * Compile-time: metric, view shapes, optional port presence, image shape, spatial context,
 * depth alignment and missing-normal policy. Per-frame: contents of all views, including masks
 * and thresholds.
 * Depth and normal rows must be registered by the caller. Box coordinates are planar, in a
 * common linear Cartesian frame with +z up. Point coordinates use the supplied image grid.
 */
export class GPUPerceptionMetrics implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUPerceptionMetricsProps;
  private readonly views: Record<string, GraphDataView | undefined>;
  private readonly maximumScratchByteLength: number;

  constructor(props: GPUPerceptionMetricsProps) {
    this.id = props.id ?? 'perception-metrics';
    const id = this.id;
    const inputs: Record<string, GraphDataView | undefined> = {};
    const outputs: Record<string, GraphDataView | undefined> = {};

    function check<Format extends MetricFormat>(
      views: Record<string, GraphDataView | undefined>,
      name: string,
      view: GraphDataView<Format> | undefined,
      format: Format,
      length?: number
    ): GraphDataView<Format> {
      validateRequirement(
        id,
        view !== undefined && view !== null,
        `${name} must be a packed ${format} view`
      );
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      if (length !== undefined) {
        validateViewLength(id, name, view, length);
      }
      views[name] = view;
      return view;
    }

    const read = <Format extends MetricFormat>(
      name: string,
      view: GraphDataView<Format> | undefined,
      format: Format,
      length?: number
    ) => check(inputs, name, view, format, length);
    const write = <Format extends MetricFormat>(
      name: string,
      view: GraphDataView<Format> | undefined,
      format: Format,
      length: number
    ) => check(outputs, `output.${name}`, view, format, length);
    function validateOutput(output: unknown): void {
      validateRequirement(
        id,
        typeof output === 'object' && output !== null,
        'output must supply caller-owned packed views'
      );
    }
    let scratchRows = 0;

    switch (props.metric) {
      case 'depth':
      case 'normals': {
        const destination = props.output;
        validateOutput(destination);
        const output = {
          metrics: write('metrics', destination.metrics, 'float32x4', 1),
          validCount: write('validCount', destination.validCount, 'uint32', 1),
          validity: write('validity', destination.validity, 'uint32', 1)
        };
        if (props.metric === 'depth') {
          const {
            prediction: predictionBand,
            reference: referenceBand,
            alignment: requestedAlignment
          } = captureConstructionFields(props, ['prediction', 'reference', 'alignment'] as const);
          const alignment = requestedAlignment ?? 'none';
          validateRequirement(
            id,
            alignment === 'none' || alignment === 'median' || alignment === 'least-squares',
            'alignment must be none, median or least-squares'
          );
          const readBand = (name: 'prediction' | 'reference', length?: number) => {
            const band = name === 'prediction' ? predictionBand : referenceBand;
            const storage = band?.storage;
            const validityView = band?.validity;
            validateRequirement(
              id,
              band?.format === 'float32' && storage?.kind === 'buffer',
              `${name} must be a float32 buffer band`
            );
            validateRequirement(
              id,
              (band.scale === undefined || band.scale === 1) &&
                (band.offset === undefined || band.offset === 0) &&
                band.noDataValue === undefined,
              `${name} must have identity calibration and express no-data through validity`
            );
            const values = read(`${name}.storage.values`, storage.values, 'float32', length);
            const validity =
              validityView === undefined
                ? undefined
                : read(`${name}.validity`, validityView, 'uint32', values.length);
            return {
              id: band.id,
              format: 'float32' as const,
              storage: {kind: 'buffer' as const, values},
              validity
            };
          };
          const prediction = readBand('prediction');
          scratchRows = prediction.storage.values.length;
          validateCapacity(
            id,
            'prediction.storage.values.length',
            scratchRows,
            1,
            MAXIMUM_PERCEPTION_METRIC_ROWS
          );
          const reference = readBand('reference', scratchRows);
          this.props = {id, metric: 'depth', prediction, reference, alignment, output};
          // Allow 256 commands for the single 32-bit radix sort, plus up to 64
          // commands for the scalar reduction levels and metric passes.
          this.estimatedCommandNodeCount = alignment === 'median' ? 320 : 64;
        } else {
          const {
            prediction: predictionNormals,
            reference: referenceNormals,
            mask: maskView,
            missingPrediction = 'penalize'
          } = captureConstructionFields(props, [
            'prediction',
            'reference',
            'mask',
            'missingPrediction'
          ] as const);
          validateRequirement(
            id,
            missingPrediction === 'penalize' || missingPrediction === 'exclude',
            'missingPrediction must be penalize or exclude'
          );
          const readNormals = (name: 'prediction' | 'reference', length?: number) => {
            const rows = name === 'prediction' ? predictionNormals : referenceNormals;
            const values = read(`${name}.values`, rows?.values, 'float32x3', length);
            const validityView = rows.validity;
            const validity =
              validityView === undefined
                ? undefined
                : read(`${name}.validity`, validityView, 'uint32', values.length);
            return {values, validity};
          };
          const prediction = readNormals('prediction');
          scratchRows = prediction.values.length;
          validateCapacity(
            id,
            'prediction.values.length',
            scratchRows,
            1,
            MAXIMUM_PERCEPTION_METRIC_ROWS
          );
          const reference = readNormals('reference', scratchRows);
          const mask =
            maskView === undefined ? undefined : read('mask', maskView, 'uint32', scratchRows);
          this.props = {
            id,
            metric: 'normals',
            prediction,
            reference,
            mask,
            missingPrediction,
            output
          };
          this.estimatedCommandNodeCount = 24;
        }
        break;
      }
      case 'masks': {
        const destination = props.output;
        validateOutput(destination);
        const {cellCount} = captureConstructionFields(props, ['cellCount'] as const);
        validateCapacity(id, 'cellCount', cellCount, 1, MAXIMUM_PERCEPTION_METRIC_ROWS);
        const prediction = read('prediction', props.prediction, 'uint32');
        const instanceCount = prediction.length / cellCount;
        validateCapacity(
          id,
          'prediction.length / cellCount',
          instanceCount,
          1,
          MAXIMUM_PERCEPTION_METRIC_INSTANCES
        );
        validateCapacity(
          id,
          'prediction.length',
          prediction.length,
          1,
          MAXIMUM_PERCEPTION_METRIC_ROWS
        );
        const reference = read('reference', props.reference, 'uint32', prediction.length);
        const output = {iou: write('iou', destination.iou, 'float32', instanceCount)};
        const mask =
          props.mask === undefined
            ? undefined
            : read('mask', props.mask, 'uint32', prediction.length);
        this.props = {id, metric: 'masks', cellCount, prediction, reference, mask, output};
        scratchRows = Math.max(prediction.length, instanceCount + 1);
        this.estimatedCommandNodeCount = mask ? 6 : 5;
        break;
      }
      case 'points': {
        const destination = props.output;
        validateOutput(destination);
        const {width, height} = captureConstructionFields(props, ['width', 'height'] as const);
        validateCapacity(id, 'width', width, 1, MAXIMUM_PERCEPTION_METRIC_ROWS);
        validateCapacity(id, 'height', height, 1, MAXIMUM_PERCEPTION_METRIC_ROWS);
        validateCapacity(id, 'width * height', width * height, 1, MAXIMUM_PERCEPTION_METRIC_ROWS);
        const reference = read('reference', props.reference, 'uint32');
        const instanceCount = reference.length / (width * height);
        validateCapacity(
          id,
          'reference.length / (width * height)',
          instanceCount,
          0,
          MAXIMUM_PERCEPTION_METRIC_INSTANCES
        );
        validateCapacity(
          id,
          'reference.length',
          reference.length,
          0,
          MAXIMUM_PERCEPTION_METRIC_ROWS
        );
        const output = {
          metrics: write('metrics', destination.metrics, 'float32x3', 1),
          pairCounts: write('pairCounts', destination.pairCounts, 'uint32x3', 1)
        };
        let predictionCapacity: number;
        if (props.compactPrediction !== undefined) {
          validateRequirement(
            id,
            props.prediction === undefined,
            'prediction and compactPrediction are mutually exclusive'
          );
          validateRequirement(
            id,
            typeof props.compactPrediction === 'object' && props.compactPrediction !== null,
            'compactPrediction must supply points, confidence, coordinateConvention and status'
          );
          const {points, confidence, coordinateConvention, status} = captureConstructionFields(
            props.compactPrediction,
            ['points', 'confidence', 'coordinateConvention', 'status'] as const
          );
          validateRequirement(
            id,
            coordinateConvention === 'pixel-centre' || coordinateConvention === 'pixel-edge',
            'compactPrediction.coordinateConvention must be pixel-centre or pixel-edge'
          );
          const pointRows = read('compactPrediction.points', points, 'float32x4');
          predictionCapacity = pointRows.length;
          validateCapacity(
            id,
            'compactPrediction.points.length',
            predictionCapacity,
            0,
            MAXIMUM_PERCEPTION_POINT_PREDICTIONS
          );
          validateRequirement(
            id,
            typeof status === 'object' && status !== null,
            'compactPrediction.status must supply a packed uint32 count'
          );
          const inputStatus = {
            count: read('compactPrediction.status.count', status.count, 'uint32', 1)
          };
          const lossStatus = Object.fromEntries(
            POINT_INPUT_LOSS_FIELDS.map(name => {
              const view = status[name];
              return [
                name,
                view === undefined
                  ? undefined
                  : read(`compactPrediction.status.${name}`, view, 'uint32', 1)
              ] as const;
            })
          );
          const outputStatus = props.output.status;
          validateRequirement(
            id,
            typeof outputStatus === 'object' && outputStatus !== null,
            'output.status must supply complete for compactPrediction'
          );
          validateStatusFields(
            id,
            outputStatus,
            ['complete'],
            name => `output.status.${String(name)} is unsupported; expected complete`
          );
          this.props = {
            id,
            metric: 'points',
            width,
            height,
            reference,
            compactPrediction: {
              points: pointRows,
              confidence: read(
                'compactPrediction.confidence',
                confidence,
                'float32',
                predictionCapacity
              ),
              coordinateConvention,
              status: {...inputStatus, ...lossStatus}
            },
            output: {
              ...output,
              status: {complete: write('status.complete', outputStatus.complete, 'uint32', 1)}
            }
          };
        } else {
          const prediction = read('prediction', props.prediction, 'float32x3');
          predictionCapacity = prediction.length;
          validateCapacity(
            id,
            'prediction.length',
            predictionCapacity,
            0,
            MAXIMUM_PERCEPTION_POINT_PREDICTIONS
          );
          const coordinateConvention = props.coordinateConvention ?? 'pixel-centre';
          validateRequirement(
            id,
            coordinateConvention === 'pixel-centre' || coordinateConvention === 'pixel-edge',
            'coordinateConvention must be pixel-centre or pixel-edge'
          );
          this.props = {
            id,
            metric: 'points',
            width,
            height,
            prediction,
            reference,
            coordinateConvention,
            output
          };
        }
        // A 512-lane bitonic network needs 45 stages plus its index initialize/gather nodes.
        // Allow four additional nodes for membership, score keys, summary and completeness.
        this.estimatedCommandNodeCount = predictionCapacity > 256 ? 51 : 5;
        scratchRows = Math.max(
          1,
          predictionCapacity * instanceCount,
          predictionCapacity > 256 ? 512 : predictionCapacity
        );
        break;
      }
      case 'boxes': {
        const destination = props.output;
        validateOutput(destination);
        const spatialContext = resolveGPUSpatialContext(
          `${id} spatialContext`,
          props.spatialContext,
          {
            coordinateSpaces: ['planar'],
            metrics: ['native'],
            measure: 'distance'
          }
        );
        const readBoxes = (name: 'prediction' | 'reference'): GPUPerceptionBoxRows => {
          const rows = props[name];
          const centerYaw = read(`${name}.centerYaw`, rows?.centerYaw, 'float32x4');
          validateCapacity(
            id,
            `${name}.centerYaw.length`,
            centerYaw.length,
            0,
            MAXIMUM_PERCEPTION_METRIC_INSTANCES
          );
          const size = read(`${name}.size`, rows.size, 'float32x3', centerYaw.length);
          const sceneIdsView = rows.sceneIds;
          const sceneIds =
            sceneIdsView === undefined
              ? undefined
              : read(`${name}.sceneIds`, sceneIdsView, 'uint32', centerYaw.length);
          return {centerYaw, size, sceneIds};
        };
        const prediction = readBoxes('prediction');
        const reference = readBoxes('reference');
        validateRequirement(
          id,
          Boolean(prediction.sceneIds) === Boolean(reference.sceneIds),
          'prediction.sceneIds and reference.sceneIds must be supplied together'
        );
        const pairCount = prediction.centerYaw.length * reference.centerYaw.length;
        const iou = write('iou', destination.iou, 'float32', pairCount);
        const requested = props.averagePrecision;
        const averagePrecisionView = destination.averagePrecision;
        validateRequirement(
          id,
          Boolean(requested) === (averagePrecisionView !== undefined),
          'averagePrecision and output.averagePrecision must be supplied together'
        );
        const averagePrecision = requested && {
          scores: read(
            'averagePrecision.scores',
            requested.scores,
            'float32',
            prediction.centerYaw.length
          ),
          thresholds: read('averagePrecision.thresholds', requested.thresholds, 'float32')
        };
        if (averagePrecision) {
          validateCapacity(
            id,
            'averagePrecision.thresholds.length',
            averagePrecision.thresholds.length,
            1,
            MAXIMUM_PERCEPTION_METRIC_THRESHOLDS
          );
        }
        const output = {
          iou,
          averagePrecision:
            averagePrecision && averagePrecisionView
              ? write(
                  'averagePrecision',
                  averagePrecisionView,
                  'float32',
                  averagePrecision.thresholds.length
                )
              : undefined
        };
        validateWritableBuffersDisjointFromReadOnly(
          id,
          {'output.averagePrecision': output.averagePrecision},
          {'output.iou': iou}
        );
        this.props = {
          id,
          metric: 'boxes',
          prediction,
          reference,
          spatialContext,
          averagePrecision,
          output
        };
        this.estimatedCommandNodeCount = averagePrecision ? 8 : 1;
        scratchRows = Math.max(1, pairCount, reference.centerYaw.length);
        break;
      }
      default:
        throw new Error(`${id} metric must be depth, normals, masks, points or boxes`);
    }

    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    this.views = {...inputs, ...outputs};
    this.maximumScratchByteLength = Math.max(16, scratchRows * 4);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.views));
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'metric scratch',
      this.maximumScratchByteLength,
      'reduce the input row or pair count'
    );
    // Zero-row sparse ports are never bound. Check every nonempty port before any scratch
    // allocation, including outputs which the graph binds only in the last dispatch.
    validateGraphChunkBindingRanges(
      graph,
      this.id,
      Object.fromEntries(Object.entries(this.views).filter(([, view]) => view && view.length > 0))
    );
    const props = this.props;
    switch (props.metric) {
      case 'depth':
      case 'normals':
        return createDenseMetricNodes(graph, this.id, props);
      case 'masks':
        return createMaskMetricNodes(graph, this.id, props);
      case 'points':
        return createPointMetricNodes(graph, this.id, props);
      case 'boxes':
        return createBoxMetricNodes(graph, this.id, props);
    }
  }
}
