// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUCompletenessStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createProbabilisticGeometryNodes} from './probabilistic-geometry-nodes';
import {
  DEFAULT_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT,
  MAXIMUM_PROBABILISTIC_GEOMETRY_COPIED_ROWS,
  MAXIMUM_PROBABILISTIC_GEOMETRY_COVARIANCE_FACTORS,
  MAXIMUM_PROBABILISTIC_GEOMETRY_DRAW_COUNT,
  MAXIMUM_PROBABILISTIC_GEOMETRY_PAIR_COUNT,
  MAXIMUM_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT,
  PROBABILISTIC_GEOMETRY_ID,
  PROBABILISTIC_GEOMETRY_PARAMETER_LENGTH
} from './probabilistic-geometry-parameters';

const OPERATION = 'GPUProbabilisticGeometry';

const POLYGON_FIELDS = ['geometryOffsets', 'polygonOffsets', 'ringOffsets', 'positions'] as const;
const STATUS_FIELDS = ['approximation', 'unresolvedCount'] as const;
// The published planar predicates bind positions as arrays of vec2f.
const UPSTREAM_POINT_ALIGNMENT = 2 * Float32Array.BYTES_PER_ELEMENT;

// GPUReduction currently emits up to three levels at the pair cap plus a final copy.
const STATUS_REDUCTION_COMMAND_ALLOWANCE = 4;
// One validation pass, up to four reduction passes, mask, two expansions and classification.
const POLYGON_OPERAND_COMMAND_ALLOWANCE = 9;
// Covariance normals, pair metadata, boundary certification and one additional reduction.
const VERTEX_UNCERTAINTY_COMMAND_ALLOWANCE = 4;
// Area calculation, row publication, valid-row reduction and batch status.
const AREA_VARIANCE_COMMAND_ALLOWANCE = 3 + STATUS_REDUCTION_COMMAND_ALLOWANCE;

/** Polygon or multipolygon per point row, in the upstream pairwise point-in-polygon layout. */
export type GPUProbabilisticGeometryPolygon = {
  /** Pair-to-polygon offsets, one per pair plus a terminal entry. An empty span is allowed. */
  geometryOffsets: GraphDataView<'uint32'>;
  /** Polygon-to-ring offsets with a terminal entry. Rings within a polygon use even/odd fill. */
  polygonOffsets: GraphDataView<'uint32'>;
  /** Ring-to-vertex offsets with a terminal entry. Rings close implicitly. */
  ringOffsets: GraphDataView<'uint32'>;
  /** Packed polygon vertices in the same planar coordinates as points. */
  positions: GraphDataView<'float32x2'>;
  /** Compact by default. Resident capacity uses only the reachable prefix at each offsets level. */
  storage?: 'compact' | 'resident-capacity';
  /** An optional input completeness certificate. Zero makes the operand unresolved. */
  status?: GPUCompletenessStatusPort;
};

/** Gaussian errors for the flattened polygon vertex coordinates. */
export type GPUProbabilisticGeometryVertexUncertainty =
  | {
      /** Each vertex coordinate uses an independent normal variate. */
      kind: 'independent';
      /** Packed [sigmaX, sigmaY] per position. Zero fixes that coordinate. */
      standardDeviation: GraphDataView<'float32x2'>;
    }
  | {
      /** Supplies a square root of the joint covariance, including cross-vertex terms. */
      kind: 'covariance-factor';
      /** Number of columns of the square root, from 1 to 16. */
      factorCount: number;
      /**
       * Packed [x loading, y loading] at row vertex * factorCount + factor.
       * A draw multiplies this factor by one normal vector shared across the flattened positions.
       * Thus the joint covariance is L Lᵀ for L with rows [vertex0.x, vertex0.y, ...].
       */
      covarianceFactor: GraphDataView<'float32x2'>;
    };

type ProbabilisticGeometryLine = {
  lineStarts: GraphDataView<'float32x2'>;
  lineEnds: GraphDataView<'float32x2'>;
};

export type GPUProbabilisticGeometryPredicate =
  | {
      kind: 'distance';
      otherPoints: GraphDataView<'float32x2'>;
      otherStandardDeviation: GraphDataView<'float32'>;
      /** Inclusive distance threshold per pair, in coordinate units. */
      radii: GraphDataView<'float32'>;
    }
  | ({kind: 'half-plane'} & ProbabilisticGeometryLine)
  | ({
      kind: 'segment-buffer';
      /** Inclusive buffer radius per pair, in coordinate units. */
      radii: GraphDataView<'float32'>;
    } & ProbabilisticGeometryLine)
  | {
      kind: 'polygon';
      polygon: GPUProbabilisticGeometryPolygon;
      /** Tests containment in both operands using the same point draw. */
      intersection?: GPUProbabilisticGeometryPolygon;
      /** Opts into vertex sampling for a single polygon operand and requires output.drawCounts. */
      vertexUncertainty?: GPUProbabilisticGeometryVertexUncertainty;
      /** Draws per pair. Defaults to 1024, with an accepted range of 1 to 4096. */
      sampleCount?: number;
      /** Mutable packed uint32 [seed, scenario], typically from a GPUParameterBuffer. */
      parameters: GraphDataView<'uint32'>;
    };

/** Caller-owned outputs for the fixed-topology signed-area delta method. */
export type GPUProbabilisticGeometryAreaVarianceOutput = {
  /** Shoelace area at the supplied mean vertices, in squared native coordinate units. */
  signedArea: GraphDataView<'float32'>;
  /** First-order variance in native coordinate units to the fourth power. */
  variance: GraphDataView<'float32'>;
  /** One for a usable area and variance. Invalid rows hold NaN in both float destinations. */
  validity: GraphDataView<'uint32'>;
  /** One uint32 row per field. Unresolved count includes every withheld area row. */
  status: Required<Pick<GPUBoundedResultStatusPort, 'approximation' | 'unresolvedCount'>>;
};

export type GPUProbabilisticGeometryOutput = {
  /** Probability per pair. NaN when validity is zero. */
  probability: GraphDataView<'float32'>;
  /**
   * Per-pair [lower, upper]. Distance and half-plane repeat the point estimate.
   * Segment buffers report analytic enclosure bounds up to CDF evaluation and f32 rounding. Polygon estimates
   * report a two-sided 95% Hoeffding sampling interval, or a point interval when all
   * contributing uncertainties are zero.
   * Invalid rows hold [NaN, NaN].
   */
  probabilityInterval: GraphDataView<'float32x2'>;
  /** One exactly when the pair has a usable result. */
  validity: GraphDataView<'uint32'>;
  /**
   * Required with predicate.vertexUncertainty. Per pair [invalidCount, unresolvedCount,
   * boundaryCount]. Invalid draws fail input checks. Unresolved draws fail a precision
   * guard or receive an uncertified classification. `boundaryCount` counts draws with
   * a certified component-ring contact, including contacts interior to the polygon union.
   * These contacts count as contained. The categories are disjoint. Any invalid or
   * unresolved draw withholds the estimate and interval for the pair.
   */
  drawCounts?: GraphDataView<'uint32x3'>;
  /** Opts into fixed-topology signed area and its variance with predicate.vertexUncertainty. */
  areaVariance?: GPUProbabilisticGeometryAreaVarianceOutput;
  /** One uint32 row in each destination. */
  status: Required<Pick<GPUBoundedResultStatusPort, 'approximation' | 'unresolvedCount'>>;
};

export type GPUProbabilisticGeometryProps = {
  id?: string;
  /** Mean x/y position per pair. The input already specifies the pairs. */
  points: GraphDataView<'float32x2'>;
  /** Isotropic Gaussian sigma per pair in coordinate units. Zero represents a fixed point. */
  standardDeviation: GraphDataView<'float32'>;
  spatialContext: GPUSpatialContext;
  predicate: GPUProbabilisticGeometryPredicate;
  output: GPUProbabilisticGeometryOutput;
};

/**
 * Evaluates aligned planar pairs under independent isotropic Gaussian point error.
 *
 * The directed half-plane includes its boundary on the left of start→end. The segment buffer
 * encloses a fixed closed segment, using inscribed and circumscribed rectangles for positive
 * sigma and nondegenerate segments, and returns the midpoint of those bounds. A zero-length
 * segment is a disk. Polygon containment includes certified boundaries and applies even/odd
 * fill to supplied rings, including self-crossings. It accepts holes and multiple polygons
 * per pair. Each operand may use up to 8 polygons, 16 rings and 256 vertices per pair.
 *
 * Point coordinates must be finite and have magnitude at most 2^60 per component. Sigmas and
 * radii must be zero or in [2^-60, 2^60]. Polygon vertices follow the upstream predicate's
 * finite-coordinate and precision checks. Malformed hierarchy offsets make the operand
 * unresolved. Positive-sigma polygon draws require the conservative float32 spacing bound
 * at each mean component to be at most sigma / 64. Distance positions and polygon vertex views start
 * at an eight-byte-aligned offset. Invalid inputs and uncertified classifications have
 * zero validity and count once in unresolvedCount. approximation marks a nonempty segment or
 * polygon submission, including submissions with exact special-case rows.
 *
 * Optional vertex errors use a Philox stream independent of the point errors. For vertex
 * sampling, mean coordinates use the same 2^60 limit as points. Nonzero deviations
 * and absolute covariance loadings must lie in [2^-60, 2^60]. Each moving vertex
 * component uses the spacing guard with its marginal standard deviation.
 * Certifying a sampled boundary hit requires a fixed query and an exact vertex or
 * axis-aligned ring edge whose contact survives the vertex draw's rounding bound.
 *
 * Optional `output.areaVariance` evaluates the signed shoelace sum at the supplied means
 * and propagates vertex errors through its gradient. Rings close implicitly and their
 * supplied winding determines their sign. Empty geometry has zero area and variance.
 * The area stage uses native planar units and does not depend on point errors or draw
 * certification. With the area port present, the spatial resolver checks the frame for
 * area. The signed shoelace sum is exact before conversion to float32. A nonzero result
 * below the normal float32 range or a result that rounds to infinity withholds the row.
 * The approximation assumes fixed topology.
 *
 * Compact polygon layouts require exact terminal coverage. Resident-capacity layouts derive
 * reachable polygon, ring and vertex prefixes from the last pair offset, validating each prefix
 * on the GPU. Empty pair spans remain valid. A supplied zero completeness certificate withholds
 * the entire operand, including dependent area and containment results.
 *
 * Compile-time: id, spatial context, predicate kind, presence of a second polygon,
 * uncertainty kind and factorCount, sampleCount, presence of areaVariance, polygon storage and
 * view layouts.
 * Per-frame: all view contents, including the means, uncertainties, offsets and RNG parameters.
 * Outputs beyond the input pair count are untouched.
 */
export class GPUProbabilisticGeometry implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly pairCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUProbabilisticGeometryProps>;
  private readonly inputs: Readonly<Record<string, GraphDataView>>;
  private readonly outputs: Readonly<Record<string, GraphDataView>>;

  constructor(inputProps: GPUProbabilisticGeometryProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'points',
      'standardDeviation',
      'predicate',
      'output'
    ]);
    const id = fields.id ?? PROBABILISTIC_GEOMETRY_ID;
    const identity = {id, contributor: OPERATION};
    const predicate = snapshotPredicate(id, fields.predicate);
    validateRequirement(
      id,
      fields.output != null,
      'output must provide probability, probabilityInterval, validity and status'
    );
    const outputFields = captureConstructionFields(fields.output, [
      'probability',
      'probabilityInterval',
      'validity',
      'drawCounts',
      'areaVariance',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null && typeof outputFields.status === 'object',
      'output.status must provide approximation and unresolvedCount views'
    );
    const status = captureWritableStatusFields(identity, outputFields.status, STATUS_FIELDS);
    const areaVariance = outputFields.areaVariance;
    let capturedAreaVariance: Readonly<GPUProbabilisticGeometryAreaVarianceOutput> | undefined;
    if (areaVariance !== undefined) {
      validateRequirement(
        id,
        predicate.kind === 'polygon' && predicate.vertexUncertainty !== undefined,
        'output.areaVariance requires predicate.vertexUncertainty on a single polygon operand'
      );
      validateRequirement(
        id,
        areaVariance != null && typeof areaVariance === 'object',
        'output.areaVariance must provide signedArea, variance, validity and status views'
      );
      const areaFields = captureConstructionFields(areaVariance, [
        'signedArea',
        'variance',
        'validity',
        'status'
      ]);
      validateRequirement(
        id,
        areaFields.status != null && typeof areaFields.status === 'object',
        'output.areaVariance.status must provide approximation and unresolvedCount views'
      );
      capturedAreaVariance = Object.freeze({
        ...areaFields,
        status: captureWritableStatusFields(
          identity,
          areaFields.status,
          STATUS_FIELDS,
          'output.areaVariance.status'
        )
      });
    }
    const output = Object.freeze({...outputFields, areaVariance: capturedAreaVariance, status});
    const spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: output.areaVariance ? 'area' : 'distance'
    });

    validateSinglePackedView(fields.points, ['float32x2'], identity, 'points');
    const pairCount = fields.points.length;
    validateCapacity(id, 'points.length', pairCount, 0, MAXIMUM_PROBABILISTIC_GEOMETRY_PAIR_COUNT);
    const inputs: Record<string, GraphDataView> = {
      points: fields.points,
      standardDeviation: fields.standardDeviation
    };
    validateSinglePackedView(fields.standardDeviation, ['float32'], identity, 'standardDeviation');
    validateViewLength(id, 'standardDeviation', fields.standardDeviation, pairCount);

    const readAligned = (name: string, view: GraphDataView, format: 'float32' | 'float32x2') => {
      const path = `predicate.${name}`;
      validateSinglePackedView(view, [format], identity, path);
      validateViewLength(id, path, view, pairCount);
      inputs[path] = view;
    };
    const readPolygon = (
      name: string,
      polygon: GPUProbabilisticGeometryPolygon,
      sampleCount: number
    ) => {
      const paddingRows = polygon.storage === 'resident-capacity' ? 1 : 0;
      for (const key of POLYGON_FIELDS) {
        const view = polygon[key];
        const path = `predicate.${name}.${key}`;
        validateSinglePackedView(
          view,
          [key === 'positions' ? 'float32x2' : 'uint32'],
          identity,
          path
        );
        inputs[path] = view;
      }
      const complete = polygon.status?.complete;
      if (complete !== undefined) {
        const path = `predicate.${name}.status.complete`;
        validateSinglePackedView(complete, ['uint32'], identity, path);
        validateViewLength(id, path, complete, 1);
        inputs[path] = complete;
      }
      validateViewLength(
        id,
        `predicate.${name}.geometryOffsets`,
        polygon.geometryOffsets,
        pairCount + 1
      );
      validatePointAlignment(id, `predicate.${name}.positions`, polygon.positions);
      for (const key of ['polygonOffsets', 'ringOffsets'] as const) {
        validateCapacity(id, `predicate.${name}.${key}.length`, polygon[key].length, 1);
      }
      for (const [key, rowCount] of [
        ['positions', polygon.positions.length],
        ['polygonOffsets', polygon.polygonOffsets.length - 1 + paddingRows],
        ['ringOffsets', polygon.ringOffsets.length - 1 + paddingRows]
      ] as const) {
        validateMaximumCount(
          id,
          `predicate.${name}.${key} replicated rows`,
          rowCount * sampleCount,
          MAXIMUM_PROBABILISTIC_GEOMETRY_COPIED_ROWS
        );
      }
    };
    switch (predicate.kind) {
      case 'distance':
        readAligned('otherPoints', predicate.otherPoints, 'float32x2');
        readAligned('otherStandardDeviation', predicate.otherStandardDeviation, 'float32');
        readAligned('radii', predicate.radii, 'float32');
        validatePointAlignment(id, 'points', fields.points);
        validatePointAlignment(id, 'predicate.otherPoints', predicate.otherPoints);
        break;
      case 'segment-buffer':
        readAligned('radii', predicate.radii, 'float32');
        // A segment and a half-plane share the two endpoint views.
        readAligned('lineStarts', predicate.lineStarts, 'float32x2');
        readAligned('lineEnds', predicate.lineEnds, 'float32x2');
        break;
      case 'half-plane':
        readAligned('lineStarts', predicate.lineStarts, 'float32x2');
        readAligned('lineEnds', predicate.lineEnds, 'float32x2');
        break;
      case 'polygon': {
        const sampleCount = predicate.sampleCount ?? DEFAULT_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT;
        validateCapacity(
          id,
          'predicate.sampleCount',
          sampleCount,
          1,
          MAXIMUM_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT
        );
        validateMaximumCount(
          id,
          'points.length × predicate.sampleCount',
          pairCount * sampleCount,
          MAXIMUM_PROBABILISTIC_GEOMETRY_DRAW_COUNT
        );
        validateSinglePackedView(
          predicate.parameters,
          ['uint32'],
          identity,
          'predicate.parameters'
        );
        validateViewLength(
          id,
          'predicate.parameters',
          predicate.parameters,
          PROBABILISTIC_GEOMETRY_PARAMETER_LENGTH
        );
        inputs['predicate.parameters'] = predicate.parameters;
        readPolygon('polygon', predicate.polygon, sampleCount);
        if (predicate.intersection)
          readPolygon('intersection', predicate.intersection, sampleCount);
        if (predicate.vertexUncertainty?.kind === 'independent') {
          const name = 'predicate.vertexUncertainty.standardDeviation';
          const view = predicate.vertexUncertainty.standardDeviation;
          validateSinglePackedView(view, ['float32x2'], identity, name);
          validateViewLength(id, name, view, predicate.polygon.positions.length);
          inputs[name] = view;
        } else if (predicate.vertexUncertainty?.kind === 'covariance-factor') {
          const name = 'predicate.vertexUncertainty.covarianceFactor';
          const {covarianceFactor, factorCount} = predicate.vertexUncertainty;
          validateSinglePackedView(covarianceFactor, ['float32x2'], identity, name);
          validateViewLength(
            id,
            name,
            covarianceFactor,
            predicate.polygon.positions.length * factorCount
          );
          inputs[name] = covarianceFactor;
        }
        break;
      }
    }

    const outputs: Record<string, GraphDataView> = {};
    for (const [name, view, format] of [
      ['output.probability', output.probability, 'float32'],
      ['output.probabilityInterval', output.probabilityInterval, 'float32x2'],
      ['output.validity', output.validity, 'uint32']
    ] as const) {
      validateSinglePackedView(view, [format], identity, name);
      validateRequirement(
        id,
        view.length >= pairCount,
        `${name} must have at least ${pairCount} rows`
      );
      outputs[name] = view;
    }
    if (predicate.kind === 'polygon' && predicate.vertexUncertainty) {
      const name = 'output.drawCounts';
      validateRequirement(
        id,
        output.drawCounts != null,
        `${name} is required with predicate.vertexUncertainty`
      );
      validateSinglePackedView(output.drawCounts, ['uint32x3'], identity, name);
      validateRequirement(
        id,
        output.drawCounts.length >= pairCount,
        `${name} must have at least ${pairCount} rows`
      );
      outputs[name] = output.drawCounts;
    } else {
      validateRequirement(
        id,
        output.drawCounts === undefined,
        'output.drawCounts requires predicate.vertexUncertainty'
      );
    }
    for (const key of STATUS_FIELDS) {
      const name = `output.status.${key}`;
      const view = status[key];
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, 1);
      outputs[name] = view;
    }
    if (output.areaVariance) {
      for (const [key, format] of [
        ['signedArea', 'float32'],
        ['variance', 'float32'],
        ['validity', 'uint32']
      ] as const) {
        const name = `output.areaVariance.${key}`;
        const view: GPUProbabilisticGeometryAreaVarianceOutput[typeof key] =
          output.areaVariance[key];
        validateSinglePackedView(view, [format], identity, name);
        validateRequirement(
          id,
          view.length >= pairCount,
          `${name} must have at least ${pairCount} rows`
        );
        outputs[name] = view;
      }
      for (const key of STATUS_FIELDS) {
        const name = `output.areaVariance.status.${key}`;
        const view: GraphDataView<'uint32'> = output.areaVariance.status[key];
        validateSinglePackedView(view, ['uint32'], identity, name);
        validateViewLength(id, name, view, 1);
        outputs[name] = view;
      }
    }

    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateWritableImportHandles(id, outputs, inputs);
    for (const [name, view] of Object.entries({...inputs, ...outputs})) {
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} buffer usage must include Buffer.STORAGE`
      );
    }

    // Four shared polygon commands create draws, encode votes, reduce them and publish rows.
    // Resident operands add a pass to discard their sentinel classification rows.
    const predicateCommands =
      predicate.kind === 'polygon'
        ? 4 +
          POLYGON_OPERAND_COMMAND_ALLOWANCE * (predicate.intersection ? 2 : 1) +
          Number(predicate.polygon.storage === 'resident-capacity') +
          Number(predicate.intersection?.storage === 'resident-capacity') +
          (predicate.vertexUncertainty ? VERTEX_UNCERTAINTY_COMMAND_ALLOWANCE : 0)
        : predicate.kind === 'distance'
          ? 3
          : 1;
    const areaCommands = output.areaVariance ? AREA_VARIANCE_COMMAND_ALLOWANCE : 0;
    const estimatedCommandNodeCount =
      pairCount === 0
        ? 1
        : predicateCommands + STATUS_REDUCTION_COMMAND_ALLOWANCE + 1 + areaCommands;
    validateCommandNodeBudget(id, estimatedCommandNodeCount);

    this.id = id;
    this.spatialContext = spatialContext;
    this.pairCount = pairCount;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.props = Object.freeze({...fields, id, spatialContext, predicate, output});
    this.inputs = Object.freeze(inputs);
    this.outputs = Object.freeze(outputs);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, pairCount, props} = this;
    const statusViews: Record<string, GraphDataView> = {
      'output.status.approximation': props.output.status.approximation,
      'output.status.unresolvedCount': props.output.status.unresolvedCount
    };
    if (props.output.areaVariance && pairCount === 0) {
      for (const key of STATUS_FIELDS) {
        statusViews[`output.areaVariance.status.${key}`] = props.output.areaVariance.status[key];
      }
    }
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(this.inputs),
      ...Object.values(this.outputs)
    ]);
    const boundViews: Record<string, GraphDataView> =
      pairCount === 0 ? statusViews : {...this.inputs, ...this.outputs};
    if (
      pairCount > 0 &&
      props.predicate.kind === 'polygon' &&
      props.predicate.vertexUncertainty &&
      props.predicate.polygon.positions.length === 0
    ) {
      // The classifier binds its own placeholder. There is no caller vertex sampling pass.
      delete boundViews['predicate.polygon.positions'];
      const uncertaintyView =
        props.predicate.vertexUncertainty.kind === 'independent'
          ? 'standardDeviation'
          : 'covarianceFactor';
      delete boundViews[`predicate.vertexUncertainty.${uncertaintyView}`];
    }
    validateGraphChunkBindingRanges(graph, id, boundViews);
    if (pairCount > 0 && props.predicate.kind === 'polygon') {
      const sampleCount =
        props.predicate.sampleCount ?? DEFAULT_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT;
      const drawCount = pairCount * sampleCount;
      const {polygon, intersection} = props.predicate;
      const scratchBytes = (operand: GPUProbabilisticGeometryPolygon) => {
        const paddingRows = operand.storage === 'resident-capacity' ? 1 : 0;
        return Math.max(
          Math.max(1, operand.positions.length * sampleCount) * 8,
          ((pairCount + paddingRows) * sampleCount + 1) * 4,
          (pairCount + paddingRows) * sampleCount * 8,
          ((operand.polygonOffsets.length - 1 + paddingRows) * sampleCount + 1) * 4,
          ((operand.ringOffsets.length - 1 + paddingRows) * sampleCount + 1) * 4
        );
      };
      const maximumScratchBytes = Math.max(
        drawCount * 8,
        (drawCount + 1) * 4,
        scratchBytes(polygon),
        intersection ? scratchBytes(intersection) : 0,
        // The vertex-draw metadata bound also covers the two floats per area result.
        props.predicate.vertexUncertainty ? pairCount * 12 : 0,
        polygon.positions.length > 0 &&
          props.predicate.vertexUncertainty?.kind === 'covariance-factor'
          ? sampleCount * props.predicate.vertexUncertainty.factorCount * 4
          : 0
      );
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'polygon draw scratch',
        maximumScratchBytes,
        'reduce points.length, predicate.sampleCount or polygon hierarchy sizes'
      );
      validateMaximumCount(
        id,
        'polygon draw scratch byte length',
        maximumScratchBytes,
        graph.device.limits.maxBufferSize
      );
    }
    return createProbabilisticGeometryNodes(graph, id, props);
  }
}

function validatePointAlignment(id: string, name: string, view: GraphDataView<'float32x2'>): void {
  validateRequirement(
    id,
    view.byteOffset % UPSTREAM_POINT_ALIGNMENT === 0,
    `${name}.byteOffset must be a multiple of ${UPSTREAM_POINT_ALIGNMENT} bytes`
  );
}

function snapshotPolygon(
  id: string,
  name: string,
  polygon: GPUProbabilisticGeometryPolygon
): Readonly<GPUProbabilisticGeometryPolygon> {
  validateRequirement(
    id,
    polygon != null && typeof polygon === 'object',
    `predicate.${name} must provide geometryOffsets, polygonOffsets, ringOffsets and positions`
  );
  const fields = captureConstructionFields(polygon, [...POLYGON_FIELDS, 'storage', 'status']);
  validateRequirement(
    id,
    fields.storage === undefined ||
      fields.storage === 'compact' ||
      fields.storage === 'resident-capacity',
    `predicate.${name}.storage must be compact or resident-capacity`
  );
  if (fields.status === undefined) return fields;
  validateRequirement(
    id,
    fields.status !== null && typeof fields.status === 'object',
    `predicate.${name}.status must be an object with an optional complete view`
  );
  return Object.freeze({...fields, status: captureConstructionFields(fields.status, ['complete'])});
}

function snapshotPredicate(
  id: string,
  predicate: GPUProbabilisticGeometryPredicate
): GPUProbabilisticGeometryPredicate {
  validateRequirement(
    id,
    predicate != null && typeof predicate === 'object',
    'predicate must be a distance, half-plane, segment-buffer or polygon object'
  );
  const kind = predicate.kind;
  validateRequirement(
    id,
    kind === 'distance' || kind === 'half-plane' || kind === 'segment-buffer' || kind === 'polygon',
    'predicate.kind must be distance, half-plane, segment-buffer or polygon'
  );
  switch (kind) {
    case 'distance':
      return Object.freeze({
        ...captureConstructionFields(predicate, ['otherPoints', 'otherStandardDeviation', 'radii']),
        kind
      });
    case 'half-plane':
      return Object.freeze({
        ...captureConstructionFields(predicate, ['lineStarts', 'lineEnds']),
        kind
      });
    case 'segment-buffer':
      return Object.freeze({
        ...captureConstructionFields(predicate, ['lineStarts', 'lineEnds', 'radii']),
        kind
      });
    case 'polygon': {
      const fields = captureConstructionFields(predicate, [
        'polygon',
        'intersection',
        'vertexUncertainty',
        'sampleCount',
        'parameters'
      ]);
      const vertexUncertainty =
        fields.vertexUncertainty === undefined
          ? undefined
          : snapshotVertexUncertainty(id, fields.vertexUncertainty);
      validateRequirement(
        id,
        !vertexUncertainty || fields.intersection === undefined,
        'predicate.intersection must be omitted with predicate.vertexUncertainty'
      );
      return Object.freeze({
        ...fields,
        kind,
        vertexUncertainty,
        polygon: snapshotPolygon(id, 'polygon', fields.polygon),
        intersection:
          fields.intersection === undefined
            ? undefined
            : snapshotPolygon(id, 'intersection', fields.intersection)
      });
    }
  }
}

function snapshotVertexUncertainty(
  id: string,
  uncertainty: GPUProbabilisticGeometryVertexUncertainty
): Readonly<GPUProbabilisticGeometryVertexUncertainty> {
  validateRequirement(
    id,
    uncertainty != null && typeof uncertainty === 'object',
    'predicate.vertexUncertainty must be an independent or covariance-factor object'
  );
  const kind = uncertainty.kind;
  validateRequirement(
    id,
    kind === 'independent' || kind === 'covariance-factor',
    'predicate.vertexUncertainty.kind must be independent or covariance-factor'
  );
  if (kind === 'independent') {
    return Object.freeze({...captureConstructionFields(uncertainty, ['standardDeviation']), kind});
  }
  const fields = captureConstructionFields(uncertainty, ['factorCount', 'covarianceFactor']);
  validateCapacity(
    id,
    'predicate.vertexUncertainty.factorCount',
    fields.factorCount,
    1,
    MAXIMUM_PROBABILISTIC_GEOMETRY_COVARIANCE_FACTORS
  );
  return Object.freeze({...fields, kind});
}
