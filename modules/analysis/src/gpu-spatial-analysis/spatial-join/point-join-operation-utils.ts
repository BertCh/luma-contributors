// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import type {
  GPUContributorOperation,
  GPUContributorOperationViewGetter
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows,
  type CPUOperationInputs
} from '../../analysis-core/operations/cpu-operation-rows';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {FeatureJoinGeometryValues, FeatureJoinValue} from './feature-join-operation';
import type {CPUSpatialJoinGeometry} from './cpu-feature-join';
import type {GPUSpatialJoinGeometry} from './spatial-join-types';
import {validateCPUHostOffsets} from '../../analysis-core/operations/compact-host-offsets';

const FIELDS = [
  'positions',
  'featureOffsets',
  'lineOffsets',
  'polygonOffsets',
  'ringOffsets',
  'sourceIds'
] as const;

type FlatPointJoinGeometryValues = FeatureJoinGeometryValues & {
  kind: 'points';
  featureOffsets?: undefined;
};
type MultipartPointJoinGeometryValues = FeatureJoinGeometryValues & {
  kind: 'points';
  featureOffsets: FeatureJoinValue;
};
type LineJoinGeometryValues = FeatureJoinGeometryValues & {
  kind: 'lines';
  lineOffsets: FeatureJoinValue;
};
type PolygonJoinGeometryValues = FeatureJoinGeometryValues & {
  kind: 'polygons';
  featureOffsets: FeatureJoinValue;
  polygonOffsets: FeatureJoinValue;
  ringOffsets: FeatureJoinValue;
};
type PointJoinGeometryValues =
  | FlatPointJoinGeometryValues
  | MultipartPointJoinGeometryValues
  | LineJoinGeometryValues
  | PolygonJoinGeometryValues;
type PointJoinPort<Kind extends GPUSpatialJoinGeometry['kind']> = Extract<
  GPUSpatialJoinGeometry,
  {kind: Kind}
>;

/** Packed planar geometry declaration shared only by this stream's adapters. @internal */
export function snapshotPointJoinGeometry(
  id: string,
  geometry: FeatureJoinGeometryValues
): PointJoinGeometryValues {
  const fields: Partial<Record<(typeof FIELDS)[number], FeatureJoinValue>> = {};
  for (const field of FIELDS) {
    const descriptor = geometry[field];
    if (!descriptor) continue;
    const {value, length} = descriptor;
    validateCapacity(
      id,
      `${field}.length`,
      length,
      field === 'positions' || field === 'sourceIds' ? 0 : 1
    );
    fields[field] = Object.freeze({value, length});
  }
  const {positions, featureOffsets, lineOffsets, polygonOffsets, ringOffsets} = fields;
  const kind = geometry.kind;
  validateRequirement(id, positions !== undefined, 'positions is required');
  let result: PointJoinGeometryValues;
  switch (kind) {
    case 'points':
      result = featureOffsets
        ? {kind, ...fields, positions, featureOffsets}
        : {kind, ...fields, positions, featureOffsets: undefined};
      break;
    case 'lines':
      validateRequirement(id, lineOffsets !== undefined, 'lines.lineOffsets is required');
      result = {kind, ...fields, positions, lineOffsets};
      break;
    case 'polygons':
      validateRequirement(id, featureOffsets !== undefined, 'polygons.featureOffsets is required');
      validateRequirement(id, polygonOffsets !== undefined, 'polygons.polygonOffsets is required');
      validateRequirement(id, ringOffsets !== undefined, 'polygons.ringOffsets is required');
      result = {kind, ...fields, positions, featureOffsets, polygonOffsets, ringOffsets};
      break;
    default:
      validateRequirement(id, false, 'kind must be points, lines or polygons');
  }
  validateRequirement(
    id,
    !result.sourceIds || result.sourceIds.length === getPointJoinFeatureCount(result),
    'sourceIds needs one row per feature'
  );
  return Object.freeze(result);
}
/** Number of logical features, independent of part rows. @internal */
export function getPointJoinFeatureCount(geometry: PointJoinGeometryValues): number {
  return geometry.featureOffsets
    ? geometry.featureOffsets.length - 1
    : geometry.kind === 'points'
      ? geometry.positions.length
      : geometry.lineOffsets.length - 1;
}
/** Declares geometry values under a role prefix. @internal */
export function getPointJoinGeometryInputs(
  prefix: string,
  geometry: FeatureJoinGeometryValues
): Record<string, string> {
  return Object.fromEntries(
    FIELDS.filter(field => geometry[field]).map(field => [
      `${prefix}${field}`,
      geometry[field]!.value
    ])
  );
}
/** Resolves only packed views of the declared size. @internal */
export function resolvePointJoinGeometry(
  id: string,
  prefix: string,
  geometry: FlatPointJoinGeometryValues,
  getView: GPUContributorOperationViewGetter
): Extract<PointJoinPort<'points'>, {featureOffsets?: never}>;
export function resolvePointJoinGeometry(
  id: string,
  prefix: string,
  geometry: FlatPointJoinGeometryValues | MultipartPointJoinGeometryValues,
  getView: GPUContributorOperationViewGetter
): PointJoinPort<'points'>;
export function resolvePointJoinGeometry(
  id: string,
  prefix: string,
  geometry: LineJoinGeometryValues,
  getView: GPUContributorOperationViewGetter
): PointJoinPort<'lines'>;
export function resolvePointJoinGeometry(
  id: string,
  prefix: string,
  geometry: PolygonJoinGeometryValues,
  getView: GPUContributorOperationViewGetter
): PointJoinPort<'polygons'>;
export function resolvePointJoinGeometry(
  id: string,
  prefix: string,
  geometry: PointJoinGeometryValues,
  getView: GPUContributorOperationViewGetter
): GPUSpatialJoinGeometry {
  type IndexField = Exclude<(typeof FIELDS)[number], 'positions'>;
  const resolveView = <Format extends 'float32x2' | 'uint32'>(
    field: (typeof FIELDS)[number],
    descriptor: FeatureJoinValue,
    format: Format
  ) => {
    const port = `${prefix}${field}`;
    const view = getView(port, format);
    validateRequirement(
      id,
      view.length === descriptor.length,
      `${port} must match its declared length`
    );
    return view;
  };
  const resolveIndex = <Field extends IndexField>(
    field: Field,
    descriptors: Readonly<Record<Field, FeatureJoinValue>>
  ) => resolveView(field, descriptors[field], 'uint32');
  const resolveOptionalIndex = (field: IndexField) => {
    const descriptor = geometry[field];
    return descriptor && resolveView(field, descriptor, 'uint32');
  };
  const {kind} = geometry;
  const positions = resolveView('positions', geometry.positions, 'float32x2');
  if (kind === 'polygons') {
    const polygonGeometry = {
      kind,
      positions,
      featureOffsets: resolveIndex('featureOffsets', geometry),
      lineOffsets: resolveOptionalIndex('lineOffsets'),
      polygonOffsets: resolveIndex('polygonOffsets', geometry),
      ringOffsets: resolveIndex('ringOffsets', geometry),
      sourceIds: resolveOptionalIndex('sourceIds')
    };
    return polygonGeometry;
  }
  const featureOffsets = resolveOptionalIndex('featureOffsets');
  // Continue checking any extra offset descriptors that the operation declared.
  const resolveRemainingIndices = () => ({
    polygonOffsets: resolveOptionalIndex('polygonOffsets'),
    ringOffsets: resolveOptionalIndex('ringOffsets'),
    sourceIds: resolveOptionalIndex('sourceIds')
  });
  if (kind === 'lines') {
    const lineGeometry = {
      kind,
      positions,
      lineOffsets: resolveIndex('lineOffsets', geometry),
      ...resolveRemainingIndices()
    };
    return featureOffsets ? {...lineGeometry, featureOffsets} : lineGeometry;
  }
  const pointGeometry = {
    kind,
    positions,
    lineOffsets: resolveOptionalIndex('lineOffsets'),
    ...resolveRemainingIndices()
  };
  return featureOffsets ? {...pointGeometry, featureOffsets} : pointGeometry;
}
/** Reads the same values in a CPU operation. @internal */
export function readPointJoinGeometry(
  id: string,
  prefix: string,
  geometry: FeatureJoinGeometryValues,
  inputs: CPUOperationInputs
): CPUSpatialJoinGeometry {
  return {
    kind: geometry.kind,
    ...Object.fromEntries(
      FIELDS.filter(field => geometry[field]).map(field => {
        const rows =
          field === 'positions'
            ? getCPUOperationFloat32Rows(id, inputs, `${prefix}${field}`, 'float32x2')
            : getCPUOperationUint32Rows(id, inputs, `${prefix}${field}`);
        validateRequirement(
          id,
          rows.length === geometry[field]!.length * (field === 'positions' ? 2 : 1),
          `${prefix}${field} must match its declared length`
        );
        return [field, rows];
      })
    )
  } as CPUSpatialJoinGeometry;
}
/** CPU callback with the GPU adapter's exact value names, formats and dimensions. @internal */
export function createPointJoinCPUOperation(
  operation: GPUContributorOperation,
  compute: (inputs: CPUOperationInputs) => Record<string, Float32Array | Uint32Array>
): CPUAnalysisOperation {
  return new CPUAnalysisOperation({
    id: operation.id,
    inputs: operation.inputs,
    outputs: getContributorOutputDeclarations(operation.outputs),
    execute({inputs}) {
      const result = compute(inputs);
      return Object.fromEntries(
        Object.entries(operation.outputs).map(([port, output]) => [output.value, result[port]])
      );
    }
  });
}
/** Validates a typed offset hierarchy on the CPU; equal offsets represent empty features. @internal */
export function validatePointJoinOffsets(
  id: string,
  name: string,
  offsets: Uint32Array,
  childCount: number
): void {
  validateCPUHostOffsets(id, name, offsets, childCount);
}
/** Validates point layout and returns feature offsets, preserving empty feature rows. @internal */
export function getCPUPointJoinOffsets(id: string, points: CPUSpatialJoinGeometry): Uint32Array {
  validateRequirement(
    id,
    points.kind === 'points' && points.positions.length % 2 === 0,
    'points.positions needs complete XY rows'
  );
  const count = points.positions.length / 2;
  const offsets = points.featureOffsets ?? Uint32Array.from({length: count + 1}, (_, row) => row);
  validatePointJoinOffsets(id, 'points.featureOffsets', offsets, count);
  validateRequirement(
    id,
    !points.sourceIds || points.sourceIds.length === offsets.length - 1,
    'points.sourceIds needs one row per feature'
  );
  return offsets;
}
