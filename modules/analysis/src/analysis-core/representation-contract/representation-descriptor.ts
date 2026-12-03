// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type VertexFormat, vertexFormatDecoder} from '@luma.gl/core';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import type {GPURasterCoordinateReferenceSystem} from '@luma.gl/graph/gpu-raster';
import {type RasterGridAffine, resolveGPURasterContext} from '../contracts/raster-grid';
import {type GPUSpatialContext, validateGPUSpatialContext} from '../contracts/spatial-context';
import {validateMaximumCount, validateRequirement} from '../kernels/gpu-contributor-utils';

const REPRESENTATION_KINDS = [
  'splat',
  'raster',
  'mesh',
  'point-cloud',
  'voxel',
  'signed-distance-field',
  'vector',
  'neural-field'
] as const;

/** Axis order, coordinate units and caller-declared identity of the stored coordinates. */
export type GPURepresentationFrame = Readonly<{
  /** Identifies the actual frame, including the scene or camera when coordinates are local. */
  id: string;
  /** Labels in storage order, for example ['east', 'north', 'up'] or ['column', 'row']. */
  axes: readonly [string, string] | readonly [string, string, string];
  /** One unit per axis. Use 'native' for an unknown local scale. */
  units: readonly [string, string] | readonly [string, string, string];
  spatialContext?: GPUSpatialContext;
  /** Opaque CRS metadata as supplied by the caller. */
  coordinateReferenceSystem?: GPURasterCoordinateReferenceSystem;
  /** Datum of heights above a reference surface, when declared. */
  verticalDatum?: string;
}>;

/**
 * Empty values as decoded numbers. A value applies to every lane of a vector row.
 * Use float32-decoded levels for normalized integers and use a NaN test for floating NaN.
 */
export type GPURepresentationEmpty =
  | {readonly kind: 'none' | 'unspecified'}
  | {readonly kind: 'sentinel'; readonly value: number}
  | {readonly kind: 'validity'; readonly field: string; readonly invalidValue?: number};

/** One strided buffer field. Fields in the same row domain share a logical indexing scheme. */
export type GPURepresentationField = Readonly<{
  format: VertexFormat;
  byteStride: number;
  /** For example 'vertices', 'triangles', 'cells' or 'features-plus-one'. */
  rowDomain: string;
  /** Unit of the stored payload, independent of coordinate units. */
  unit: string;
  empty: GPURepresentationEmpty;
}>;

/** Regular 3D grid in x-fastest, then y, then z order. */
export type GPURepresentationVolumeGrid = Readonly<{
  dimensions: readonly [number, number, number];
  /** Position of sample (0,0,0) for lattice points, or the minimum corner for cell centers. */
  origin: readonly [number, number, number];
  spacing: readonly [number, number, number];
  sampleLocation: 'lattice-point' | 'cell-center';
}>;

/** Metadata for one declared representation. Raster grid fields are row-major, column fastest. */
export type GPURepresentationDescriptor = Readonly<{
  kind: (typeof REPRESENTATION_KINDS)[number];
  frame: GPURepresentationFrame;
  grid?:
    | {readonly kind: 'raster'; readonly metadata: Readonly<RasterGridAffine>}
    | {readonly kind: 'volume'; readonly metadata: GPURepresentationVolumeGrid};
  fields: Readonly<Record<string, GPURepresentationField>>;
}>;

/** Checks a declaration and optional view formats, strides and row widths at construction. */
export function validateGPURepresentationDescriptor(
  id: string,
  descriptor: GPURepresentationDescriptor,
  views?: Readonly<Record<string, Pick<GraphDataView, 'format' | 'byteStride' | 'rowByteLength'>>>
): void {
  validateRequirement(id, descriptor != null, 'descriptor must be given');
  validateRequirement(
    id,
    REPRESENTATION_KINDS.includes(descriptor.kind),
    `descriptor.kind must be one of ${REPRESENTATION_KINDS.join(', ')}`
  );
  const {frame, grid, fields} = descriptor;
  validateRequirement(id, frame != null && isNonEmptyString(frame.id), 'frame.id must be nonempty');
  validateRequirement(
    id,
    Array.isArray(frame.axes) &&
      (frame.axes.length === 2 || frame.axes.length === 3) &&
      Array.from(frame.axes).every(isNonEmptyString) &&
      new Set(Array.from(frame.axes, axis => axis.trim())).size === frame.axes.length,
    'frame.axes must contain two or three distinct nonempty labels in storage order'
  );
  validateRequirement(
    id,
    Array.isArray(frame.units) &&
      frame.units.length === frame.axes.length &&
      Array.from(frame.units).every(isNonEmptyString),
    'frame.units must contain one nonempty unit per axis'
  );
  validateRequirement(
    id,
    frame.verticalDatum === undefined || isNonEmptyString(frame.verticalDatum),
    'frame.verticalDatum must be nonempty when supplied'
  );
  if (frame.spatialContext !== undefined) {
    validateRequirement(id, frame.spatialContext != null, 'frame.spatialContext must be given');
    validateGPUSpatialContext(`${id} frame.spatialContext`, frame.spatialContext);
  }
  if (grid !== undefined) {
    validateRepresentationGrid(id, grid, frame.axes.length);
  }

  validateRequirement(id, fields != null, 'fields must be given');
  validateRequirement(id, views !== null, 'views must be a field map when supplied');
  const entries = Object.entries(fields);
  validateRequirement(id, entries.length > 0, 'fields must declare at least one field');
  for (const [name, field] of entries) {
    const path = `fields.${name}`;
    validateRequirement(id, isNonEmptyString(name), 'fields keys must be nonempty');
    validateRequirement(id, field != null, `${path} must be given`);
    const format = getRepresentationFormat(id, path, field.format);
    validateRequirement(
      id,
      Number.isSafeInteger(field.byteStride) &&
        field.byteStride >= format.byteLength &&
        field.byteStride % (format.byteLength / format.components) === 0,
      `${path}.byteStride must be a safe integer of at least ${format.byteLength} bytes, ` +
        'aligned to the format component size'
    );
    validateRequirement(
      id,
      isNonEmptyString(field.rowDomain),
      `${path}.rowDomain must be nonempty`
    );
    validateRequirement(id, isNonEmptyString(field.unit), `${path}.unit must be nonempty`);
    validateRepresentationEmpty(id, path, field, fields, format);

    if (views !== undefined) {
      const view = Object.hasOwn(views, name) ? views[name] : undefined;
      validateRequirement(id, view != null, `views.${name} must be given`);
      validateRequirement(
        id,
        view.format === field.format,
        `views.${name}.format must be ${field.format}`
      );
      validateRequirement(
        id,
        view.byteStride === field.byteStride,
        `views.${name}.byteStride must be ${field.byteStride}`
      );
      validateRequirement(
        id,
        Number.isSafeInteger(view.rowByteLength) &&
          view.rowByteLength >= format.byteLength &&
          view.rowByteLength <= field.byteStride,
        `views.${name}.rowByteLength must be an integer in [${format.byteLength}, ${field.byteStride}]`
      );
    }
  }
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

function getRepresentationFormat(id: string, path: string, format: VertexFormat) {
  let decoded: ReturnType<typeof vertexFormatDecoder.getVertexFormatInfo> | undefined;
  try {
    decoded = vertexFormatDecoder.getVertexFormatInfo(format);
  } catch {
    // Report unsupported formats with the contributor's ID and the field path.
  }
  validateRequirement(
    id,
    decoded !== undefined && !decoded.webglOnly,
    `${path}.format must be a supported WebGPU buffer format`
  );
  return decoded;
}

function validateRepresentationEmpty(
  id: string,
  path: string,
  field: GPURepresentationField,
  fields: GPURepresentationDescriptor['fields'],
  format: ReturnType<typeof getRepresentationFormat>
): void {
  const {empty} = field;
  validateRequirement(
    id,
    empty != null && ['none', 'unspecified', 'sentinel', 'validity'].includes(empty.kind),
    `${path}.empty.kind must be none, unspecified, sentinel or validity`
  );
  if (empty.kind === 'validity') {
    const validity = fields[empty.field];
    validateRequirement(
      id,
      isNonEmptyString(empty.field) &&
        Object.hasOwn(fields, empty.field) &&
        validity?.format === 'uint32' &&
        validity.rowDomain === field.rowDomain &&
        validity.empty?.kind === 'none',
      `${path}.empty.field must name a distinct, always-defined uint32 field in ${field.rowDomain}`
    );
    if (empty.invalidValue !== undefined) {
      validateRepresentationEmptyValue(
        id,
        `${path}.empty.invalidValue`,
        empty.invalidValue,
        field.format,
        format
      );
    }
  } else if (empty.kind === 'sentinel') {
    validateRepresentationEmptyValue(id, `${path}.empty.value`, empty.value, field.format, format);
  }
}

function validateRepresentationEmptyValue(
  id: string,
  path: string,
  value: number,
  vertexFormat: VertexFormat,
  format: ReturnType<typeof getRepresentationFormat>
): void {
  validateRequirement(id, typeof value === 'number', `${path} must be a number`);
  const bitsPerLane = (8 * format.byteLength) / format.components;
  if (format.integer) {
    const magnitude = 2 ** (bitsPerLane - Number(format.signed));
    const minimum = format.signed ? -magnitude : 0;
    const maximum = magnitude - 1;
    validateRequirement(
      id,
      Number.isInteger(value) && value >= minimum && value <= maximum,
      `${path} must be an integer in [${minimum}, ${maximum}]`
    );
  } else if (format.normalized) {
    const minimum = format.signed ? -1 : 0;
    // Packed 10:10:10:2 needs a value common to every lane. The two-bit alpha levels also
    // occur in the ten-bit lanes, since 1023 is divisible by 3.
    const maximumCode =
      vertexFormat === 'unorm10-10-10-2' ? 3 : 2 ** (bitsPerLane - Number(format.signed)) - 1;
    const code = Math.round(value * maximumCode);
    validateRequirement(
      id,
      value >= minimum && value <= 1 && value === Math.fround(code / maximumCode),
      `${path} must exactly match a ${vertexFormat} decoded level in [${minimum}, 1]`
    );
  } else {
    // NaN denotes any NaN payload. Both signs of infinity are also representable.
    validateRequirement(
      id,
      Number.isNaN(value) ||
        value === Infinity ||
        value === -Infinity ||
        (format.type === 'float16' ? isFloat16Value(value) : Math.fround(value) === value),
      `${path} must be exactly representable in ${vertexFormat}, or be NaN`
    );
  }
}

function isFloat16Value(value: number): boolean {
  const magnitude = Math.abs(value);
  // Binary16 has ten fraction bits, fixed subnormal spacing 2^-24 and largest finite value 65504.
  // Requiring exact binary32 first keeps log2 away from ambiguous binade boundaries.
  const spacingExponent = Math.max(-24, Math.floor(Math.log2(magnitude)) - 10);
  return (
    Math.fround(value) === value &&
    magnitude <= 65504 &&
    Number.isInteger(magnitude / 2 ** spacingExponent)
  );
}

function validateRepresentationGrid(
  id: string,
  grid: NonNullable<GPURepresentationDescriptor['grid']>,
  dimensionCount: number
): void {
  validateRequirement(
    id,
    grid?.kind === 'raster' || grid?.kind === 'volume',
    'grid.kind must be raster or volume'
  );
  if (grid.kind === 'raster') {
    validateRequirement(
      id,
      dimensionCount === 2,
      'frame.axes must have two axes for a raster grid'
    );
    validateRequirement(id, grid.metadata != null, 'grid.metadata must be given');
    const {affine} = grid.metadata;
    validateRequirement(
      id,
      affine?.length === 6 && Array.from(affine).every(Number.isFinite),
      'grid.metadata.affine must have six finite coefficients'
    );
    resolveGPURasterContext(id, {grid: grid.metadata});
  } else {
    validateRequirement(
      id,
      dimensionCount === 3,
      'frame.axes must have three axes for a volume grid'
    );
    validateRequirement(id, grid.metadata != null, 'grid.metadata must be given');
    const {dimensions, origin, spacing, sampleLocation} = grid.metadata;
    validateRequirement(
      id,
      dimensions?.length === 3 &&
        Array.from(dimensions).every(value => Number.isSafeInteger(value) && value > 0),
      'grid.metadata.dimensions must have three positive safe integers'
    );
    validateMaximumCount(
      id,
      'grid.metadata cell count',
      dimensions[0] * dimensions[1] * dimensions[2],
      Number.MAX_SAFE_INTEGER
    );
    validateRequirement(
      id,
      origin?.length === 3 && Array.from(origin).every(Number.isFinite),
      'grid.metadata.origin must have three finite coordinates'
    );
    validateRequirement(
      id,
      spacing?.length === 3 &&
        Array.from(spacing).every(value => Number.isFinite(value) && value > 0),
      'grid.metadata.spacing must have three positive finite lengths'
    );
    validateRequirement(
      id,
      sampleLocation === 'lattice-point' || sampleLocation === 'cell-center',
      'grid.metadata.sampleLocation must be lattice-point or cell-center'
    );
  }
}
