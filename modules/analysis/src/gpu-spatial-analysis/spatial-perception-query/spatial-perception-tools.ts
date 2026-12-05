// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {GPU_BACKGROUND_LABEL} from '../../analysis-core/contracts/camera-geometry';

/** A named-view pixel in zero-based integer-center coordinates for the GPU scene adapter. */
export type SpatialQueryPixel = {readonly x: number; readonly y: number; readonly view: string};

export type SpatialQueryEndpoint =
  | {readonly kind: 'object'; readonly objectId: number}
  | {readonly kind: 'point'; readonly point: SpatialQueryPixel};

export type SpatialPerceptionToolArguments = {
  findObjects: {readonly class: string} | {readonly text: string};
  measure: {readonly a: SpatialQueryEndpoint; readonly b: SpatialQueryEndpoint};
  relate: {readonly a: number; readonly b: number};
  count: {readonly class: string};
  locateInView: {readonly point: SpatialQueryPixel; readonly viewB: string};
  track: {readonly object: number};
  describeScene: Record<string, never>;
};

export type SpatialPerceptionToolName = keyof SpatialPerceptionToolArguments;

export type SpatialPerceptionToolCall = {
  [Name in SpatialPerceptionToolName]: {
    readonly name: Name;
    readonly arguments: SpatialPerceptionToolArguments[Name];
  };
}[SpatialPerceptionToolName];

/** The JSON Schema subset used by the tool definitions. */
export type SpatialPerceptionToolSchema =
  | {readonly type: 'string'; readonly minLength?: number; readonly const?: string}
  | {readonly type: 'number'; readonly description?: string}
  | {readonly type: 'integer'; readonly minimum: number; readonly maximum: number}
  | {readonly oneOf: readonly SpatialPerceptionToolSchema[]}
  | {
      readonly type: 'object';
      readonly properties: Readonly<Record<string, SpatialPerceptionToolSchema>>;
      readonly required: readonly string[];
      readonly additionalProperties: false;
    };

const ID = 'spatial-perception-query';
const NAME_SCHEMA = {type: 'string', minLength: 1} as const;
// 0xffffffff is the shared missing key.
const OBJECT_ID_SCHEMA = {type: 'integer', minimum: 0, maximum: GPU_BACKGROUND_LABEL - 1} as const;
const PIXEL_SCHEMA = objectSchema({
  x: {
    type: 'number',
    description: 'Horizontal pixel coordinate. The top-left pixel center is x = 0.'
  },
  y: {
    type: 'number',
    description: 'Vertical pixel coordinate. The top-left pixel center is y = 0.'
  },
  view: NAME_SCHEMA
});
const ENDPOINT_SCHEMA = {
  oneOf: [
    objectSchema({kind: {type: 'string', const: 'object'}, objectId: OBJECT_ID_SCHEMA}),
    objectSchema({kind: {type: 'string', const: 'point'}, point: PIXEL_SCHEMA})
  ]
} as const;

function objectSchema(
  properties: Readonly<Record<string, SpatialPerceptionToolSchema>>
): SpatialPerceptionToolSchema {
  return {
    type: 'object',
    properties,
    required: Object.keys(properties),
    additionalProperties: false
  };
}

/** Function definitions for model tool calling or form generation. */
export const SPATIAL_PERCEPTION_TOOLS = [
  {
    name: 'findObjects',
    description: 'Find scene objects by a known class or by a free-text pointing query.',
    parameters: {oneOf: [objectSchema({class: NAME_SCHEMA}), objectSchema({text: NAME_SCHEMA})]}
  },
  {
    name: 'measure',
    description:
      'Measure metric box-to-box, point-to-point, or box-center-to-point distance. Point coordinates use integer pixel centers.',
    parameters: objectSchema({a: ENDPOINT_SCHEMA, b: ENDPOINT_SCHEMA})
  },
  {
    name: 'relate',
    description: 'Find the ordered relations of object a to object b using scene geometry.',
    parameters: objectSchema({a: OBJECT_ID_SCHEMA, b: OBJECT_ID_SCHEMA})
  },
  {
    name: 'count',
    description: 'Count scene objects of a known class.',
    parameters: objectSchema({class: NAME_SCHEMA})
  },
  {
    name: 'locateInView',
    description:
      'Locate a source-view pixel in viewB and report visibility. Both views use integer pixel centers.',
    parameters: objectSchema({point: PIXEL_SCHEMA, viewB: NAME_SCHEMA})
  },
  {
    name: 'track',
    description: 'Read the observed 3D trajectory and gaps for a stable object ID.',
    parameters: objectSchema({object: OBJECT_ID_SCHEMA})
  },
  {
    name: 'describeScene',
    description: 'List grounded scene objects and available camera intrinsics.',
    parameters: objectSchema({})
  }
] as const satisfies readonly {
  readonly name: SpatialPerceptionToolName;
  readonly description: string;
  readonly parameters: SpatialPerceptionToolSchema;
}[];

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function matchesSchema(value: unknown, schema: SpatialPerceptionToolSchema): boolean {
  if ('oneOf' in schema) {
    return schema.oneOf.filter(option => matchesSchema(value, option)).length === 1;
  }
  switch (schema.type) {
    case 'string':
      return (
        typeof value === 'string' &&
        (schema.const === undefined || value === schema.const) &&
        value.length >= (schema.minLength ?? 0)
      );
    case 'number':
      return typeof value === 'number' && Number.isFinite(value);
    case 'integer':
      return (
        typeof value === 'number' &&
        Number.isInteger(value) &&
        value >= schema.minimum &&
        value <= schema.maximum
      );
    case 'object':
      return (
        isObject(value) &&
        Object.keys(value).length === schema.required.length &&
        schema.required.every(
          key => Object.hasOwn(value, key) && matchesSchema(value[key], schema.properties[key])
        )
      );
  }
}

/** Validate an untrusted tool call before opening a query graph. */
export function readSpatialPerceptionToolCall(value: unknown): SpatialPerceptionToolCall {
  validateRequirement(ID, isObject(value), 'tool call must be an object');
  const tool = SPATIAL_PERCEPTION_TOOLS.find(candidate => candidate.name === value['name']);
  validateRequirement(ID, tool !== undefined, 'tool call name must be a supported spatial tool');
  validateRequirement(
    ID,
    Object.keys(value).length === 2 &&
      Object.hasOwn(value, 'name') &&
      Object.hasOwn(value, 'arguments'),
    'tool call must contain only name and arguments'
  );
  validateRequirement(
    ID,
    matchesSchema(value['arguments'], tool.parameters),
    `${tool.name} arguments must match the published tool schema`
  );
  return value as SpatialPerceptionToolCall;
}
