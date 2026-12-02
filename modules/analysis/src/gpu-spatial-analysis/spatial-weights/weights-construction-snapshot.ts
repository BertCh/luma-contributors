// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureConstructionFieldSubset,
  isRootObjectPrototype,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import type {SpatialWeightsValidationOperationProps} from './gpu-spatial-weights-validation-operation';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';

/** @internal Collect explicitly supplied port keys without evaluating their values. */
export function getWeightsPortKeys(object: object): PropertyKey[] {
  const keys = new Set<PropertyKey>();
  for (
    let port: object | null = object;
    port && !isRootObjectPrototype(port);
    port = Object.getPrototypeOf(port)
  ) {
    for (const key of Reflect.ownKeys(port)) {
      if (key !== 'constructor' || port === object) keys.add(key);
    }
  }
  return [...keys];
}

function captureWeightsPublicFields(
  object: object,
  declared: readonly string[],
  declaredFirst = false
): Readonly<Partial<Record<PropertyKey, unknown>>> {
  const supplied = getWeightsPortKeys(object).filter(key => key !== 'constructor');
  // Retain the existing enumeration order before trying undisclosed declared fields.
  const fields = new Set(declaredFirst ? [...declared, ...supplied] : [...supplied, ...declared]);
  return captureConstructionFieldSubset(object as Partial<Record<PropertyKey, unknown>>, [
    ...fields
  ]);
}

type WeightsDescriptionSnapshots = {
  ports: WeakMap<object, object>;
  statuses: WeakMap<object, Readonly<Partial<Record<PropertyKey, unknown>>>>;
};

/** Create the shared memo for several `snapshotWeightsDescription` calls of one construction. @internal */
export function createWeightsDescriptionSnapshots(): WeightsDescriptionSnapshots {
  return {ports: new WeakMap(), statuses: new WeakMap()};
}

/** Capture the public shape, including prototype getters, without traversing opaque graph values. @internal */
export function snapshotWeightsDescription<Value extends object>(
  value: Value,
  snapshots: WeightsDescriptionSnapshots = createWeightsDescriptionSnapshots()
): Value {
  const existing = snapshots.ports.get(value);
  if (existing) return existing as Value;
  const captured = captureWeightsPublicFields(value, PORT_FIELDS);
  const suppliedStatus = captured['status'] as object | undefined;
  const status = suppliedStatus
    ? (snapshots.statuses.get(suppliedStatus) ??
      captureWeightsPublicFields(suppliedStatus, DESCRIPTION_STATUS_FIELDS))
    : undefined;
  if (suppliedStatus && status) snapshots.statuses.set(suppliedStatus, status);
  const information = captured['information']
    ? captureWeightsPublicFields(captured['information'] as object, INFORMATION_FIELDS)
    : undefined;
  const provenance = information?.['provenance']
    ? captureWeightsPublicFields(information['provenance'] as object, PROVENANCE_FIELDS)
    : undefined;
  const chunks = (captured['chunks'] as readonly object[] | undefined)?.map(chunk => {
    const fields = captureWeightsPublicFields(chunk, CHUNK_FIELDS);
    return Object.freeze({
      ...fields,
      weights: snapshotWeightsDescription(fields['weights'] as object, snapshots)
    });
  });
  const fields = {
    ...captured,
    ...(status ? {status} : {}),
    ...(information ? {information: {...information, ...(provenance ? {provenance} : {})}} : {}),
    ...(chunks ? {chunks} : {})
  };
  const {chunks: _chunks, ...unchunkedFields} = fields;
  const core = snapshotWeightsPort(unchunkedFields);
  const coreInformation = core.information as typeof information;
  const snapshot = Object.freeze({
    ...fields,
    ...core,
    ...(information
      ? {
          information: Object.freeze({
            ...information,
            ...coreInformation,
            ...(provenance
              ? {
                  provenance: Object.freeze({
                    ...provenance,
                    ...(coreInformation?.['provenance'] as object)
                  })
                }
              : {})
          })
        }
      : {}),
    ...(status ? {status: Object.freeze({...status, ...(core.status as object)})} : {}),
    ...(chunks ? {chunks: Object.freeze(chunks)} : {})
  }) as Value;
  snapshots.ports.set(value, snapshot);
  return snapshot;
}

/** @internal Capture context/frame getters once before the shared tuple-copying snapshot. */
export function snapshotWeightsSpatialContext(context: GPUSpatialContext): GPUSpatialContext {
  const captured = captureWeightsPublicFields(
    context,
    [
      'coordinateSpace',
      'metric',
      'units',
      'sphereRadius',
      'ellipsoid',
      'edgeModel',
      'datum',
      'gridFamily',
      'gridResolution',
      'frame'
    ],
    true
  ) as unknown as GPUSpatialContext;
  const frame = captured.frame
    ? (captureWeightsPublicFields(
        captured.frame,
        [
          'id',
          'kind',
          'origin',
          'crs',
          'signature',
          'unit',
          'axisOrder',
          'areaOfUse',
          'anchor',
          'precision'
        ],
        true
      ) as unknown as NonNullable<GPUSpatialContext['frame']>)
    : undefined;
  const ellipsoid = captured.ellipsoid
    ? (captureWeightsPublicFields(
        captured.ellipsoid,
        ['semiMajorAxis', 'flattening'],
        true
      ) as unknown as GPUSpatialContext['ellipsoid'])
    : undefined;
  const unit = frame?.unit
    ? (captureWeightsPublicFields(
        frame.unit,
        ['name', 'metersPerUnit', 'degreesPerUnit'],
        true
      ) as unknown as NonNullable<typeof frame>['unit'])
    : undefined;
  const normalized = snapshotConstructionSpatialContext({
    ...captured,
    ...(ellipsoid ? {ellipsoid} : {}),
    ...(frame ? {frame: {...frame, ...(unit ? {unit} : {})}} : {})
  });
  return Object.freeze({
    ...captured,
    ...normalized,
    ...(ellipsoid ? {ellipsoid: Object.freeze({...ellipsoid, ...normalized.ellipsoid})} : {}),
    ...(frame
      ? {
          frame: Object.freeze({
            ...frame,
            ...normalized.frame,
            ...(unit ? {unit: Object.freeze({...unit, ...normalized.frame?.unit})} : {})
          })
        }
      : {})
  });
}

/** @internal Capture only declared weights-family fields, including inherited getters. */
export function snapshotWeightsFields<Value extends object, const Keys extends readonly string[]>(
  value: Value,
  fields: Keys & (number extends Keys['length'] ? never : unknown)
): SnapshotSelectedFields<Value, Keys[number]>;
export function snapshotWeightsFields<Value extends object, const Keys extends readonly string[]>(
  value: Value,
  fields: Keys & (number extends Keys['length'] ? never : unknown)
) {
  // Shared weights schemas also select optional keys that some port types do not declare.
  const source = value as Value & Partial<Record<Keys[number], unknown>>;
  return captureConstructionFields<typeof source, Keys>(source, fields);
}

/** Capture one coherent set of named validation inputs and outputs. @internal */
export function snapshotWeightsValidationOperationProps(
  value: SpatialWeightsValidationOperationProps
) {
  const props = captureConstructionFields(value, ['id', 'rowCount', 'weights', 'output']);
  const weights = snapshotWeightsFields(props.weights, ['offsets', 'neighbors', 'weights']);
  const output = snapshotWeightsFields(props.output, ['flags', 'status']);
  return Object.freeze({
    ...props,
    weights,
    output: Object.freeze({
      ...output,
      status: snapshotWeightsFields(output.status, ['invalidCount'])
    })
  });
}

const PORT_FIELDS = [
  'offsets',
  'neighbors',
  'weights',
  // Named regression HAC kernels expose loss graph-value names directly on the kernel.
  'overflow',
  'candidateOverflow',
  'distances',
  'neighborCounts',
  'status',
  'information',
  'spatialContext',
  'rowCount',
  'chunks',
  'asymmetricSlots'
] as const;
const INFORMATION_FIELDS = [
  'rowCount',
  'transform',
  'symmetric',
  'hasSelfWeights',
  'provenance'
] as const;
const STATUS_FIELDS = [
  'overflow',
  'candidateOverflow',
  'complete',
  'requiredCount',
  'count',
  'invalidCount',
  'approximation',
  'uncertainCount',
  'unresolvedCount',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;
const DESCRIPTION_STATUS_FIELDS = [...STATUS_FIELDS, 'inputIncomplete'] as const;
const PROVENANCE_FIELDS = ['source', 'criterion', 'neighborCount', 'radius', 'order'] as const;
const CHUNK_FIELDS = ['rowStart', 'rowCount', 'weights'] as const;

type WeightsChunk = {rowStart?: number; rowCount?: number; weights: object};
type WeightsPort = Partial<Record<(typeof PORT_FIELDS)[number], unknown>> & {
  status?: Partial<Record<(typeof STATUS_FIELDS)[number], unknown>>;
  information?: Partial<Record<(typeof INFORMATION_FIELDS)[number], unknown>> & {
    provenance?: Partial<Record<(typeof PROVENANCE_FIELDS)[number], unknown>>;
  };
  spatialContext?: GPUSpatialContext;
  chunks?: readonly WeightsChunk[];
};

type PortInformationSnapshot<Information> = {
  readonly [Field in keyof Information as Field extends (typeof INFORMATION_FIELDS)[number]
    ? Field
    : never]: Field extends 'provenance'
    ? SnapshotSelectedFields<Information[Field], (typeof PROVENANCE_FIELDS)[number]>
    : Information[Field];
};

type WeightsChunkSnapshot<Chunk> = {
  readonly [Field in keyof Chunk as Field extends (typeof CHUNK_FIELDS)[number]
    ? Field
    : never]: Field extends 'weights' ? WeightsPortSnapshot<Chunk[Field]> : Chunk[Field];
};

export type WeightsPortSnapshot<Value> = {
  readonly [Field in keyof Value as Field extends (typeof PORT_FIELDS)[number]
    ? Field
    : never]: Field extends 'status'
    ? SnapshotSelectedFields<Value[Field], (typeof STATUS_FIELDS)[number]>
    : Field extends 'information'
      ? PortInformationSnapshot<Value[Field]>
      : Field extends 'chunks'
        ? WeightsChunksSnapshot<Value[Field]>
        : Field extends 'spatialContext'
          ? ReturnType<typeof snapshotWeightsSpatialContext> | Extract<Value[Field], undefined>
          : Value[Field];
};

type SnapshotSelectedFields<Value, Keys> = Value extends object
  ? Readonly<Pick<Value, Extract<Keys, keyof Value>>>
  : Value;

type WeightsChunksSnapshot<Chunks> = Chunks extends readonly (infer Chunk)[]
  ? readonly WeightsChunkSnapshot<Chunk>[]
  : Chunks;

type WeightsStatusFields = (typeof STATUS_FIELDS)[number];

/** @internal Capture the shared weights status schema, including non-enumerable getters. */
export function snapshotWeightsStatus<Status extends Partial<Record<WeightsStatusFields, unknown>>>(
  status: Status
): Readonly<Pick<Status, Extract<WeightsStatusFields, keyof Status>>> {
  return snapshotWeightsFields(status, STATUS_FIELDS);
}

type WeightsStatusSnapshots = WeakMap<object, NonNullable<WeightsPort['status']>>;

/** @internal Freeze port maps and topology metadata, preserving per-submission GPU contents. */
export function snapshotWeightsPort<Value extends object>(
  value: Value,
  statusSnapshots?: WeightsStatusSnapshots
): WeightsPortSnapshot<Value>;
export function snapshotWeightsPort(
  value: object,
  statusSnapshots: WeightsStatusSnapshots = new WeakMap()
) {
  // The same schema applies to view ports, named ports, and maps that contain only status.
  const source: WeightsPort = value;
  const port = captureConstructionFields(source, PORT_FIELDS);
  const information = port.information
    ? captureConstructionFields(port.information, INFORMATION_FIELDS)
    : undefined;
  const status =
    port.status && (statusSnapshots.get(port.status) ?? snapshotWeightsStatus(port.status));
  if (port.status && status) statusSnapshots.set(port.status, status);
  return Object.freeze({
    ...port,
    ...(status ? {status} : {}),
    ...(information
      ? {
          information: Object.freeze({
            ...information,
            ...(information.provenance
              ? {
                  provenance: captureConstructionFields(information.provenance, PROVENANCE_FIELDS)
                }
              : {})
          })
        }
      : {}),
    ...(port.spatialContext
      ? {spatialContext: snapshotWeightsSpatialContext(port.spatialContext)}
      : {}),
    ...(port.chunks
      ? {
          chunks: Object.freeze(
            port.chunks.map(chunk => {
              const captured = captureConstructionFields(chunk, CHUNK_FIELDS);
              return Object.freeze({
                ...captured,
                weights: snapshotWeightsPort(captured.weights, statusSnapshots)
              });
            })
          )
        }
      : {})
  });
}

const ALGEBRA_FIELDS = [
  'id',
  'operation',
  'output',
  'weights',
  'left',
  'right',
  'selfWeight',
  'mask',
  'groupIds',
  'groupCount',
  'order',
  'cumulative',
  'workCapacity',
  'periodCount',
  'layout',
  'lags',
  'weightRule',
  'rowCount',
  'capacity'
] as const;
const LAG_FIELDS = ['lag', 'weight', 'includeSelf'] as const;
type SnapshotLags<Lags> = Lags extends readonly (infer Lag)[]
  ? readonly SnapshotSelectedFields<Lag, (typeof LAG_FIELDS)[number]>[]
  : Lags;

type WeightsAlgebraSnapshot<Value> = {
  readonly [Field in keyof Value as Field extends (typeof ALGEBRA_FIELDS)[number]
    ? Field
    : never]: Field extends 'output' | 'weights' | 'left' | 'right'
    ? WeightsPortSnapshot<Value[Field]>
    : Field extends 'lags'
      ? SnapshotLags<Value[Field]>
      : Value[Field];
};

/** @internal Snapshot the packed/chunked contributor and named-operation discriminated props. */
export function snapshotWeightsAlgebraProps<Value extends {output: object}>(
  value: Value
): WeightsAlgebraSnapshot<Value>;
export function snapshotWeightsAlgebraProps(value: {output: object}) {
  const source: Partial<Record<(typeof ALGEBRA_FIELDS)[number], unknown>> & {
    weights?: object;
    left?: object;
    right?: object;
    output: object;
    lags?: readonly Partial<Record<(typeof LAG_FIELDS)[number], unknown>>[];
  } = value;
  const props = captureConstructionFields(source, ALGEBRA_FIELDS);
  return Object.freeze({
    ...props,
    output: snapshotWeightsPort(props.output),
    ...Object.fromEntries(
      (['weights', 'left', 'right'] as const).flatMap(name => {
        const port = props[name];
        return port ? [[name, snapshotWeightsPort(port)]] : [];
      })
    ),
    ...(props.lags
      ? {
          lags: Object.freeze(props.lags.map(lag => captureConstructionFields(lag, LAG_FIELDS)))
        }
      : {})
  });
}

const CONTIGUITY_FIELDS = [
  'id',
  'criterion',
  'polygons',
  'featureCount',
  'capacity',
  'snapTolerance',
  'coordinateExtent',
  'pairCapacity',
  'output'
] as const;
const POLYGON_FIELDS = [
  'kind',
  'positions',
  'ringOffsets',
  'polygonOffsets',
  'featureOffsets'
] as const;

/** @internal Contiguity maps retain opaque graph value names or views, with the same frozen fields. */
export function snapshotContiguityOperationProps<Value extends {polygons: object; output: object}>(
  value: Value
) {
  const props = snapshotWeightsFields(value, CONTIGUITY_FIELDS) as Readonly<
    Pick<Value, Extract<keyof Value, (typeof CONTIGUITY_FIELDS)[number]> | 'polygons' | 'output'>
  >;
  const polygons: Value['polygons'] = props.polygons;
  const output: Value['output'] = props.output;
  const fieldsWithoutReplacements: Omit<typeof props, 'polygons' | 'output'> = props;
  return Object.freeze({
    ...fieldsWithoutReplacements,
    polygons: snapshotWeightsFields(polygons, POLYGON_FIELDS),
    output: snapshotWeightsPort(output)
  });
}
