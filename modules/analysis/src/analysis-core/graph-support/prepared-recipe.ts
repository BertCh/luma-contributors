// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Device, Resource} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView,
  GPUGraphTextureHandle as GraphTextureHandle,
  GPUGraphTextureView as GraphTextureView,
  type GPUGraphBufferHandle as GraphBufferHandle,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {
  isGraphDataView,
  isGraphVectorView,
  GPUParameterBuffer,
  validateGPUParameterValues,
  type GPUParameterFormat,
  type GPUParameterValues,
  validateGraphViewsBelongToGraph,
  validateRequirement
} from '../kernels/gpu-contributor-utils';
import {registerPreparedStatusRecord} from '../kernels/construction-snapshot';

/** @internal Prepared recipe callers share the same status capture as direct contributors. */
export {captureWritableStatusFields as capturePreparedRecipeStatusFields} from '../kernels/construction-snapshot';

type RecipeContext = {
  preparation: boolean;
  writes: (() => void)[];
  contributors: Set<{destroy(): void}>;
  finalizers: (() => void)[];
  committedRollbacks: (() => void)[];
};
const recipeContexts = new WeakMap<object, RecipeContext>();
export type RecipeDataDescriptors = 'effective' | 'declared';

/** Mirrors a family-specific graph resource during the recipe preflight. @internal */
export type RecipeResourceAdapter = {
  matches: (value: object) => boolean;
  prepare<Parameters>(
    value: object,
    graph: GPUCommandGraph<Parameters>,
    preparation: GPUCommandGraph<Parameters>,
    capture: <Value>(value: Value) => Value
  ): object;
};

/**
 * Prepares an analysis recipe before declaring anything on the caller's graph.
 *
 * The preparation graph uses the published graph API to validate the complete declaration,
 * including nested primitive expansion and device binding limits. It is never compiled and
 * never executes GPU commands. Each original handle maps to one preparation handle;
 * offset views and imported physical aliases retain their relationships.
 *
 * Owned preparation contributors are destroyed even when a later stage throws. Parameter writes
 * are validated without uploading and committed only after the full declaration succeeds.
 * Opt-in committed rollbacks cover failures in deferred stages, including nested recipes.
 * Luma resources/devices in auxiliary metadata are opaque references, never reflected over.
 * Consumed configuration fields (including inherited getters and Proxy reads) are captured once.
 * Views, parameter buffers and prepared handles retain their original committed identities;
 * configuration records are read-only captured facades. Nested recipes share preparation.
 * For recipes that inspect status metadata, `declared` descriptors expose caller declarations
 * without reading through the facade. Direct reads capture and remap consumed views in both modes.
 * This checks recipe configuration failures; it cannot inspect existing caller node IDs, frozen
 * graph state or recover from an allocation failure during the final declaration.
 * @internal
 */
export function addPreparedRecipe<Parameters, Props extends object, Result>(
  graph: GPUCommandGraph<Parameters>,
  props: Props,
  declare: (target: GPUCommandGraph<Parameters>, captured: Props) => Result,
  dataDescriptors: RecipeDataDescriptors = 'effective',
  resourceAdapter?: RecipeResourceAdapter
): Result {
  if (recipeContexts.has(graph)) return declare(graph, props);
  const preparation = new GPUCommandGraph<Parameters>(graph.device, {
    id: graph.id,
    autotuner: graph.autotuner
  });
  const buffers = new Map<GraphBufferHandle, GraphBufferHandle>();
  const textures = new Map<GraphTextureHandle, GraphTextureHandle>();
  const resources = new Map<object, object>();
  const mapper = createDetachableRecipeMapper(prepareResource);
  const matchesResource = resourceAdapter?.matches;
  const snapshot = captureRecipeRecords(props, mapper.copy, dataDescriptors, matchesResource);
  function prepareResource(view: object): object {
    const existing = resources.get(view);
    if (existing) return existing;
    const prepared = resourceAdapter?.matches(view)
      ? resourceAdapter.prepare(view, graph, preparation, value =>
          captureRecipeRecords(value, prepareResource, 'effective', matchesResource)
        )
      : prepareGraphResource(view as RecipeResource);
    resources.set(view, prepared);
    return prepared;
  }
  function prepareGraphResource(view: RecipeResource): RecipeResource {
    validateRecipeResource(graph, view);
    return view instanceof GPUParameterBuffer
      ? view
      : isGraphVectorView(view)
        ? new GraphVectorView({...view, data: view.data.map(copyBufferView)})
        : view instanceof GraphTextureView
          ? preparation.createTextureView(copyTexture(view.texture), view)
          : view instanceof GraphTextureHandle
            ? copyTexture(view)
            : copyBufferView(view);
  }
  function copyTexture(texture: GraphTextureHandle): GraphTextureHandle {
    let copied = textures.get(texture);
    if (!copied) {
      const descriptor = {...texture};
      copied = texture.transient
        ? preparation.createTransientTexture(descriptor)
        : texture.frameScoped
          ? preparation.importFrameTexture(descriptor)
          : preparation.importTexture(descriptor, texture.defaultTexture);
      textures.set(texture, copied);
    }
    return copied;
  }
  function copyBufferView(view: GraphDataView): GraphDataView {
    let buffer = buffers.get(view.buffer);
    if (!buffer) {
      const descriptor = {
        id: view.buffer.id,
        byteLength: view.buffer.byteLength,
        usage: view.buffer.usage
      };
      buffer = view.buffer.transient
        ? preparation.createTransientBuffer(descriptor)
        : preparation.importBuffer(descriptor, view.buffer.defaultBuffer);
      buffers.set(view.buffer, buffer);
    }
    return preparation.createDataView(buffer, {
      format: view.format,
      length: view.length,
      byteOffset: view.byteOffset,
      byteStride: view.byteStride,
      rowByteLength: view.rowByteLength
    });
  }
  const context: RecipeContext = {
    preparation: true,
    writes: [],
    contributors: new Set(),
    finalizers: [],
    committedRollbacks: []
  };
  recipeContexts.set(preparation, context);
  try {
    declare(preparation, snapshot);
    for (const finalize of context.finalizers) finalize();
  } finally {
    recipeContexts.delete(preparation);
    mapper.detach();
    for (const contributor of [...context.contributors].reverse()) contributor.destroy();
  }
  const committed: RecipeContext = {
    preparation: false,
    writes: [],
    contributors: new Set(),
    finalizers: [],
    committedRollbacks: []
  };
  recipeContexts.set(graph, committed);
  try {
    const result = declare(graph, snapshot);
    for (const finalize of committed.finalizers) finalize();
    for (const write of committed.writes) write();
    return result;
  } catch (error) {
    const cleanupErrors: unknown[] = [];
    for (const rollback of committed.committedRollbacks.reverse()) {
      try {
        rollback();
      } catch (cleanupError) {
        cleanupErrors.push(cleanupError);
      }
    }
    if (cleanupErrors.length) {
      throw new AggregateError([error, ...cleanupErrors], 'Recipe declaration and cleanup failed', {
        cause: error
      });
    }
    throw error;
  } finally {
    recipeContexts.delete(graph);
  }
}

/**
 * Registers opt-in rollback of resources owned by the result on success. The outermost
 * declaration performs rollback if any committed stage or parameter write fails. @internal
 */
export function registerCommittedRecipeRollback(graph: object, rollback: () => void): void {
  const context = recipeContexts.get(graph);
  if (context && !context.preparation) context.committedRollbacks.push(rollback);
}

/** Builders defer expansion until the entire enclosing recipe has constructed. @internal */
export function isRecipeDeclaration(graph: object): boolean {
  return recipeContexts.has(graph);
}

/** Queues a contributor, glue node or published primitive in declaration order. @internal */
export function scheduleRecipeStage(graph: object, declare: () => void): void {
  const context = recipeContexts.get(graph);
  if (context) context.finalizers.push(declare);
  else declare();
}

/** Preflight an application-defined analysis recipe before declaring it on the caller's graph. */
export function declarePreparedAnalysisStages<Parameters, Props extends object, Result>(
  graph: GPUCommandGraph<Parameters>,
  props: Props,
  declare: (target: GPUCommandGraph<Parameters>, captured: Props) => Result
): Result {
  return addPreparedRecipe(graph, props, declare);
}

type RecipeResource =
  | GraphDataView
  | GraphVectorView
  | GraphTextureHandle
  | GraphTextureView
  | GPUParameterBuffer;

// Keep this closure outside addPreparedRecipe: retained metadata must not capture its shadow
// graph, resource maps or contributor ledger after preflight. Only the current mapper is held.
function createDetachableRecipeMapper(copy: (view: object) => object) {
  let current = copy;
  return {
    copy: (view: object) => current(view),
    detach: () => {
      current = preserveRecipeResource;
    }
  };
}

function preserveRecipeResource(view: object): object {
  return view;
}

function validateRecipeResource<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  resource: RecipeResource
): void {
  if (resource instanceof GPUParameterBuffer) return;
  if (isGraphDataView(resource) || isGraphVectorView(resource)) {
    validateGraphViewsBelongToGraph('GPURecipePreparation', graph, [resource]);
  } else {
    const texture = resource instanceof GraphTextureView ? resource.texture : resource;
    validateRequirement(
      'GPURecipePreparation',
      texture.graph === graph,
      'textures must belong to the target graph'
    );
  }
}

/** Tracks only newly constructed preparation contributors, never caller resources. @internal */
export function registerRecipeContributor<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUCommandNodeProducer<Parameters>
): void {
  const context = recipeContexts.get(graph);
  if (
    context?.preparation &&
    'destroy' in contributor &&
    typeof contributor.destroy === 'function'
  ) {
    context.contributors.add(contributor as GPUCommandNodeProducer<Parameters> & {destroy(): void});
  }
}

/** Validate through the public parameter writer; upload only after complete declaration. @internal */
export function writeRecipeParameters<Parameters, Format extends GPUParameterFormat>(
  graph: GPUCommandGraph<Parameters>,
  parameters: GPUParameterBuffer<Format>,
  values: GPUParameterValues<Format>
): void {
  const context = recipeContexts.get(graph);
  if (!context) {
    parameters.write(values);
    return;
  }
  validateGPUParameterValues(parameters, values);
  if (!context.preparation) context.writes.push(() => parameters.write(values));
}

/** Captures consumed properties once; unrelated fields are never evaluated. */
function captureRecipeRecords<Value>(
  value: Value,
  copyView: (view: object) => object,
  dataDescriptors: RecipeDataDescriptors,
  matchesResource?: (value: object) => boolean,
  copies = new Map<object, unknown>()
): Value {
  if (!value || typeof value !== 'object') return value;
  if (
    // Only explicit reads reach the resource mapper in declared-descriptor mode, so consumed
    // structural views can supply getters while unconsumed metadata stays untouched.
    (['buffer', 'format', 'length', 'byteOffset', 'byteStride', 'rowByteLength'].every(
      field => field in value
    ) &&
      isGraphDataView(value)) ||
    (['format', 'length', 'data', 'chunks'].every(field => field in value) &&
      isGraphVectorView(value)) ||
    value instanceof GraphTextureHandle ||
    value instanceof GraphTextureView ||
    value instanceof GPUParameterBuffer ||
    matchesResource?.(value)
  ) {
    return copyView(value) as Value;
  }
  if (copies.has(value)) return copies.get(value) as Value;
  // A caller may spread a geometry fixture/owner into a port, including its backing buffers.
  // Their implementation state can contain native WebGPU accessors with receiver branding.
  // Preserve ownership and identity; only graph views above are mirrored into preparation.
  if (value instanceof Resource || value instanceof Device) return value;
  if (ArrayBuffer.isView(value)) return value;
  const target = Array.isArray(value) ? [] : Object.create(Object.getPrototypeOf(value));
  const captured = new Map<PropertyKey, unknown>();
  const descriptors = new Map<PropertyKey, PropertyDescriptor | undefined>();
  const membership = new Map<PropertyKey, boolean>();
  let keys: (string | symbol)[] | undefined;
  const read = (key: PropertyKey): unknown => {
    if (!captured.has(key)) captured.set(key, Reflect.get(value, key));
    return captured.get(key);
  };
  const map = (field: unknown): unknown =>
    captureRecipeRecords(field, copyView, dataDescriptors, matchesResource, copies);
  // The facade is independent of the source: frozen objects and JavaScript Proxies cannot
  // force later declarations to reread their properties or violate frozen-target invariants.
  const facade: object = new Proxy(target, {
    get(_target, key) {
      return map(read(key));
    },
    has(_target, key) {
      if (!membership.has(key)) membership.set(key, Reflect.has(value, key));
      return membership.get(key)!;
    },
    ownKeys() {
      keys ??= Reflect.ownKeys(value);
      return keys;
    },
    getOwnPropertyDescriptor(_target, key): PropertyDescriptor | undefined {
      if (Array.isArray(target) && key === 'length')
        return Reflect.getOwnPropertyDescriptor(target, key);
      if (!descriptors.has(key)) descriptors.set(key, Reflect.getOwnPropertyDescriptor(value, key));
      const descriptor = descriptors.get(key);
      if (!descriptor) return undefined;
      // Recipes that inspect status metadata can select the backing declaration without reading
      // or remapping it. The default retains effective values for existing Proxy-based callers.
      return 'value' in descriptor
        ? {
            configurable: true,
            enumerable: descriptor.enumerable,
            writable: true,
            value: dataDescriptors === 'declared' ? descriptor.value : Reflect.get(facade, key)
          }
        : {
            configurable: true,
            enumerable: descriptor.enumerable,
            get: (): unknown => Reflect.get(facade, key),
            set: undefined
          };
    },
    set: () => false
  });
  copies.set(value, facade);
  registerPreparedStatusRecord(facade, {source: value, read, map, dataDescriptors});
  return facade as Value;
}
