// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {log, type Device} from '@luma.gl/core/api';
import {rollbackResources, toError} from './resources';

/**
 * A reusable computation on one borrowed device. The session owns its resources.
 * A result can borrow fixed output buffers until the next run() or destroy().
 */
export type PipelineSession<Input, Output> = {
  run(input: Input): Output | Promise<Output>;
  destroy(): void;
};

/** A shareable description. Allocate resources only in create(), never in the definition. */
export type Pipeline<Setup, Input, Output> = {
  create(
    device: Device,
    setup: Setup
  ): PipelineSession<Input, Output> | Promise<PipelineSession<Input, Output>>;
  /** List every structural dependency, e.g. [geometry, criterion]. Defaults to [setup]. */
  setupKey?(setup: Setup): readonly unknown[];
  /** List bindings and scalar values that affect one run. Defaults to [input]. */
  inputKey?(input: Input): readonly unknown[];
};

/** Define once at module scope. Outside React, call create(), then run() and finally destroy(). */
export function definePipeline<Setup, Input, Output>(
  pipeline: Pipeline<Setup, Input, Output>
): Pipeline<Setup, Input, Output> {
  return pipeline;
}

export type PipelineMode = 'onChange' | 'manual';

export type PipelineSnapshot<Output> =
  | {status: 'idle' | 'pending'; result: undefined; error: undefined}
  | {status: 'ready'; result: Output; error: undefined}
  | {status: 'error'; result: undefined; error: Error};

export const IDLE: PipelineSnapshot<never> = {status: 'idle', result: undefined, error: undefined};

export class AnalysisDeviceLostError extends Error {
  override readonly name = 'AnalysisDeviceLostError' as const;

  constructor(message?: string) {
    super(message ? `Analysis device lost: ${message}` : 'Analysis device lost');
  }
}

// A device can outlive many providers. Keep a single promise callback, with only
// currently subscribed queues registered for loss notifications.
type DeviceWatch = {
  error?: AnalysisDeviceLostError;
  listeners: Set<(error: AnalysisDeviceLostError) => void>;
};
const watches = new WeakMap<Device, DeviceWatch>();

function recordDeviceLoss(watch: DeviceWatch, error: AnalysisDeviceLostError) {
  if (watch.error) return;
  watch.error = error;
  for (const notify of watch.listeners) notify(error);
  watch.listeners.clear();
}

function getDeviceWatch(device: Device) {
  let watch = watches.get(device);
  if (!watch) {
    const active: DeviceWatch = {listeners: new Set()};
    watches.set(device, active);
    watch = active;
    device.lost?.then(info => recordDeviceLoss(active, new AnalysisDeviceLostError(info.message)));
  }
  if (device.isLost && !watch.error) recordDeviceLoss(watch, new AnalysisDeviceLostError());
  return watch;
}

type PipelineKeys = {setupKey: readonly unknown[]; inputKey: readonly unknown[]};

function getSetupKey<Setup, Input, Output>(
  pipeline: Pipeline<Setup, Input, Output>,
  setup: Setup
): readonly unknown[] {
  return [pipeline, ...(pipeline.setupKey?.(setup) ?? [setup])];
}

export function getPipelineKeys<Setup, Input, Output>(
  pipeline: Pipeline<Setup, Input, Output>,
  setup: Setup,
  input: Input
): PipelineKeys {
  return {
    setupKey: getSetupKey(pipeline, setup),
    inputKey: [...(pipeline.inputKey?.(input) ?? [input])]
  };
}

function equalKey(left: readonly unknown[], right: readonly unknown[]): boolean {
  return left.length === right.length && left.every((part, index) => Object.is(part, right[index]));
}

export function equalPipelineKeys(left: PipelineKeys, right: PipelineKeys): boolean {
  return equalKey(left.setupKey, right.setupKey) && equalKey(left.inputKey, right.inputKey);
}

type SessionStorage<Input, Output> = {
  entry?: {
    session: PipelineSession<Input, Output>;
    setupMatches: () => boolean;
  };
  tail: Promise<void>;
};

type RunRequest<Input, Output> = {
  input: Input;
  checkKeys(): void;
  setupMatches(): boolean;
  create(): ReturnType<Pipeline<unknown, Input, Output>['create']>;
};

function isSetupCurrent(setupMatches: () => boolean): boolean {
  try {
    return setupMatches();
  } catch {
    // An invalidated setup may no longer be readable by its key extractor.
    return false;
  }
}

/** One queue per live input. Compiled graphs and their output buffers are often mutable. */
class ExecutionQueue<Input, Output> {
  private storage: SessionStorage<Input, Output> = {tail: Promise.resolve()};
  private retired = false;
  private removeDeviceListener?: () => void;
  readonly listeners = new Set<() => void>();
  snapshot: PipelineSnapshot<Output> = IDLE;

  constructor(
    private readonly device: Device,
    readonly keys: PipelineKeys
  ) {
    const watch = getDeviceWatch(device);
    const lose = (error: AnalysisDeviceLostError) => {
      this.dispose();
      this.publish({status: 'error', result: undefined, error});
    };
    if (watch.error) {
      lose(watch.error);
    } else {
      watch.listeners.add(lose);
      this.removeDeviceListener = () => watch.listeners.delete(lose);
    }
  }

  private report(cause: unknown) {
    const error = toError(cause);
    try {
      this.device.reportError?.(error, this)();
    } catch (reportingError) {
      log.error('Analysis error reporting failed', error, reportingError)();
    }
  }

  private publish(snapshot: PipelineSnapshot<Output>) {
    this.snapshot = snapshot;
    // A synchronous render may replace its subscription during notification.
    for (const notify of [...this.listeners]) {
      if (this.listeners.has(notify)) {
        try {
          notify();
        } catch (cause) {
          this.report(cause);
        }
      }
    }
  }

  checkDevice(): boolean {
    if (!this.retired && this.device.isLost) getDeviceWatch(this.device);
    return !this.retired;
  }

  private destroySession(storage: SessionStorage<Input, Output>) {
    const {entry} = storage;
    delete storage.entry;
    try {
      entry?.session.destroy();
    } catch (cause) {
      this.report(cause);
    }
  }

  run(getRequest: () => RunRequest<Input, Output>): void {
    if (!this.checkDevice()) return;
    const pending = {status: 'pending', result: undefined, error: undefined} as const;
    const current = () => {
      if (!this.checkDevice() || this.snapshot !== pending) return false;
      if (!this.listeners.size) {
        // A listener arriving before the release sweep can start a fresh generation.
        this.snapshot = IDLE;
        return false;
      }
      return true;
    };
    // Give the release sweep a chance to pass on an unclaimed session before work begins.
    queueMicrotask(() => {
      if (!current()) return;
      const storage = this.storage;
      const execute = async () => {
        if (!current()) return;
        try {
          const request = getRequest();
          request.checkKeys();
          if (storage.entry && !isSetupCurrent(storage.entry.setupMatches)) {
            this.destroySession(storage);
          }
          if (!current()) return;
          if (!storage.entry) {
            const session = await request.create();
            try {
              request.checkKeys();
            } catch (cause) {
              rollbackResources('Analysis pipeline', [session], cause);
            }
            storage.entry = {session, setupMatches: request.setupMatches};
          }
          if (!current()) return;
          const {session, setupMatches} = storage.entry;
          const result = await session.run(request.input);
          if (!current()) return;
          if (!isSetupCurrent(setupMatches)) {
            this.destroySession(storage);
            throw new Error('Analysis pipeline session setup key changed during execution');
          }
          request.checkKeys();
          this.publish({status: 'ready', result, error: undefined});
        } catch (cause) {
          if (current()) this.publish({status: 'error', result: undefined, error: toError(cause)});
        }
      };
      storage.tail = storage.tail.then(execute, execute).catch(cause => this.report(cause));
    });
    this.publish(pending);
  }

  private retire(): boolean {
    if (this.retired) return false;
    this.retired = true;
    this.removeDeviceListener?.();
    return true;
  }

  dispose(): void {
    if (!this.retire()) return;
    const {storage} = this;
    const destroy = () => this.destroySession(storage);
    void storage.tail.then(destroy, destroy);
  }

  reuseStorage(previous: ExecutionQueue<Input, Output>): boolean {
    if (this.retired || !previous.retire()) return false;
    this.storage = previous.storage;
    return true;
  }
}

export type PipelineObserver<Setup, Input, Output> = {
  activate(): () => void;
  getSnapshot(): PipelineSnapshot<Output>;
  run(): void;
  subscribe(notify: () => void): () => void;
  update(setup: Setup, input: Input): void;
};

/**
 * One registry per provider and device. Observing is pure. Only a committed subscription
 * can acquire a session or enqueue work. Dropped React renders therefore cost no GPU work.
 */
export class PipelineRuntime {
  private readonly queues = new Set<ExecutionQueue<unknown, unknown>>();
  private readonly released = new Set<ExecutionQueue<unknown, unknown>>();
  private readonly fresh = new Set<ExecutionQueue<unknown, unknown>>();

  constructor(readonly device: Device) {}

  private releaseQueue(queue: ExecutionQueue<unknown, unknown>) {
    if (!this.released.size) {
      queueMicrotask(() => {
        for (const released of this.released) {
          if (released.listeners.size || !this.queues.delete(released)) continue;
          for (const fresh of this.fresh) {
            if (
              fresh.listeners.size &&
              equalKey(fresh.keys.setupKey, released.keys.setupKey) &&
              fresh.reuseStorage(released)
            ) {
              this.fresh.delete(fresh);
              break;
            }
          }
          released.dispose();
        }
        this.released.clear();
        this.fresh.clear();
      });
    }
    this.released.add(queue);
  }

  observe<Setup, Input, Output>(
    pipeline: Pipeline<Setup, Input, Output>,
    setup: Setup,
    input: Input,
    mode: PipelineMode,
    {
      keys = getPipelineKeys(pipeline, setup, input),
      layoutManaged = false
    }: {
      keys?: PipelineKeys;
      layoutManaged?: boolean;
    } = {}
  ): PipelineObserver<Setup, Input, Output> {
    const findQueue = () => {
      for (const entry of this.queues) {
        // The first setup key element is the identity of the typed pipeline.
        if (equalPipelineKeys(entry.keys, keys)) return entry as ExecutionQueue<Input, Output>;
      }
      return undefined;
    };
    let registered: ExecutionQueue<Input, Output> | undefined;
    let registrations = 0;
    let hasSubscribed = false;
    let requested = false;
    let active = !layoutManaged;
    let requestBeforeActivation = false;
    let values = {setup, input};
    const keysMatch = (current: typeof values) =>
      equalPipelineKeys(getPipelineKeys(pipeline, current.setup, current.input), keys);
    const getRequest = (): RunRequest<Input, Output> => {
      const {setup, input} = values;
      const setupMatches = () => equalKey(getSetupKey(pipeline, setup), keys.setupKey);
      return {
        input,
        checkKeys() {
          if (!setupMatches() || !equalKey(pipeline.inputKey?.(input) ?? [input], keys.inputKey)) {
            throw new Error('Analysis pipeline setup or input key changed during execution');
          }
        },
        setupMatches,
        create: () => pipeline.create(this.device, setup)
      };
    };

    const run = () => {
      if (!active) {
        // A descendant's layout effect may precede activation. Honor requests that
        // reach activation during this commit, and drop callbacks from retired trees.
        if (!requestBeforeActivation) {
          requestBeforeActivation = true;
          queueMicrotask(() => {
            requestBeforeActivation = false;
          });
        }
        return;
      }
      if (!registered) {
        if (layoutManaged || !hasSubscribed) requested = true;
        return;
      }
      if (registered.checkDevice() && keysMatch(values)) registered.run(getRequest);
    };

    return {
      activate: () => {
        active = true;
        if (requestBeforeActivation) {
          requestBeforeActivation = false;
          run();
        }
        return () => {
          active = false;
          requested = false;
        };
      },
      getSnapshot: () => (registered ?? findQueue())?.snapshot ?? IDLE,
      update: (setup, input) => {
        values = {setup, input};
      },
      run,
      subscribe: notify => {
        let queue = registered ?? findQueue();
        // User key extractors may throw. Validate before installing a listener.
        const start =
          active &&
          (requested || (mode === 'onChange' && (!queue || queue.snapshot.status === 'idle')));
        const shouldRun = start && keysMatch(values);
        if (!queue) {
          queue = new ExecutionQueue<Input, Output>(this.device, keys);
          this.queues.add(queue);
          if (this.released.size) this.fresh.add(queue);
        }
        registered = queue;
        registrations++;
        hasSubscribed = true;
        // Separate subscriptions may use the same callback, including during replay.
        const listener = () => notify();
        queue.listeners.add(listener);
        requested = false;
        if (queue.checkDevice() && shouldRun) queue.run(getRequest);

        return () => {
          if (!queue.listeners.delete(listener)) return;
          if (--registrations === 0) registered = undefined;
          // React re-subscribes in the same commit on an input change or Strict Mode replay.
          if (!queue.listeners.size) this.releaseQueue(queue);
        };
      }
    };
  }
}
