// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import * as React from 'react';
import {
  equalPipelineKeys,
  getPipelineKeys,
  IDLE,
  PipelineRuntime,
  type Pipeline,
  type PipelineMode,
  type PipelineObserver,
  type PipelineSnapshot
} from './pipeline';

type AnalysisContextValue = {
  runtime: PipelineRuntime | null;
  providedDevice: Device | null;
  attachDevice: (device: Device | null) => void;
};

const AnalysisContext = React.createContext<AnalysisContextValue | null>(null);

export type AnalysisProps = {
  /** A caller-owned device. Omit to borrow the device attached by a Deck bridge. */
  device?: Device | null;
  children?: React.ReactNode;
};

/** Scope shared analysis sessions to a device and component tree. */
export function Analysis({device, children}: AnalysisProps) {
  const [initializedDevice, attachDevice] = React.useState<Device | null>(null);
  // The renderer keeps its attachment even while an explicit device takes precedence.
  const activeDevice = device ?? initializedDevice;
  const runtime = React.useMemo(
    () => (activeDevice ? new PipelineRuntime(activeDevice) : null),
    [activeDevice]
  );
  const value = React.useMemo(
    () => ({
      runtime,
      attachDevice,
      providedDevice: device ?? null
    }),
    [runtime, device]
  );
  return <AnalysisContext.Provider value={value}>{children}</AnalysisContext.Provider>;
}

/** Read the analysis context when a host can also run without a provider. */
export function useOptionalAnalysisContext(): AnalysisContextValue | null {
  return React.useContext(AnalysisContext);
}

export function useAnalysisContext(): AnalysisContextValue {
  const value = useOptionalAnalysisContext();
  if (!value) throw new Error('Analysis hooks must be used inside <Analysis>.');
  return value;
}

/** Read the current borrowed device, or null before initialization. */
export function useAnalysisDevice(): Device | null {
  return useAnalysisContext().runtime?.device ?? null;
}

/** Record the renderer's device even under an explicit override. Detach with null on teardown. */
export function useAttachDevice() {
  return useAnalysisContext().attachDevice;
}

export type PipelineOptions = {
  /** Manual observers can see shared results but only start work when run() is called. */
  mode?: PipelineMode;
  /** Disabled observers release their subscription and expose idle state. */
  enabled?: boolean;
};

export type PipelineState<Output> = PipelineSnapshot<Output> & {
  /** Request an updated snapshot, including after a failure. */
  run(): void;
};

function getIdle() {
  return IDLE;
}

function ignore() {}

const inactiveObserver = {getSnapshot: getIdle, subscribe: () => ignore, run: ignore};

/**
 * Subscribe to a shared computation. Setup and input keys use Object.is per item.
 * Change a key-bearing field by rendering with the new key. Use run() to refresh contents
 * behind a stable handle. Changing inputs can reuse the session when the setup key stays equal.
 */
export function usePipeline<Setup, Input, Output>(
  pipeline: Pipeline<Setup, Input, Output>,
  setup: Setup,
  input: Input,
  {mode = 'onChange', enabled = true}: PipelineOptions = {}
): PipelineState<Output> {
  const {runtime} = useAnalysisContext();
  const keys = runtime && enabled ? getPipelineKeys(pipeline, setup, input) : null;
  const committed = React.useRef<{
    runtime: PipelineRuntime;
    mode: PipelineMode;
    keys: NonNullable<typeof keys>;
    observer: PipelineObserver<Setup, Input, Output>;
  } | null>(null);
  let selection = null;
  if (runtime && keys) {
    const previous = committed.current;
    selection =
      previous?.runtime === runtime &&
      previous.mode === mode &&
      equalPipelineKeys(previous.keys, keys)
        ? previous
        : {
            runtime,
            mode,
            keys,
            observer: runtime.observe(pipeline, setup, input, mode, {keys, layoutManaged: true})
          };
  }
  // Commit the selection and values together. An interrupted render only holds its local observer.
  React.useLayoutEffect(() => {
    committed.current = selection;
    selection?.observer.update(setup, input);
  }, [selection, setup, input]);
  const activeObserver = selection?.observer;
  React.useLayoutEffect(() => activeObserver?.activate(), [activeObserver]);
  const observer = activeObserver ?? inactiveObserver;
  const snapshot = React.useSyncExternalStore<PipelineSnapshot<Output>>(
    observer.subscribe,
    observer.getSnapshot,
    getIdle
  );
  return React.useMemo(() => ({...snapshot, run: observer.run}), [snapshot, observer]);
}

export type AnalysisPipelineProps<Setup, Input, Output> = PipelineOptions & {
  pipeline: Pipeline<Setup, Input, Output>;
  setup: Setup;
  input: Input;
  children(state: PipelineState<Output>): React.ReactNode;
};

/** Render-prop form of usePipeline. Children receive handles to live outputs. */
export function AnalysisPipeline<Setup, Input, Output>({
  pipeline,
  setup,
  input,
  children,
  ...options
}: AnalysisPipelineProps<Setup, Input, Output>) {
  return <>{children(usePipeline(pipeline, setup, input, options))}</>;
}
