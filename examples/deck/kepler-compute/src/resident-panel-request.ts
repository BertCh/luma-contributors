// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createContext,
  useContext,
  useLayoutEffect,
  useMemo,
  useState,
  useSyncExternalStore
} from 'react';
import type {Device} from '@luma.gl/core';
import {createAnalysisRunIdentity} from './analysis-run-identity';

type ViewDevice = Pick<Device, 'isLost' | 'lost'>;
type Subscribe = (listener: () => void) => () => void;

/** One lifetime per mounted map view and Deck generation, even when views share compute. */
export class ResidentPanelView {
  private mounted = true;
  private device?: ViewDevice;
  private revision = 0;
  private readonly listeners = new Set<() => void>();

  readonly getRevision = () => this.revision;
  readonly subscribe: Subscribe = listener => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  isCurrent(revision = this.revision): boolean {
    return this.mounted && revision === this.revision && !this.device?.isLost;
  }

  bindDevice(device: ViewDevice): void {
    if (!this.mounted || this.device === device) return;
    this.device = device;
    this.advanceRevision();
    // The device may outlive a closed view. Its loss promise must not retain the view.
    const viewReference = new WeakRef(this);
    void device.lost.then(() => {
      const view = viewReference.deref();
      if (view?.mounted && view.device === device) view.advanceRevision();
    });
  }

  mount(): void {
    if (this.mounted) return;
    this.mounted = true;
    this.advanceRevision();
  }

  dispose(): void {
    if (!this.mounted) return;
    this.mounted = false;
    this.advanceRevision();
  }

  private advanceRevision(): void {
    this.revision++;
    this.listeners.forEach(listener => listener());
  }
}

export const ResidentPanelViewContext = createContext<ResidentPanelView | null>(null);

const subscribeToStaticPanel = () => () => {};
const getInitialViewRevision = () => 0;

type PanelResponse<Value> = {value: Value; error?: never} | {value?: never; error: string};

/** Gate settlement and rendering by the committed source, request and view lifetime. */
export function useResidentPanelRequest<Value>(options: {
  source: object | undefined;
  subscribe?: Subscribe;
  getRevision: () => string;
  requestKey: string;
  read: () => Promise<Value>;
}): {response?: PanelResponse<Value>; viewAvailable: boolean; viewRevision: number} {
  const {source, subscribe, getRevision, requestKey, read} = options;
  const view = useContext(ResidentPanelViewContext);
  const sourceRevision = useSyncExternalStore(
    subscribe ?? subscribeToStaticPanel,
    getRevision,
    getRevision
  );
  const viewRevision = useSyncExternalStore(
    view?.subscribe ?? subscribeToStaticPanel,
    view?.getRevision ?? getInitialViewRevision,
    view?.getRevision ?? getInitialViewRevision
  );
  const viewAvailable = view?.isCurrent(viewRevision) ?? true;
  const request = useMemo(
    () => Symbol(),
    [source, sourceRevision, requestKey, view, viewRevision, viewAvailable]
  );
  const [settled, setSettled] = useState<{
    request: typeof request;
    response: PanelResponse<Value>;
  }>();
  useLayoutEffect(() => {
    if (!source || !viewAvailable) return;
    const controller = new AbortController();
    const identity = createAnalysisRunIdentity({
      signal: controller.signal,
      getRuntime: () => source,
      getRevisionKey: getRevision,
      isCurrent: () => getRevision() === sourceRevision && (view?.isCurrent(viewRevision) ?? true)
    });
    // Defer starting GPU work until after the commit and layout cleanups.
    void Promise.resolve().then(async () => {
      if (!identity.isCurrent()) return;
      try {
        const value = await read();
        if (identity.isCurrent()) setSettled({request, response: {value}});
      } catch (failure) {
        if (identity.isCurrent()) {
          const error = failure instanceof Error ? failure.message : String(failure);
          setSettled({request, response: {error}});
        }
      }
    });
    return () => controller.abort();
  }, [request]);
  return {
    response: settled?.request === request ? settled.response : undefined,
    viewAvailable,
    viewRevision
  };
}
