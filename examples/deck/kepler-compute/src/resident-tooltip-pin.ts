// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ResidentPanelView} from './resident-panel-request';

export type ResidentTooltipPinTarget = {
  datasetId: string;
  datasetRevision: number;
  layerId: string;
  layerType: string;
  layerIndex: number;
  sourceRowIndex: number;
};

export type ResidentTooltipPin = Pick<
  ResidentTooltipPinTarget,
  'datasetId' | 'datasetRevision' | 'layerId' | 'sourceRowIndex'
> & {
  view: ResidentPanelView;
  getRevision(): string | null;
};

type LivePinTarget = {source: object; revision: string; clusterGeneration?: object};

/** Tracks the current comparison pin while keeping Deck picks and dataset owners weak. */
export class ResidentTooltipPins {
  private pin?: ResidentTooltipPin;
  private unsubscribe?: () => void;
  private revalidateCurrent?: () => void;

  constructor(
    private readonly host: {
      getClicked(): unknown;
      clearClicked(): void;
      resolve(target: ResidentTooltipPinTarget): LivePinTarget | undefined;
      subscribe(listener: () => void): () => void;
    }
  ) {}

  get current(): ResidentTooltipPin | undefined {
    return this.pin;
  }

  readonly revalidate = (): void => this.revalidateCurrent?.();

  clear(): void {
    this.pin = undefined;
    this.revalidateCurrent = undefined;
    this.unsubscribe?.();
    this.unsubscribe = undefined;
  }

  capture(
    target: ResidentTooltipPinTarget,
    view: ResidentPanelView,
    clicked: object,
    renderedClusterGeneration?: unknown
  ): void {
    this.clear();
    const live = this.host.resolve(target);
    if (!live || !view.isCurrent()) return;
    if (
      target.layerType === 'cluster' &&
      (!live.clusterGeneration || live.clusterGeneration !== renderedClusterGeneration)
    )
      return;

    const clickedReference = new WeakRef(clicked);
    const sourceReference = new WeakRef(live.source);
    const clusterReference = live.clusterGeneration && new WeakRef(live.clusterGeneration);
    const viewRevision = view.getRevision();
    const pin: ResidentTooltipPin = {
      ...target,
      view,
      getRevision: () => {
        const liveClick = clickedReference.deref();
        if (
          this.pin !== pin ||
          !liveClick ||
          this.host.getClicked() !== liveClick ||
          !view.isCurrent(viewRevision)
        )
          return null;
        const current = this.host.resolve(target);
        if (!current || current.source !== sourceReference.deref()) return null;
        if (
          clusterReference &&
          (!current.clusterGeneration || current.clusterGeneration !== clusterReference.deref())
        )
          return null;
        return current.revision;
      }
    };
    this.pin = pin;
    const retireIfStale = () => {
      if (this.pin !== pin || pin.getRevision() !== null) return;
      this.clear();
      // Kepler also retains the native click. Clear it after the current store notification.
      queueMicrotask(() => {
        const staleClick = clickedReference.deref();
        if (!this.pin && staleClick && this.host.getClicked() === staleClick)
          this.host.clearClicked();
      });
    };
    this.revalidateCurrent = retireIfStale;
    const unsubscribeView = view.subscribe(retireIfStale);
    const unsubscribeHost = this.host.subscribe(retireIfStale);
    this.unsubscribe = () => {
      unsubscribeView();
      unsubscribeHost();
    };
  }
}
