// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import {CompositeLayer, type Deck, type Layer, type OrthographicView} from '@deck.gl/core';
import type {CanvasContext, Device} from '@luma.gl/core/api';
import * as React from 'react';
import {useAnalysisContext} from '../../core/analysis';
import {AnalysisDeckGL, type AnalysisDeckGLProps} from '../../core/deck';
import {toError} from '../../core/resources';
import type {MapOverlay} from '../render';
import type {MapCamera, MapSize} from '../projection';
import {getDeckViews} from './camera';
import {getRootLayers, watchMapDevice} from './lifecycle';
import {createResidentLeases} from './resident';

type DeckMapRoot = Deck;
type SurfaceProps = {
  background: string;
  size: MapSize;
  camera: MapCamera;
  layers: Layer[];
  overlays: readonly MapOverlay[];
  split?: number;
  onDevice: (device: Device | null) => void;
  onDeck: (deck: DeckMapRoot | null) => void;
  frame: object;
  onFrame: (frame: object, deck: DeckMapRoot) => void;
  onUnavailable: (reason: Error) => void;
  layerFilter: NonNullable<AnalysisDeckGLProps<OrthographicView[]>['layerFilter']>;
};

type BoundaryProps = {children: React.ReactNode; onUnavailable: (reason: Error) => void};
export class DeckMapBoundary extends React.Component<BoundaryProps, {failed: boolean}> {
  override state = {failed: false};

  static getDerivedStateFromError() {
    return {failed: true};
  }

  override componentDidCatch(cause: unknown) {
    this.props.onUnavailable(toError(cause));
  }

  override render() {
    return this.state.failed ? null : this.props.children;
  }
}

export function DeckMapSurface({
  background,
  size,
  camera,
  split,
  layers,
  overlays,
  onDeck,
  frame,
  onFrame,
  onDevice,
  onUnavailable,
  layerFilter
}: SurfaceProps) {
  const {providedDevice} = useAnalysisContext();
  const [parent, setParent] = React.useState<HTMLDivElement | null>(null);
  const [mountedDevice, setMountedDevice] = React.useState<Device | null>(null);
  const [root, setRoot] = React.useState<{deck: DeckMapRoot; providedDevice: Device | null} | null>(
    null
  );
  const deck = React.useRef<DeckMapRoot | null>(null);
  const removeLossWatcher = React.useRef<(() => void) | undefined>(undefined);
  const residentLeases = React.useMemo(createResidentLeases, []);
  const leaseCommit = React.useRef(0);
  const templates = React.useRef(layers);
  React.useLayoutEffect(() => {
    templates.current = layers;
  }, [layers]);
  const managedContexts = React.useRef(
    new WeakMap<Device, {context: CanvasContext; commit: object}>()
  );

  React.useLayoutEffect(() => {
    if (!parent || !providedDevice) return;
    try {
      if (providedDevice.type !== 'webgpu' || providedDevice.isLost) {
        throw new Error('The workspace map requires a live WebGPU device.');
      }
      let context = providedDevice.canvasContext;
      const commit = {};
      if (!context) {
        // Give a compute-only provider a temporary default canvas on the same device.
        const canvas = parent.ownerDocument.createElement('canvas');
        context = providedDevice.createCanvasContext({canvas, alphaMode: 'premultiplied'});
        providedDevice.canvasContext = context;
        managedContexts.current.set(providedDevice, {context, commit});
      }
      const managed = managedContexts.current.get(providedDevice);
      if (managed?.context === context) managed.commit = commit;
      const canvas = context.htmlCanvas;
      if (!canvas) throw new Error('The workspace map requires an HTML canvas context.');
      if (canvas.isConnected && !parent.contains(canvas) && context.props.canvas) {
        throw new Error('The analysis device canvas is already mounted outside the workspace map.');
      }
      const previousParent = canvas.parentNode;
      const previousSibling = canvas.nextSibling;
      const moved = !parent.contains(canvas);
      if (moved) parent.appendChild(canvas);
      setMountedDevice(providedDevice);
      return () => {
        if (moved && canvas.parentNode === parent) {
          if (previousParent) {
            previousParent.insertBefore(
              canvas,
              previousSibling?.parentNode === previousParent ? previousSibling : null
            );
          } else canvas.remove();
        }
        if (managed?.context === context) {
          // The bridge finalizes its Deck instance in the same React commit.
          // A Strict Mode replay reclaims this context before the microtask.
          queueMicrotask(() => {
            if (managed.commit !== commit) return;
            managedContexts.current.delete(providedDevice);
            if (providedDevice.canvasContext === context) {
              providedDevice.canvasContext = null;
              context.destroy();
            } else if (providedDevice.canvasContext) {
              context.destroy();
            }
          });
        }
      };
    } catch (cause) {
      onUnavailable(toError(cause));
      return undefined;
    }
  }, [parent, providedDevice, onUnavailable]);

  React.useLayoutEffect(() => {
    try {
      residentLeases.update(overlays);
    } catch (cause) {
      onUnavailable(toError(cause));
    }
  }, [residentLeases, overlays, onUnavailable]);
  React.useLayoutEffect(() => {
    const commit = ++leaseCommit.current;
    return () => {
      queueMicrotask(() => {
        if (commit === leaseCommit.current) residentLeases.update([]);
      });
    };
  }, [residentLeases]);

  const changeDeck = React.useCallback(
    (next: DeckMapRoot | null) => {
      // Deck also reports the same root after a prop update. React runs child layout
      // effects first, so rebinding templates here would restore the previous frame
      // over the freshly committed layers and disconnect the device-loss watcher.
      if (next === deck.current) return;
      removeLossWatcher.current?.();
      removeLossWatcher.current = undefined;
      deck.current = next;
      onDeck(next);
      if (!next) {
        setRoot(null);
        onDevice(null);
        return;
      }
      // During a root replay the constructor can see descriptors from the previous
      // commit. Replace them before the bridge's asynchronous device handoff.
      next.setProps({layers: getRootLayers(next, templates.current)});
      setRoot({deck: next, providedDevice});
    },
    [onDeck, onDevice, providedDevice]
  );

  const initializeDevice = React.useCallback(
    (next: Device) => {
      removeLossWatcher.current?.();
      removeLossWatcher.current = watchMapDevice(next, onUnavailable);
      onDevice(next);
    },
    [onDevice, onUnavailable]
  );
  const activeRoot = root?.providedDevice === providedDevice ? root.deck : null;
  const activeLayers = React.useMemo(
    () => (activeRoot ? getRootLayers(activeRoot, layers) : []),
    [activeRoot, layers]
  );
  const afterRender = React.useCallback(() => {
    if (!activeRoot || activeRoot !== deck.current || !activeLayers.length) return;
    if (activeLayers.every(layer => isLayerReady(layer, onUnavailable))) {
      onFrame(frame, activeRoot);
    }
  }, [activeLayers, activeRoot, frame, onFrame, onUnavailable]);

  const clips = React.useMemo(() => getDeckViews(size, split), [size, split]);
  const viewState = React.useMemo(() => clips.viewState(camera), [clips, camera]);
  const requestedRatio = Math.min(2, globalThis.devicePixelRatio || 1);
  return (
    <div ref={setParent} aria-hidden="true" className="gis-deck-surface" style={{background}}>
      {parent && (!providedDevice || providedDevice === mountedDevice) && (
        <AnalysisDeckGL<OrthographicView[]>
          parent={parent}
          width={providedDevice ? null : '100%'}
          height={providedDevice ? null : '100%'}
          useDevicePixels={providedDevice?.canvasContext?.props.useDevicePixels ?? requestedRatio}
          views={clips.views}
          viewState={viewState}
          controller={false}
          layers={activeLayers}
          layerFilter={layerFilter}
          onAfterRender={afterRender}
          onDeckChange={changeDeck}
          onDeviceInitialized={initializeDevice}
          onError={onUnavailable}
        />
      )}
    </div>
  );
}

function isLayerReady(layer: Layer, onUnavailable: (reason: Error) => void): boolean {
  if (!layer.isLoaded) return false;
  if (layer.props.pickable) return true;
  if (layer instanceof CompositeLayer) {
    return layer.getSubLayers().every(child => isLayerReady(child, onUnavailable));
  }
  return layer.getModels().every(model => {
    const status = model.pipeline.linkStatus;
    if (status === 'error') {
      onUnavailable(new Error(`The workspace map could not render ${layer.id}.`));
    } else if (status === 'pending') {
      // Validation may finish after Deck has reset its ordinary redraw flags.
      layer.setNeedsRedraw();
    }
    return status === 'success';
  });
}
