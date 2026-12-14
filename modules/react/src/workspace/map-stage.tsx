// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import type {Device} from '@luma.gl/core/api';
import * as React from 'react';
import {Analysis} from '../core/analysis';
import {toError} from '../core/resources';
import type {DeckMapViewport as DeckViewport} from '../map/deck';
import {MapInteractionScope} from '../map/interaction';
import {MapViewport, type MapViewportProps} from '../map/viewport';
import {acquireWorkspaceDevice} from './processing/gpu/device';

export type MapRenderer = 'auto' | 'canvas' | 'deck';
type DeckMap = {
  device: Device;
  Viewport: typeof DeckViewport;
  onDeviceChange(device: Device | null): void;
  onUnavailable(reason: Error): void;
};
type RendererState = {
  renderer: MapRenderer;
  attempt: number;
  deck?: DeckMap;
  initialized?: boolean;
  failure?: Error;
};

const RendererContext = React.createContext<RendererState | null>(null);

export function WorkspaceMapProvider({
  renderer = 'auto',
  children
}: {
  renderer?: MapRenderer;
  children: React.ReactNode;
}) {
  const enabled = renderer !== 'canvas';
  const [state, setState] = React.useState<RendererState>({renderer, attempt: 0});
  if (state.renderer !== renderer) {
    const restart = Boolean(state.failure) || enabled !== (state.renderer !== 'canvas');
    setState(restart ? {renderer, attempt: state.attempt + 1} : {...state, renderer});
  }
  const {attempt, failure} = state;

  React.useLayoutEffect(() => {
    if (!enabled || failure) return;
    const controller = new AbortController();
    const {signal} = controller;
    let lease: Awaited<ReturnType<typeof acquireWorkspaceDevice>> | undefined;

    function onDeviceChange(device: Device | null) {
      if (signal.aborted) return;
      setState(previous => ({...previous, initialized: Boolean(device)}));
    }

    function onUnavailable(reason: Error) {
      if (signal.aborted) return;
      close();
      setState(previous => ({renderer: previous.renderer, attempt, failure: reason}));
    }

    function onLoanRevoked() {
      onUnavailable(toError(lease?.signal.reason));
    }

    function close() {
      controller.abort();
      lease?.signal.removeEventListener('abort', onLoanRevoked);
      lease?.release();
    }

    async function initialize() {
      if (!globalThis.navigator?.gpu) throw new Error('WebGPU is unavailable in this browser.');
      lease = await acquireWorkspaceDevice(signal);
      if (signal.aborted) {
        lease.release();
        return;
      }
      lease.signal.addEventListener('abort', onLoanRevoked, {once: true});
      lease.signal.throwIfAborted();
      const {DeckMapViewport} = await import('../map/deck');
      if (signal.aborted) return;
      const device = lease.device;
      setState(previous => ({
        ...previous,
        deck: {
          device,
          Viewport: DeckMapViewport,
          onDeviceChange,
          onUnavailable
        }
      }));
    }

    void initialize().catch(reason => onUnavailable(toError(reason)));
    return close;
  }, [attempt, enabled, failure]);

  return (
    <Analysis device={state.deck?.device}>
      <RendererContext.Provider value={state}>{children}</RendererContext.Provider>
    </Analysis>
  );
}

export function MapStage({renderer, ...props}: MapViewportProps & {renderer?: MapRenderer}) {
  const state = React.useContext(RendererContext);
  return state ? (
    <RendererViewport {...props} />
  ) : (
    <WorkspaceMapProvider renderer={renderer}>
      <RendererViewport {...props} />
    </WorkspaceMapProvider>
  );
}

function RendererViewport({children, ...props}: MapViewportProps) {
  const {deck, renderer, initialized, failure} = React.useContext(RendererContext)!;
  const detail =
    failure?.message ||
    (renderer === 'canvas'
      ? 'Canvas was selected by the host.'
      : !deck
        ? 'Starting WebGPU…'
        : undefined);
  // The viewport handles share camera history, the active tool and committed sketch vertices.
  // Selection lives in the workspace and is passed to both viewports.
  return (
    <div
      style={{
        position: 'relative',
        display: 'grid',
        gridTemplateRows: 'minmax(0, 1fr)',
        flex: 1,
        minHeight: 0
      }}
    >
      <MapInteractionScope active={props.active}>
        {deck ? (
          <deck.Viewport
            {...props}
            captureTransientOverlays={false}
            onDeviceChange={deck.onDeviceChange}
            onUnavailable={deck.onUnavailable}
          >
            {children}
          </deck.Viewport>
        ) : (
          <MapViewport {...props}>{children}</MapViewport>
        )}
      </MapInteractionScope>
      <span
        role="status"
        aria-label="Map renderer"
        aria-atomic="true"
        title={detail}
        style={{
          position: 'absolute',
          bottom: 30,
          right: 8,
          padding: '2px 6px',
          background: '#ffffffec',
          color: '#253242',
          borderRadius: 4,
          fontSize: 11,
          zIndex: 1,
          maxWidth: 'min(70%, 340px)',
          overflow: 'hidden',
          textOverflow: 'ellipsis',
          whiteSpace: 'nowrap'
        }}
      >
        {initialized ? 'WebGPU' : deck ? 'Starting WebGPU…' : 'Canvas'}
        {detail && ' · ' + detail}
      </span>
    </div>
  );
}
