// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck, log, type View} from '@deck.gl/core';
import {DeckGL, type DeckGLProps} from '@deck.gl/react';
import {Adapter, type Device} from '@luma.gl/core/api';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import * as React from 'react';
import {useAnalysisContext} from './analysis';
import {destroyResources, toError, type OwnedResource} from './resources';

type RetainAnalysis = () => () => void;
type DeckLease = {retain?: RetainAnalysis};

export type AnalysisDeckGLProps<Views extends View | View[] | null = null> = Omit<
  DeckGLProps<Views>,
  'gl' | '_canvases'
> & {
  /** Ask Deck to keep rendering even when its props and camera stay still. */
  animate?: boolean;
  /**
   * Pass a stable result.retain when the host may retire its owner before Deck consumes its
   * children or layers. Keep the result live through the host React commit. This lease
   * lasts until a replacement commits in Deck's React root or the bridge unmounts.
   */
  retainAnalysis?: RetainAnalysis;
};

type DeckRoot = {
  generation: number;
  borrowedDevice: Device | null;
  initializedDevice: Device | null;
};

/** Route caller-owned devices through Deck's cancellable asynchronous startup path. */
class BorrowedWebGPUAdapter extends Adapter {
  readonly type = 'webgpu';

  constructor(
    private readonly device: Device,
    private readonly beforeHandoff: (device: Device) => void
  ) {
    super();
  }

  isSupported() {
    return true;
  }

  isDeviceHandle(handle: unknown) {
    return handle === this.device.handle;
  }

  async attach(handle: unknown) {
    if (!this.isDeviceHandle(handle)) {
      throw new Error('AnalysisDeckGL cannot attach a different WebGPU device.');
    }
    return this.create();
  }

  async create() {
    // Let the mount commit finish before saving host state for Deck's asynchronous binding.
    await Promise.resolve();
    if (this.device.isLost)
      throw new Error('AnalysisDeckGL cannot initialize a lost WebGPU device.');
    this.beforeHandoff(this.device);
    return this.device;
  }
}

type StyleValue = readonly [value: string, priority: string];
type CanvasStyleLease = {original: StyleValue; requested: StyleValue; applied: StyleValue};
type CursorLease = {
  target: HTMLElement;
  requested: string;
  original: StyleValue;
  applied: StyleValue;
};

function readStyle(style: CSSStyleDeclaration, property: string): StyleValue {
  return [style.getPropertyValue(property), style.getPropertyPriority(property)];
}

function sameStyle(first: StyleValue, second: StyleValue) {
  return first[0] === second[0] && first[1] === second[1];
}

function restoreCanvasStyle(
  style: CSSStyleDeclaration,
  property: string,
  lease: Pick<CanvasStyleLease, 'original' | 'applied'>
) {
  if (sameStyle(readStyle(style, property), lease.applied)) {
    style.setProperty(property, ...lease.original);
  }
}

function resolveCanvasStyles(canvas: HTMLCanvasElement, props: Partial<CSSStyleDeclaration>) {
  // Let CSSOM normalize shorthands and priorities without touching the borrowed canvas.
  const createStyle = () => canvas.ownerDocument.createElement('span').style;
  const declarations = createStyle();
  const cleared = new Set<string>();
  let clearing: CSSStyleDeclaration | undefined;
  for (const [name, value] of Object.entries(props)) {
    if (typeof value !== 'string') continue;
    if (name === 'cssText') {
      declarations.cssText = value;
      cleared.clear();
      continue;
    }
    const property = name.startsWith('--')
      ? name
      : (name === 'cssFloat'
          ? 'float'
          : name.replace(/[A-Z]/g, letter => `-${letter.toLowerCase()}`)
        ).replace(/^(ms|webkit)-/, '-$&');
    if (!value) {
      // Resolve a cleared shorthand into the same longhands as an assigned value.
      clearing ??= createStyle();
      clearing.cssText = '';
      clearing.setProperty(property, 'initial');
      for (const longhand of Array.from(clearing)) cleared.add(longhand);
    }
    declarations.setProperty(property, value);
  }
  const resolved = new Map<string, StyleValue>();
  for (const property of cleared) resolved.set(property, ['', '']);
  for (const property of Array.from(declarations)) {
    resolved.set(property, readStyle(declarations, property));
  }
  return resolved;
}

function useBorrowedCanvasStyles(
  canvas: HTMLCanvasElement | undefined,
  declarations: Partial<CSSStyleDeclaration>
) {
  const [leases] = React.useState(() => new Map<string, CanvasStyleLease>());
  React.useLayoutEffect(() => {
    if (!canvas) return;
    return () => {
      for (const [property, lease] of leases) restoreCanvasStyle(canvas.style, property, lease);
      leases.clear();
    };
  }, [canvas, leases]);
  React.useLayoutEffect(() => {
    if (!canvas) return;
    const style = canvas.style;
    const requested = resolveCanvasStyles(canvas, declarations);
    for (const [property, lease] of leases) {
      const next = requested.get(property);
      if (next && sameStyle(lease.requested, next)) {
        // Unrelated bridge updates leave host edits to this property alone.
        requested.delete(property);
      } else {
        restoreCanvasStyle(style, property, lease);
        leases.delete(property);
      }
    }
    for (const [property, value] of requested) {
      const original = readStyle(style, property);
      style.setProperty(property, ...value);
      leases.set(property, {original, requested: value, applied: readStyle(style, property)});
    }
  }, [canvas, declarations, leases]);
}

function resolveCanvasDimension(value: string | number | null | undefined, styleValue?: string) {
  if (value === null || value === '') return styleValue;
  return typeof value === 'number' ? `${value}px` : (value ?? '100%');
}

function logDeckError(error: Error) {
  let message = 'AnalysisDeckGL could not describe an error.';
  let cause: unknown;
  try {
    const errorMessage = error.message;
    if (typeof errorMessage === 'string') message = errorMessage;
    cause = error.cause;
  } catch {
    // An Error subclass can throw while its message or cause is read.
  }
  log.error(message, cause)();
}

function releaseDeckLeases(leases: Map<DeckLease, (() => void) | undefined>, keepFrom?: DeckLease) {
  const resources: OwnedResource[] = [];
  for (const [lease, release] of leases) {
    if (lease === keepFrom) break;
    leases.delete(lease);
    if (release) resources.push({destroy: release});
  }
  try {
    destroyResources('AnalysisDeckGL', resources);
  } catch (cause) {
    logDeckError(toError(cause));
  }
}

function DeckLeaseCommit({commit}: {commit: () => void}) {
  React.useLayoutEffect(commit, [commit]);
  return null;
}

/**
 * One standalone Deck root per Analysis. Deck creates a WebGPU device unless the
 * application supplies its own WebGPU device with a default HTML canvas context.
 * Analysis borrows the rendering device for all computation.
 */
export function AnalysisDeckGL<Views extends View | View[] | null = null>(
  props: AnalysisDeckGLProps<Views>
) {
  const {providedDevice} = useAnalysisContext();
  const {device} = props;
  if (providedDevice && device && providedDevice !== device) {
    throw new Error('AnalysisDeckGL and Analysis must share the same device.');
  }

  const requestedDevice = device ?? providedDevice;
  const [root, setRoot] = React.useState<DeckRoot>(() => ({
    generation: 0,
    borrowedDevice: requestedDevice,
    initializedDevice: null
  }));
  if (
    requestedDevice &&
    requestedDevice !== root.borrowedDevice &&
    requestedDevice !== root.initializedDevice
  ) {
    // Deck replaces by ID and skips full finalization. A keyed root uses object identity
    // and runs normal teardown. Promoting the initialized device keeps the existing root.
    setRoot({
      generation: root.generation + 1,
      borrowedDevice: requestedDevice,
      initializedDevice: null
    });
  }

  const {generation, borrowedDevice} = root;
  const rememberDevice = React.useCallback(
    (initializedDevice: Device | null) => {
      setRoot(current =>
        current.generation === generation && current.initializedDevice !== initializedDevice
          ? {...current, initializedDevice}
          : current
      );
    },
    [generation]
  );

  return (
    <AnalysisDeckRoot
      {...props}
      key={generation}
      borrowedDevice={borrowedDevice}
      rememberDevice={rememberDevice}
    />
  );
}

function AnalysisDeckRoot<Views extends View | View[] | null>({
  animate,
  borrowedDevice,
  canvas,
  children,
  device: _device,
  deviceProps,
  getCursor,
  onDeviceInitialized,
  onDeckChange,
  onError,
  parent,
  rememberDevice,
  retainAnalysis,
  useDevicePixels,
  ...props
}: AnalysisDeckGLProps<Views> & {
  borrowedDevice: Device | null;
  rememberDevice(device: Device | null): void;
}) {
  const {attachDevice} = useAnalysisContext();
  const [failure, setFailure] = React.useState<Error | null>(null);
  const [placement, setPlacement] = React.useState<'host' | 'bridge' | null>(null);
  const wrapper = React.useRef<HTMLDivElement>(null);
  const activeDeck = React.useRef<Deck | null>(null);
  const cursorLease = React.useRef<CursorLease | null>(null);
  const initialized = React.useRef(false);
  const errorHandler = React.useRef(onError);
  const resizeHandler = React.useRef<{
    original: Device['props']['onResize'];
    installed?: Device['props']['onResize'];
  } | null>(null);
  const [committedLeases] = React.useState(() => new Map<DeckLease, (() => void) | undefined>());
  const leaseLifetime = React.useRef(0);
  const lease = React.useMemo<DeckLease>(() => ({retain: retainAnalysis}), [retainAnalysis]);
  const retainInHost = React.useCallback(() => {
    if (!committedLeases.has(lease) && (lease.retain || committedLeases.size)) {
      committedLeases.set(lease, lease.retain?.());
    }
  }, [committedLeases, lease]);
  const acknowledgeInDeck = React.useCallback(() => {
    if (committedLeases.has(lease)) releaseDeckLeases(committedLeases, lease);
  }, [committedLeases, lease]);
  React.useLayoutEffect(() => {
    const lifetime = ++leaseLifetime.current;
    return () => {
      // Native teardown runs in this commit. A Strict Mode replay keeps the same leases.
      queueMicrotask(() => {
        if (leaseLifetime.current === lifetime) releaseDeckLeases(committedLeases);
      });
    };
  }, [committedLeases]);

  if (borrowedDevice && borrowedDevice.type !== 'webgpu') {
    throw new Error('AnalysisDeckGL requires a WebGPU device.');
  }
  const borrowedContext = borrowedDevice?.canvasContext;
  const borrowedCanvas = borrowedContext?.htmlCanvas;
  if (borrowedDevice && !borrowedCanvas) {
    throw new Error(
      'AnalysisDeckGL requires a default HTML canvas context. Create the device with createCanvasContext: {canvas}.'
    );
  }
  if (borrowedCanvas && canvas && typeof canvas !== 'string' && canvas !== borrowedCanvas) {
    throw new Error('AnalysisDeckGL canvas must be the device’s default canvas.');
  }

  const hasWrapper = Boolean(borrowedCanvas && !parent);
  React.useLayoutEffect(() => {
    if (!borrowedCanvas || !borrowedContext) return;
    if (
      typeof canvas === 'string' &&
      borrowedCanvas.ownerDocument.getElementById(canvas) !== borrowedCanvas
    ) {
      throw new Error('AnalysisDeckGL canvas must identify the device’s default canvas.');
    }

    const hostOwnsPlacement =
      borrowedCanvas.isConnected && Boolean(canvas || borrowedContext.props.canvas);
    if (hostOwnsPlacement && parent && !parent.contains(borrowedCanvas)) {
      throw new Error('AnalysisDeckGL parent must contain the device’s default canvas.');
    }

    const target = parent ?? wrapper.current;
    if (hostOwnsPlacement || !target || target.contains(borrowedCanvas)) {
      setPlacement('host');
      return;
    }
    const previousParent = borrowedCanvas.parentNode;
    const previousSibling = borrowedCanvas.nextSibling;
    target.appendChild(borrowedCanvas);
    setPlacement('bridge');
    return () => {
      if (borrowedCanvas.parentNode === target) {
        if (previousParent) {
          previousParent.insertBefore(
            borrowedCanvas,
            previousSibling?.parentNode === previousParent ? previousSibling : null
          );
        } else {
          borrowedCanvas.remove();
        }
      }
    };
  }, [borrowedCanvas, borrowedContext, canvas, parent]);

  const sizedCanvas = placement ? borrowedCanvas : undefined;
  const wrapCanvas = placement === 'bridge' && hasWrapper;
  const canvasStyles = React.useMemo(() => {
    if (wrapCanvas) return {width: '100%', height: '100%', position: 'absolute'};
    const {
      height: styleHeight,
      position: stylePosition,
      width: styleWidth,
      ...additionalStyles
    } = props.style ?? {};
    const height = resolveCanvasDimension(props.height, styleHeight);
    return {
      ...additionalStyles,
      width: resolveCanvasDimension(props.width, styleWidth),
      height,
      position: height ? stylePosition || 'absolute' : stylePosition
    };
  }, [props.height, props.style, props.width, wrapCanvas]);
  useBorrowedCanvasStyles(sizedCanvas, canvasStyles);

  React.useLayoutEffect(() => {
    if (!borrowedContext || useDevicePixels === undefined) return;
    const original = borrowedContext.props.useDevicePixels;
    if (Object.is(original, useDevicePixels)) return;
    borrowedContext.setProps({useDevicePixels});
    const applied = borrowedContext.props.useDevicePixels;
    return () => {
      if (Object.is(borrowedContext.props.useDevicePixels, applied)) {
        borrowedContext.setProps({useDevicePixels: original});
      }
    };
  }, [borrowedContext, useDevicePixels]);

  React.useLayoutEffect(() => {
    errorHandler.current = onError;
  }, [onError]);

  const webgpu = React.useMemo(
    () => ({
      ...deviceProps,
      type: 'webgpu' as const,
      adapters: [
        borrowedDevice
          ? new BorrowedWebGPUAdapter(borrowedDevice, device => {
              if (activeDeck.current && !initialized.current) {
                resizeHandler.current = {original: device.props.onResize};
              }
            })
          : webgpuAdapter
      ]
    }),
    [borrowedDevice, deviceProps]
  );
  const handleError = React.useCallback<NonNullable<AnalysisDeckGLProps<Views>['onError']>>(
    (error, layer) => {
      if (!activeDeck.current) return;
      const report = errorHandler.current;
      if (report) report(error, layer);
      else if (!initialized.current && !layer) setFailure(error);
      else if (report === undefined) logDeckError(error);
    },
    []
  );
  const handleDevice = React.useCallback(
    (device: Device) => {
      if (!activeDeck.current) return;
      if (device.type !== 'webgpu') {
        handleError(new Error('AnalysisDeckGL requires a WebGPU device.'));
        return;
      }
      initialized.current = true;
      if (resizeHandler.current) resizeHandler.current.installed = device.props.onResize;
      rememberDevice(device);
      attachDevice(device);
      onDeviceInitialized?.(device);
    },
    [attachDevice, handleError, onDeviceInitialized, rememberDevice]
  );
  const handleCursor = React.useCallback<NonNullable<AnalysisDeckGLProps['getCursor']>>(
    function (this: Deck['props'], state) {
      const cursor = (getCursor ?? Deck.defaultProps.getCursor)?.call(this, state) ?? '';
      const target = activeDeck.current?.props.parent;
      const previous = cursorLease.current;
      if (previous && previous.target !== target) {
        restoreCanvasStyle(previous.target.style, 'cursor', previous);
        cursorLease.current = null;
      }
      if (!target) return cursor;

      // Deck assigns the returned cursor after this callback. Capture host changes before
      // it writes, and normalize only when the requested cursor changes.
      const lease = cursorLease.current;
      const current = readStyle(target.style, 'cursor');
      if (lease?.requested === cursor && sameStyle(current, lease.applied)) return cursor;
      let applied = lease?.requested === cursor ? lease.applied : undefined;
      if (!applied) {
        const style = target.ownerDocument.createElement('span').style;
        style.cursor = cursor;
        applied = readStyle(style, 'cursor');
        if (cursor && !applied[0]) return cursor;
      }
      const original = lease && sameStyle(current, lease.applied) ? lease.original : current;
      cursorLease.current = {target, requested: cursor, original, applied};
      return cursor;
    },
    [getCursor]
  );

  if (failure) throw failure;
  const deck =
    !borrowedDevice || placement ? (
      <DeckGL<Views>
        {...props}
        _animate={animate ?? props._animate}
        canvas={borrowedCanvas ?? canvas}
        parent={parent ?? (wrapCanvas ? wrapper.current : null)}
        width={sizedCanvas ? null : props.width}
        height={sizedCanvas ? null : props.height}
        style={sizedCanvas ? null : props.style}
        // Deck reapplies a supplied ratio on unrelated updates. The bridge leases the
        // borrowed context's setting directly so a later host override stays in effect.
        {...(borrowedContext ? {} : {useDevicePixels})}
        deviceProps={webgpu}
        getCursor={handleCursor}
        onDeviceInitialized={handleDevice}
        onDeckChange={deck => {
          activeDeck.current = deck;
          if (!deck) {
            const cursor = cursorLease.current;
            cursorLease.current = null;
            if (cursor) restoreCanvasStyle(cursor.target.style, 'cursor', cursor);
            initialized.current = false;
            rememberDevice(null);
            attachDevice(null);
            // Deck restores its own handler to a no-op. Restore the host's callback before
            // finalize so Deck leaves it alone. Respect replacements installed by the host.
            const resize = resizeHandler.current;
            resizeHandler.current = null;
            if (borrowedDevice && resize && borrowedDevice.props.onResize === resize.installed) {
              borrowedDevice.props.onResize = resize.original;
            }
          }
          onDeckChange?.(deck);
        }}
        onError={handleError}
      >
        {children}
        <DeckLeaseCommit commit={acknowledgeInDeck} />
      </DeckGL>
    ) : null;

  return (
    <>
      {/* The host acquires before the following renderer's layout effect can start its root. */}
      <DeckLeaseCommit commit={retainInHost} />
      {hasWrapper && (
        <div
          ref={wrapper}
          id={wrapCanvas ? `${props.id || 'deckgl'}-wrapper` : undefined}
          hidden={!wrapCanvas}
          style={
            wrapCanvas
              ? {
                  position: 'absolute',
                  left: 0,
                  top: 0,
                  width: props.width ?? '100%',
                  height: props.height ?? '100%',
                  ...(props.style as React.CSSProperties)
                }
              : undefined
          }
        />
      )}
      {deck}
    </>
  );
}
