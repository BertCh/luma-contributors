// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import type {Deck} from '@deck.gl/core';
import type {Device} from '@luma.gl/core/api';
import * as React from 'react';
import {Analysis, useOptionalAnalysisContext} from '../../core/analysis';
import {toError} from '../../core/resources';
import {getFeatureBounds, type MapFeature} from '../features';
import {useMapInteraction} from '../interaction';
import {
  type CameraGesture,
  getVisibleBounds,
  isCameraValid,
  moveCamera,
  revisitCamera
} from '../navigation';
import {MapNavigation} from '../navigation-panel';
import {
  type Coordinate,
  fitBounds,
  formatMeasurement,
  getTransform,
  getScaleBar,
  MAX_LATITUDE,
  type MapCamera,
  type MapSize,
  measureArea,
  measureDistance
} from '../projection';
import {type MapOverlay, pickRow} from '../render';
import {boxRing, hasArea, type MapSelectionMode, selectMapRows} from '../selection';
import {MAP_TOOLS, MapIcon, type MapTool, MapToolbar} from '../toolbar';
import type {MapViewportProps} from '../viewport';
import {getMapBatches} from './attributes';
import {getDeckProjection} from './camera';
import {canReplayMap, hasCompatibleResidentColors, type MapFrame, replayMap} from './capture';
import {DeckMapFrame} from './frame';
import {MAP_COLORS, usesCanvasPicking} from './layers';
import {getClosedSketchError, paintSketch} from './sketch';
import {DeckMapBoundary} from './surface';
import '../viewport.css';
import './viewport.css';

type DeckMapRoot = Deck;

export type DeckMapViewportProps = MapViewportProps & {
  onUnavailable?: (reason: Error) => void;
  /** Observe the live rendering device. Null indicates renderer detachment. */
  onDeviceChange?: (device: Device | null) => void;
  /** Include inspection highlights and sketch guides in captures. Defaults to true. */
  captureTransientOverlays?: boolean;
};

export function DeckMapViewport(props: DeckMapViewportProps) {
  const analysis = useOptionalAnalysisContext();
  const viewport = <DeckMapInteraction {...props} />;
  return analysis ? viewport : <Analysis>{viewport}</Analysis>;
}

const EMPTY: Coordinate[] = [];
function onMap([longitude, latitude]: Coordinate) {
  return Math.abs(longitude) <= 180 && Math.abs(latitude) <= MAX_LATITUDE;
}

function DeckMapInteraction({
  ref,
  initialBounds,
  active,
  selected,
  highlighted,
  labels,
  onSelect,
  onFilter,
  onDraw,
  onSplit,
  children,
  onUnavailable,
  onDeviceChange,
  captureTransientOverlays = true,
  ...props
}: DeckMapViewportProps) {
  const container = React.useRef<HTMLDivElement>(null);
  const canvas = React.useRef<HTMLCanvasElement>(null);
  const deck = React.useRef<DeckMapRoot | null>(null);
  const paintedFrame = React.useRef<{frame: object; renderer: DeckMapRoot} | null>(null);
  const capturingBaseMap = React.useRef(false);
  const showHighlights = React.useCallback(() => !capturingBaseMap.current, []);
  const pickingCanvas = React.useRef<HTMLCanvasElement | null>(null);
  const committedFrame = React.useRef<{
    map: MapFrame;
    path: Coordinate[];
    closed: boolean;
    selecting: boolean;
  }>(null);
  const [device, setDevice] = React.useState<Device | null>(null);
  const changeDevice = React.useCallback(
    (next: Device | null) => {
      setDevice(next);
      onDeviceChange?.(next);
    },
    [onDeviceChange]
  );
  const [failure, setFailure] = React.useState<Error | null>(null);
  const callback = React.useRef(onUnavailable);
  React.useLayoutEffect(() => {
    callback.current = onUnavailable;
  }, [onUnavailable]);
  const failed = React.useRef(false);
  const unavailable = React.useCallback((reason: Error) => {
    if (failed.current) return;
    failed.current = true;
    setFailure(reason);
    callback.current?.(reason);
  }, []);
  const changeDeck = React.useCallback((next: DeckMapRoot | null) => {
    deck.current = next;
    paintedFrame.current = null;
  }, []);
  const markFramePainted = React.useCallback((frame: object, renderer: DeckMapRoot) => {
    if (deck.current === renderer) paintedFrame.current = {frame, renderer};
  }, []);
  const instructions = React.useId();
  const [size, setSize] = React.useState<MapSize>({width: 640, height: 500});
  const {
    previousLayer,
    history,
    setHistory,
    tool,
    setTool,
    vertices,
    setVertices,
    selectionMode,
    setSelectionMode,
    finished,
    setFinished
  } = useMapInteraction(active);
  const [trace, setTrace] = React.useState<Coordinate[]>(EMPTY);
  const [keyboard, setKeyboard] = React.useState(false);
  const [message, setMessage] = React.useState('');
  const [cursor, setCursor] = React.useState<Coordinate | null>(null);
  const [hover, setHover] = React.useState<{
    overlay: MapOverlay;
    feature: MapFeature;
    row: number;
  } | null>(null);
  const pendingHover = React.useRef<Coordinate | null>(null);
  const picking = React.useRef(false);
  const pickRevision = React.useRef(0);
  const selectRevision = React.useRef(0);
  const currentPick = React.useRef<(point: Coordinate) => Promise<number | null>>(async () => null);
  const currentOverlay = React.useRef<MapOverlay | undefined>(undefined);
  const pendingMove = React.useRef<{frame: number; point: Coordinate} | null>(null);
  const cancelMove = React.useCallback(() => {
    if (!pendingMove.current) return;
    cancelAnimationFrame(pendingMove.current.frame);
    pendingMove.current = null;
  }, []);
  const drag = React.useRef<{
    token: symbol;
    start: Coordinate;
    view: MapCamera;
    trace: Coordinate[];
    multiple: boolean;
    moved: boolean;
  } | null>(null);
  const pointers = React.useRef(new Map<number, Coordinate>());
  const fitted = React.useMemo(
    () => fitBounds(initialBounds, size, Math.min(36, size.width * 0.055)),
    [size, initialBounds]
  );
  const view = history.camera ?? fitted;
  const setCamera = React.useCallback(
    (next: MapCamera | null | ((camera: MapCamera) => MapCamera), gesture?: CameraGesture) => {
      setHistory(previous => moveCamera(previous, fitted, next, gesture));
    },
    [fitted]
  );
  function revisit(direction: 'past' | 'future') {
    setHistory(previous => revisitCamera(previous, fitted, direction));
    setMessage('');
    setCursor(null);
  }
  const transform = getTransform(view, size);
  const deckProjection = React.useMemo(() => getDeckProjection(view, size), [view, size]);
  const layer = props.layers.find(item => item.id === active);
  const layerGeometry = layer && getMapBatches(layer.features, layer);
  const hovered =
    hover &&
    layer &&
    hover.overlay.features === layer.features &&
    hover.overlay.included === layer.included &&
    hover.overlay.id === layer.id &&
    hover.feature === layer.features[hover.row] &&
    (!layer.included || layer.included.has(hover.row))
      ? hover.row
      : null;
  const measuring = tool === 'area' || tool === 'distance';
  const selecting = tool === 'box' || tool === 'lasso';
  const closed = tool === 'polygon' || tool === 'area';
  const minimum = closed ? 3 : 2;
  const sketchPoints = React.useMemo(
    () => vertices.map(deckProjection.screen),
    [vertices, deckProjection]
  );
  const canFinish =
    vertices.length >= minimum && (!closed || hasArea(vertices, deckProjection.screen));
  const sketchError = React.useMemo(
    () =>
      closed && canFinish
        ? getClosedSketchError(vertices, sketchPoints, transform.scale / 360)
        : '',
    [closed, canFinish, vertices, sketchPoints, transform.scale]
  );
  const center: Coordinate = [size.width / 2, size.height / 2];
  const clearHover = React.useCallback(() => {
    pickRevision.current++;
    pendingHover.current = null;
    setHover(null);
  }, []);
  const changeTool = React.useCallback(
    (next: MapTool) => {
      cancelMove();
      setTool(next);
      setFinished(false);
      setVertices(EMPTY);
      setTrace(EMPTY);
      setCursor(null);
      clearHover();
      selectRevision.current++;
      drag.current = null;
      pointers.current.clear();
    },
    [cancelMove, clearHover]
  );
  React.useEffect(() => {
    if (previousLayer.current === active) return;
    previousLayer.current = active;
    changeTool('pan');
    setMessage('');
  }, [active, changeTool]);
  React.useLayoutEffect(() => {
    clearHover();
    return () => {
      cancelMove();
      selectRevision.current++;
      pickRevision.current++;
      pendingHover.current = null;
    };
  }, [
    cancelMove,
    clearHover,
    active,
    layerGeometry,
    layer?.included,
    layer?.style.size,
    view,
    size
  ]);
  React.useEffect(() => {
    setTrace(EMPTY);
  }, [view.longitude, view.latitude, view.zoom, size]);
  React.useLayoutEffect(() => {
    const element = container.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      const width = Math.floor(entry.contentRect.width);
      const height = Math.floor(entry.contentRect.height);
      if (width && height)
        setSize(previous =>
          previous.width === width && previous.height === height ? previous : {width, height}
        );
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const {layers, context, basemap, showGrid, showLabels, split} = props;
  const layerLengths = layers.map(overlay => overlay.features.length).join(',');
  const compare = split !== undefined && layers.some(overlay => overlay.comparison);
  const background = MAP_COLORS[basemap][0];
  const highlightRows = React.useMemo(
    () => [selected, highlighted, hovered].filter((row): row is number => row !== null),
    [selected, highlighted, hovered]
  );
  const mapFrame = React.useMemo<MapFrame>(
    () => ({
      layers,
      context,
      basemap,
      showGrid,
      showLabels,
      split,
      camera: view,
      size,
      activeLayer: layer,
      device,
      highlightRows
    }),
    [
      layers,
      layerLengths,
      context,
      basemap,
      showGrid,
      showLabels,
      split,
      view,
      size,
      layer,
      layerGeometry,
      highlightRows,
      device
    ]
  );
  React.useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    function wheel(event: WheelEvent) {
      event.preventDefault();
      if (drag.current) return;
      cancelMove();
      const point: Coordinate = [event.offsetX, event.offsetY];
      setCamera(
        before =>
          getTransform(before, size).move(
            point,
            point,
            before.zoom - Math.max(-1, Math.min(1, event.deltaY * (event.deltaMode ? 0.1 : 0.004)))
          ),
        {source: 'wheel', time: event.timeStamp}
      );
      clearHover();
    }
    element.addEventListener('wheel', wheel, {passive: false});
    return () => element.removeEventListener('wheel', wheel);
  }, [cancelMove, clearHover, setCamera, size]);

  function position(event: React.PointerEvent<HTMLCanvasElement>): Coordinate {
    const bounds = event.currentTarget.getBoundingClientRect();
    return [event.clientX - bounds.left, event.clientY - bounds.top];
  }
  React.useLayoutEffect(() => {
    currentOverlay.current = layer;
    currentPick.current = async point => {
      if (!layer) return null;
      const pickFromCommittedData = () => {
        pickingCanvas.current ??= document.createElement('canvas');
        return pickRow(
          pickingCanvas.current,
          layer,
          point,
          getTransform(mapFrame.camera, mapFrame.size)
        );
      };
      const renderer = deck.current;
      const painted = paintedFrame.current;
      // Deck consumes layer replacements at the next animation frame. Use the
      // committed spatial index while those layers are pending or exceed the GPU limit.
      if (
        !renderer?.isInitialized ||
        painted?.renderer !== renderer ||
        painted.frame !== mapFrame ||
        usesCanvasPicking(layer) ||
        failed.current
      ) {
        return pickFromCommittedData();
      }
      try {
        const info = await renderer.pickObjectAsync({x: point[0], y: point[1]});
        if (deck.current !== renderer || currentOverlay.current !== layer || !info) return null;
        const part = info.object as {row?: number} | undefined;
        const row = part?.row;
        return row !== undefined &&
          layer.features[row] &&
          (!layer.included || layer.included.has(row))
          ? row
          : pickFromCommittedData();
      } catch (cause) {
        if (deck.current === renderer) unavailable(toError(cause));
        return null;
      }
    };
  }, [layer, mapFrame, unavailable]);

  function requestHover() {
    const point = pendingHover.current;
    const overlay = currentOverlay.current;
    if (picking.current || !point || !overlay) return;
    pendingHover.current = null;
    picking.current = true;
    const revision = pickRevision.current;
    void currentPick.current(point).then(row => {
      const feature = row === null ? undefined : overlay.features[row];
      if (revision === pickRevision.current) {
        setHover(row !== null && feature ? {row, overlay, feature} : null);
      }
      picking.current = false;
      requestHover();
    });
  }

  function inspect(point: Coordinate, announce = false) {
    const revision = ++selectRevision.current;
    void currentPick.current(point).then(row => {
      if (revision !== selectRevision.current) return;
      if (announce) setMessage(row === null ? 'No feature at the center.' : '');
      onSelect(row);
    });
  }
  function start(event: React.PointerEvent<HTMLCanvasElement>) {
    if (event.button !== 0) return;
    cancelMove();
    const point = position(event);
    setKeyboard(false);
    setCursor(point);
    setMessage('');
    event.currentTarget.setPointerCapture(event.pointerId);
    pointers.current.set(event.pointerId, point);
    const multiple = pointers.current.size > 1;
    const initialTrace = selecting && !multiple ? [point] : EMPTY;
    const token = drag.current?.token ?? Symbol();
    drag.current = {
      token,
      start: point,
      view,
      trace: initialTrace,
      multiple,
      moved: false
    };
    clearHover();
    selectRevision.current++;
    setTrace(initialTrace);
  }
  function move(event: React.PointerEvent<HTMLCanvasElement>) {
    const next = position(event);
    const gesture = drag.current;
    if (!gesture || !pointers.current.has(event.pointerId)) {
      if (pendingMove.current) {
        pendingMove.current.point = next;
      } else {
        pendingMove.current = {
          point: next,
          frame: requestAnimationFrame(() => {
            const pending = pendingMove.current;
            pendingMove.current = null;
            if (!pending) return;
            setKeyboard(false);
            setCursor(pending.point);
            if (tool === 'pan') {
              pendingHover.current = pending.point;
              requestHover();
            }
          })
        };
      }
      return;
    }
    setKeyboard(false);
    setCursor(next);
    const previous = pointers.current.get(event.pointerId)!;
    pointers.current.set(event.pointerId, next);
    const other = [...pointers.current].find(([id]) => id !== event.pointerId)?.[1];
    if (other) {
      const distance = (point: Coordinate) =>
        Math.max(1, Math.hypot(point[0] - other[0], point[1] - other[1]));
      const ratio = distance(next) / distance(previous);
      const midpoint = (point: Coordinate): Coordinate => [
        (point[0] + other[0]) / 2,
        (point[1] + other[1]) / 2
      ];
      setCamera(
        before =>
          getTransform(before, size).move(
            midpoint(previous),
            midpoint(next),
            before.zoom + Math.log2(ratio)
          ),
        gesture.token
      );
      return;
    }
    if (gesture.multiple) return;
    if (Math.hypot(next[0] - gesture.start[0], next[1] - gesture.start[1]) > 4) {
      gesture.moved = true;
    }
    if (tool === 'pan') {
      if (gesture.moved)
        setCamera(getTransform(gesture.view, size).move(gesture.start, next), gesture.token);
    } else if (tool === 'lasso') {
      const last = gesture.trace.at(-1)!;
      if (Math.hypot(last[0] - next[0], last[1] - next[1]) >= 3) {
        // Pointer up can run before React commits the last pointer move.
        gesture.trace = [...gesture.trace, next];
        setTrace(gesture.trace);
      }
    }
  }
  function finish() {
    if (!canFinish) return;
    if (sketchError) {
      setMessage(sketchError);
      return;
    }
    if (measuring) {
      setFinished(true);
      setMessage(
        formatMeasurement(closed ? measureArea(vertices) : measureDistance(vertices), closed)
      );
      return;
    }
    setCamera(view);
    onDraw({
      type: 'Feature',
      properties: {name: closed ? 'Polygon' : 'Line'},
      geometry: closed
        ? {type: 'Polygon', coordinates: [[...vertices, vertices[0]]]}
        : {type: 'LineString', coordinates: vertices}
    });
    changeTool('pan');
  }
  function selectionPath(next: Coordinate, points = trace) {
    if (!points.length) return EMPTY;
    return tool === 'box' ? boxRing(points[0], next) : [...points, next];
  }
  function applySelection(ring: Coordinate[]) {
    if (!layer || !hasArea(ring)) {
      setTrace(EMPTY);
      return;
    }
    const rows = selectMapRows(layer.features, ring, transform.screen, selectionMode);
    onFilter(rows);
    setMessage(`${rows.length} spatial matches`);
    changeTool('pan');
  }
  function placeVertex(point: Coordinate) {
    const coordinate = transform.world(point);
    if (!onMap(coordinate)) {
      setMessage('Move inside the map to place a vertex.');
      return;
    }
    setMessage('');
    if (tool === 'point') {
      setCamera(view);
      onDraw({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: coordinate},
        properties: {name: 'Point'}
      });
      changeTool('pan');
      return;
    }
    const last = vertices.at(-1);
    if (finished) {
      setVertices([coordinate]);
      setFinished(false);
    } else if (!last || last[0] !== coordinate[0] || last[1] !== coordinate[1]) {
      setVertices([...vertices, coordinate]);
    }
  }
  function cancelPointer(event: React.PointerEvent<HTMLCanvasElement>) {
    if (!pointers.current.delete(event.pointerId)) return;
    drag.current = null;
    setTrace(EMPTY);
    clearHover();
    setCursor(null);
  }
  function end(event: React.PointerEvent<HTMLCanvasElement>) {
    if (!pointers.current.delete(event.pointerId)) return;
    const gesture = drag.current;
    drag.current = null;
    if (!gesture || gesture.multiple) return;
    const next = position(event);
    const moved =
      gesture.moved || Math.hypot(next[0] - gesture.start[0], next[1] - gesture.start[1]) > 4;
    if (selecting) {
      applySelection(moved ? selectionPath(next, gesture.trace) : EMPTY);
    } else if (tool === 'pan') {
      if (moved)
        setCamera(getTransform(gesture.view, size).move(gesture.start, next), gesture.token);
      else inspect(next);
    } else if (!moved) {
      placeVertex(next);
    }
  }
  const displayedCursor = keyboard && tool === 'pan' ? center : (cursor ?? center);
  const coordinates = transform.world(displayedCursor);
  const lastVertex = vertices.at(-1);
  const guide =
    lastVertex &&
    cursor &&
    !finished &&
    onMap(coordinates) &&
    (coordinates[0] !== lastVertex[0] || coordinates[1] !== lastVertex[1])
      ? [...vertices, coordinates]
      : vertices;
  const path = selecting && cursor ? selectionPath(cursor) : guide.map(deckProjection.screen);
  const showMeasurement =
    measuring &&
    guide.length >= minimum &&
    (!closed ||
      (hasArea(guide, deckProjection.screen) &&
        !(guide === vertices
          ? sketchError
          : getClosedSketchError(guide, path, transform.scale / 360))));
  React.useLayoutEffect(() => {
    committedFrame.current = {map: mapFrame, path, closed, selecting};
  }, [mapFrame, path, closed, selecting]);
  React.useImperativeHandle(
    ref,
    () => ({
      fit: bounds => {
        const frame = committedFrame.current;
        if (frame) setCamera(fitBounds(bounds, frame.map.size));
      },
      getBounds: () => {
        const frame = committedFrame.current;
        return frame
          ? getVisibleBounds(frame.map.camera, frame.map.size)
          : getVisibleBounds(view, size);
      },
      getCamera: () => ({...(committedFrame.current?.map.camera ?? view)}),
      setCamera: camera => {
        if (!isCameraValid(camera)) throw new RangeError('Invalid Web Mercator camera.');
        setCamera({...camera});
      },
      capture: () => {
        const frame = committedFrame.current;
        if (!frame) return '';
        const renderer = deck.current;
        const painted = paintedFrame.current;
        const screen =
          renderer?.isInitialized &&
          painted?.renderer === renderer &&
          painted.frame === frame.map &&
          hasCompatibleResidentColors(frame.map) &&
          !failed.current
            ? renderer.getCanvas()
            : null;
        const {map} = frame;
        const ratio = Math.min(2, globalThis.devicePixelRatio || 1);
        const output = document.createElement('canvas');
        output.width = screen?.width || Math.round(map.size.width * ratio);
        output.height = screen?.height || Math.round(map.size.height * ratio);
        const bitmap = output.getContext('2d');
        if (!bitmap) return '';
        let captured = false;
        if (renderer && screen?.width && screen.height) {
          const omitHighlights = !captureTransientOverlays && map.highlightRows.length > 0;
          try {
            // Capture the submitted WebGPU frame in the same task, before presentation.
            capturingBaseMap.current = omitHighlights;
            try {
              renderer.redraw('Workspace map capture');
              if (!failed.current) {
                bitmap.drawImage(screen, 0, 0);
                captured = true;
              }
            } finally {
              capturingBaseMap.current = false;
              if (omitHighlights && !failed.current) renderer.redraw('Restore map highlights');
            }
          } catch (cause) {
            unavailable(toError(cause));
          }
        }
        if (!captured) {
          if (!canReplayMap(map) || bitmap.isContextLost?.()) return '';
          replayMap(output, bitmap, map, captureTransientOverlays);
        }
        if (captureTransientOverlays) {
          bitmap.scale(output.width / map.size.width, output.height / map.size.height);
          paintSketch(bitmap, frame.path, frame.closed, frame.selecting);
        }
        return output.toDataURL('image/png');
      },
      locate: ([longitude, latitude]) =>
        setCamera(camera => ({
          longitude: Math.min(180, Math.max(-180, longitude)),
          latitude: Math.min(MAX_LATITUDE, Math.max(-MAX_LATITUDE, latitude)),
          zoom: Math.max(9, camera.zoom)
        }))
    }),
    [captureTransientOverlays, setCamera, size, unavailable, view]
  );
  const scale = getScaleBar(view);
  const location = onMap(coordinates)
    ? coordinates.map(value => value.toFixed(5)).join(', ')
    : 'Outside map';
  const help =
    tool === 'pan'
      ? 'Arrows pan. Enter inspects the center. Page Up and Page Down browse features.'
      : selecting
        ? 'Arrows move. Space sets a corner or lasso vertex. Enter selects.'
        : tool === 'point'
          ? 'Arrows move. Space places a point.'
          : 'Arrows move. Space adds a vertex. Backspace undoes. Enter finishes.';

  function activateTool(next: MapTool) {
    changeTool(next);
    setMessage('');
    canvas.current?.focus({preventScroll: true});
    setKeyboard(Boolean(canvas.current?.matches(':focus-visible')));
  }
  function browse(direction: number) {
    if (!layer) return;
    const count = layer.features.length;
    let row = selected ?? (direction > 0 ? -1 : 0);
    for (let attempt = 0; attempt < count; attempt++) {
      row = (row + direction + count) % count;
      if (layer.included && !layer.included.has(row)) continue;
      setMessage('');
      setCamera(fitBounds(getFeatureBounds([layer.features[row]]), size));
      onSelect(row);
      return;
    }
    setMessage('No matching features.');
  }
  function handleKey(event: React.KeyboardEvent<HTMLCanvasElement>) {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const {key} = event;
    const step = event.shiftKey ? 1 : tool === 'pan' ? 60 : 10;
    const arrows: Record<string, Coordinate> = {
      ArrowUp: [0, -step],
      ArrowDown: [0, step],
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0]
    };
    const point = tool !== 'pan' && keyboard && cursor ? cursor : center;
    if (key === 'Escape') {
      if (tool === 'pan' && !drag.current) return;
      changeTool('pan');
      setMessage('');
    } else if (drag.current) return;
    else if (key === '[' || key === ']') {
      revisit(key === '[' ? 'past' : 'future');
    } else if (Object.hasOwn(arrows, key)) {
      const [horizontal, vertical] = arrows[key];
      if (tool === 'pan') {
        setCamera(transform.move([horizontal, vertical], [0, 0]), {
          source: 'keys',
          time: event.timeStamp
        });
        setCursor(center);
      } else {
        setCursor([
          Math.max(0, Math.min(size.width, point[0] + horizontal)),
          Math.max(0, Math.min(size.height, point[1] + vertical))
        ]);
      }
      setMessage('');
    } else if (key === 'Home' || key === '+' || key === '=' || key === '-') {
      setMessage('');
      setCamera(
        key === 'Home' ? null : transform.move(point, point, view.zoom + (key === '-' ? -1 : 1)),
        key === 'Home' ? undefined : {source: 'keys', time: event.timeStamp}
      );
      setCursor(point);
    } else if (tool === 'pan' && (key === 'PageUp' || key === 'PageDown')) {
      setCursor(center);
      browse(key === 'PageUp' ? -1 : 1);
    } else if (key === 'Backspace' && tool !== 'pan') {
      if (selecting) setTrace(trace.slice(0, -1));
      else {
        setVertices(vertices.slice(0, -1));
        setFinished(false);
      }
      setMessage('');
    } else if (key === 'Enter' || key === ' ') {
      setCursor(point);
      if (tool === 'pan') {
        inspect(center, true);
      } else if (selecting) {
        if (key === 'Enter' || (tool === 'box' && trace.length))
          applySelection(selectionPath(point));
        else setTrace([...trace, point]);
      } else if (tool === 'point' || key === ' ') placeVertex(point);
      else finish();
    } else return;
    cancelMove();
    clearHover();
    setKeyboard(true);
    event.preventDefault();
    event.stopPropagation();
  }
  return (
    <div
      ref={container}
      className="gis-viewport"
      data-tool={tool}
      data-renderer={device && !failure ? 'webgpu' : undefined}
    >
      {!failure && (
        <DeckMapBoundary onUnavailable={unavailable}>
          <DeckMapFrame
            background={background}
            basemap={basemap}
            context={context}
            size={size}
            view={view}
            layers={layers}
            layer={layer}
            layerGeometry={layerGeometry}
            layerLengths={layerLengths}
            showGrid={showGrid}
            showLabels={showLabels}
            highlightRows={highlightRows}
            showHighlights={showHighlights}
            compare={compare}
            split={split}
            device={device}
            onDevice={changeDevice}
            onDeck={changeDeck}
            frame={mapFrame}
            onFrame={markFramePainted}
            onUnavailable={unavailable}
          />
        </DeckMapBoundary>
      )}
      <span id={instructions} className="gis-sr-only">
        {MAP_TOOLS[tool]}. {help} Hold Shift for one-pixel steps. Plus and minus zoom. Home fits the
        layer. Left and right brackets revisit previous and next views. Escape exits the tool.
      </span>
      <span role="status" aria-atomic="true" className="gis-sr-only">
        {message ||
          failure?.message ||
          (keyboard ? `${location}, zoom ${view.zoom.toFixed(1)}` : '')}
        {tool === 'pan' &&
          selected !== null &&
          ` ${labels[selected] ?? 'Feature ' + (selected + 1)}`}
        {keyboard &&
          tool !== 'pan' &&
          !finished &&
          ` ${selecting ? trace.length : vertices.length} vertices`}
      </span>
      <canvas
        ref={canvas}
        tabIndex={0}
        aria-label="Interactive map"
        aria-describedby={instructions}
        onKeyDown={handleKey}
        onFocus={event => {
          setKeyboard(event.currentTarget.matches(':focus-visible'));
          if (tool === 'pan') setCursor(null);
        }}
        onBlur={() => setKeyboard(false)}
        onPointerDown={start}
        onPointerMove={move}
        onPointerUp={end}
        onPointerLeave={() => {
          cancelMove();
          clearHover();
          if (!keyboard && !drag.current) setCursor(null);
        }}
        onPointerCancel={cancelPointer}
        onLostPointerCapture={cancelPointer}
        onDoubleClick={event => {
          const point: Coordinate = [event.nativeEvent.offsetX, event.nativeEvent.offsetY];
          if (tool === 'pan') setCamera(transform.move(point, point, view.zoom + 1));
          else if (!selecting && tool !== 'point') finish();
        }}
      />
      {path.length > 0 && (
        <svg className="gis-guide" aria-hidden="true">
          <polyline
            points={
              path.map(point => point.join(',')).join(' ') +
              (closed || selecting ? ' ' + path[0].join(',') : '')
            }
            fill={closed || selecting ? '#3455dc26' : 'none'}
            fillRule="evenodd"
            stroke="#3455dc"
            strokeWidth="2.5"
            strokeDasharray={selecting ? '5 3' : undefined}
          />
          {!selecting &&
            path.map(([left, top], index) => (
              <circle
                key={index}
                cx={left}
                cy={top}
                r={4}
                fill="white"
                stroke="#3455dc"
                strokeWidth="2"
              />
            ))}
        </svg>
      )}
      {keyboard && (
        <span
          aria-hidden="true"
          className="gis-crosshair"
          style={{
            left: displayedCursor[0],
            top: displayedCursor[1]
          }}
        />
      )}
      <MapToolbar tool={tool} onChange={activateTool} />
      {tool !== 'pan' && (
        <div className="gis-float gis-guidebar">
          {selecting ? (
            <>
              {keyboard ? 'Space, then Enter' : 'Drag to select'}
              <select
                aria-label="Selection rule"
                value={selectionMode}
                onChange={event => {
                  setSelectionMode(event.currentTarget.value as MapSelectionMode);
                  canvas.current?.focus({preventScroll: true});
                }}
              >
                <option value="center">Centers</option>
                <option value="intersects">Intersections</option>
              </select>
            </>
          ) : tool === 'point' ? (
            keyboard ? (
              'Space to add a point'
            ) : (
              'Click to add a point'
            )
          ) : (
            <>
              {sketchError ? (
                <span>{sketchError}</span>
              ) : showMeasurement ? (
                <strong>
                  {formatMeasurement(closed ? measureArea(guide) : measureDistance(guide), closed)}
                </strong>
              ) : vertices.length ? (
                vertices.length === 1 ? (
                  '1 vertex'
                ) : (
                  vertices.length + ' vertices'
                )
              ) : keyboard ? (
                'Space to add vertices'
              ) : (
                'Click to add vertices'
              )}
              {!finished && (
                <>
                  <button
                    type="button"
                    disabled={!vertices.length}
                    onClick={() => setVertices(vertices.slice(0, -1))}
                  >
                    Undo
                  </button>
                  <button
                    type="button"
                    disabled={!canFinish}
                    onClick={() => {
                      finish();
                      canvas.current?.focus({preventScroll: true});
                    }}
                  >
                    Finish
                  </button>
                </>
              )}
            </>
          )}
          <button type="button" aria-label="Exit map tool" onClick={() => activateTool('pan')}>
            <MapIcon name="close" />
          </button>
        </div>
      )}
      <MapNavigation
        view={view}
        context={context}
        size={size}
        canGoBack={Boolean(history.past.length)}
        canGoForward={Boolean(history.future.length)}
        onHistory={revisit}
        onNavigate={camera => {
          setCamera(camera);
          setMessage('');
          setCursor(null);
          canvas.current?.focus({preventScroll: true});
        }}
      >
        {(
          [
            ['plus', 1, 'Zoom in'],
            ['minus', -1, 'Zoom out'],
            ['fit', 0, 'Fit active layer']
          ] as const
        ).map(([name, step, title]) => (
          <button
            type="button"
            key={name}
            aria-label={title}
            title={title}
            onClick={() =>
              setCamera(step ? transform.move(center, center, view.zoom + step) : null)
            }
          >
            <MapIcon name={name} />
          </button>
        ))}
      </MapNavigation>
      {hovered !== null && cursor && labels[hovered] && (
        <div
          className="gis-float gis-tooltip"
          style={{
            left: Math.max(6, Math.min(size.width - 182, cursor[0] + 14)),
            top: Math.max(4, Math.min(size.height - 64, cursor[1] - 46))
          }}
        >
          {labels[hovered]}
        </div>
      )}
      {split !== undefined && (
        <div className="gis-swipe" style={{left: split * 100 + '%'}}>
          <input
            type="range"
            aria-label="Comparison divider"
            min="0"
            max="100"
            value={Math.round(split * 100)}
            onChange={event => onSplit?.(Number(event.target.value) / 100)}
            style={{width: size.width + 32, left: -size.width * split - 16}}
          />
        </div>
      )}
      <div className="gis-mapfoot">
        <span style={{width: scale.width}}>{formatMeasurement(scale.meters)}</span>
        <span>
          {location} · {view.zoom.toFixed(1)}z
        </span>
        <span>{context?.credit && `${context.credit} · `}EPSG:3857</span>
      </div>
      {children}
    </div>
  );
}
