// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import {getClosedSketchError} from './deck/sketch';
import {useMapInteraction} from './interaction';
import {getFeatureBounds, type MapFeature} from './features';
import {validateMapStyle} from './layers';
import {
  type CameraGesture,
  getVisibleBounds,
  isCameraValid,
  moveCamera,
  revisitCamera
} from './navigation';
import {MapNavigation} from './navigation-panel';
import {
  type Bounds,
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
} from './projection';
import {drawHighlight, type MapOverlay, pickRow, type RenderMapProps, renderMap} from './render';
import {boxRing, hasArea, type MapSelectionMode, selectMapRows} from './selection';
import {MAP_TOOLS, MapIcon, type MapTool, MapToolbar} from './toolbar';
import './viewport.css';

export type MapHandle = {
  fit: (bounds: Bounds) => void;
  getBounds: () => Bounds;
  getCamera: () => MapCamera;
  setCamera: (camera: MapCamera) => void;
  capture: () => string;
  locate: (position: Coordinate) => void;
};
export type MapViewportProps = Omit<RenderMapProps, 'camera' | 'size'> & {
  ref?: React.Ref<MapHandle>;
  initialBounds: Bounds;
  active: string;
  selected: number | null;
  highlighted: number | null;
  labels: readonly string[];
  onSelect: (index: number | null) => void;
  onFilter: (rows: number[]) => void;
  onDraw: (feature: MapFeature) => void;
  onSplit?: (value: number) => void;
  children?: React.ReactNode;
};

const EMPTY: Coordinate[] = [];
function onMap([longitude, latitude]: Coordinate) {
  return Math.abs(longitude) <= 180 && Math.abs(latitude) <= MAX_LATITUDE;
}

function getPixelRatio() {
  return Math.min(2, globalThis.devicePixelRatio || 1);
}

function subscribeToPixelRatio(onChange: () => void) {
  let resolution: MediaQueryList | undefined;
  function listen() {
    resolution?.removeEventListener('change', listen);
    resolution = globalThis.matchMedia(`(resolution: ${globalThis.devicePixelRatio || 1}dppx)`);
    resolution.addEventListener('change', listen);
    onChange();
  }
  listen();
  globalThis.addEventListener('resize', listen);
  return () => {
    resolution?.removeEventListener('change', listen);
    globalThis.removeEventListener('resize', listen);
  };
}

export function MapViewport({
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
  ...props
}: MapViewportProps) {
  const container = React.useRef<HTMLDivElement>(null);
  const canvas = React.useRef<HTMLCanvasElement>(null);
  const marks = React.useRef<HTMLCanvasElement>(null);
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
  const [rejectedRing, setRejectedRing] = React.useState<{
    vertices: Coordinate[];
    message: string;
  } | null>(null);
  const [trace, setTrace] = React.useState<Coordinate[]>(EMPTY);
  const [keyboard, setKeyboard] = React.useState(false);
  const [message, setMessage] = React.useState('');
  const [cursor, setCursor] = React.useState<Coordinate | null>(null);
  const [hover, setHover] = React.useState<{
    row: number;
    layer: MapOverlay;
    feature: MapFeature;
  } | null>(null);
  const [canvasRevision, repaint] = React.useReducer(revision => revision + 1, 0);
  const pendingMove = React.useRef<{
    frame: number;
    point: Coordinate;
    apply: (point: Coordinate) => void;
  } | null>(null);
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
  const layer = props.layers.find(item => item.id === active);
  const hovered =
    hover &&
    layer &&
    hover.layer.features === layer.features &&
    hover.feature === layer.features[hover.row] &&
    hover.layer.included === layer.included &&
    (!layer.included || layer.included.has(hover.row))
      ? hover.row
      : null;
  const measuring = tool === 'area' || tool === 'distance';
  const selecting = tool === 'box' || tool === 'lasso';
  const closed = tool === 'polygon' || tool === 'area';
  const minimum = closed ? 3 : 2;
  const canFinish = vertices.length >= minimum && (!closed || hasArea(vertices, transform.screen));
  const sketchError = rejectedRing?.vertices === vertices ? rejectedRing.message : '';
  const center: Coordinate = [size.width / 2, size.height / 2];
  const deviceRatio = React.useSyncExternalStore(subscribeToPixelRatio, getPixelRatio, () => 1);
  const dimensions = {
    width: Math.max(1, Math.round(size.width * deviceRatio)),
    height: Math.max(1, Math.round(size.height * deviceRatio))
  };
  function changeTool(next: MapTool) {
    cancelMove();
    setTool(next);
    setFinished(false);
    setVertices(EMPTY);
    setRejectedRing(null);
    setTrace(EMPTY);
    setCursor(null);
    setHover(null);
    drag.current = null;
    pointers.current.clear();
  }
  React.useEffect(() => {
    if (previousLayer.current === active) return;
    previousLayer.current = active;
    changeTool('pan');
    setMessage('');
  }, [active]);
  React.useLayoutEffect(() => {
    setHover(null);
    if (!drag.current) cancelMove();
  }, [cancelMove, active, layer, view.longitude, view.latitude, view.zoom, size]);
  React.useLayoutEffect(() => cancelMove, [cancelMove]);
  React.useEffect(() => {
    setTrace(EMPTY);
  }, [view.longitude, view.latitude, view.zoom, size]);
  React.useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const {width, height} = entry.contentRect;
      if (width && height) {
        setSize(previous =>
          previous.width === width && previous.height === height ? previous : {width, height}
        );
      }
    });
    observer.observe(container.current!);
    return () => observer.disconnect();
  }, []);
  const {context, basemap, showGrid, showLabels, split} = props;
  const layers = React.useMemo(() => {
    for (const overlay of props.layers) validateMapStyle(overlay.style);
    return props.layers;
  }, [props.layers]);
  const frame = React.useMemo(
    () => ({
      camera: view,
      size,
      layers,
      context,
      basemap,
      showGrid,
      showLabels,
      split
    }),
    [view, size, layers, context, basemap, showGrid, showLabels, split]
  );
  React.useLayoutEffect(() => {
    const surfaces = [canvas.current, marks.current];
    for (const surface of surfaces) surface?.addEventListener('contextrestored', repaint);
    return () => {
      for (const surface of surfaces) surface?.removeEventListener('contextrestored', repaint);
    };
  }, []);
  React.useImperativeHandle(ref, () => ({
    fit: bounds => setCamera(fitBounds(bounds, size)),
    getBounds: () => getVisibleBounds(view, size),
    getCamera: () => ({...view}),
    setCamera: camera => {
      if (!isCameraValid(camera)) throw new RangeError('Invalid Web Mercator camera.');
      setCamera({...camera});
    },
    capture: () => canvas.current!.toDataURL('image/png'),
    locate: ([longitude, latitude]) =>
      setCamera({
        longitude: Math.min(180, Math.max(-180, longitude)),
        latitude: Math.min(MAX_LATITUDE, Math.max(-MAX_LATITUDE, latitude)),
        zoom: Math.max(9, view.zoom)
      })
  }));
  React.useLayoutEffect(() => {
    renderMap(canvas.current!, frame);
  }, [frame, dimensions.width, dimensions.height, canvasRevision]);
  React.useLayoutEffect(() => {
    const rows = [selected, highlighted, hovered].filter(
      (value): value is number => value !== null
    );
    drawHighlight(marks.current!, layer, Array.from(new Set(rows)), view, size);
  }, [
    layer,
    selected,
    hovered,
    highlighted,
    view,
    size,
    dimensions.width,
    dimensions.height,
    canvasRevision
  ]);
  React.useEffect(() => {
    const element = canvas.current!;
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
      setHover(null);
    }
    element.addEventListener('wheel', wheel, {passive: false});
    return () => element.removeEventListener('wheel', wheel);
  }, [cancelMove, setCamera, size]);

  function position(event: React.PointerEvent<HTMLCanvasElement>): Coordinate {
    const bounds = event.currentTarget.getBoundingClientRect();
    return [event.clientX - bounds.left, event.clientY - bounds.top];
  }
  function pick(point: Coordinate) {
    return layer ? pickRow(canvas.current!, layer, point, transform) : null;
  }
  function scheduleMove(point: Coordinate, apply: (latest: Coordinate) => void) {
    if (pendingMove.current) {
      pendingMove.current.point = point;
      pendingMove.current.apply = apply;
      return;
    }
    pendingMove.current = {
      point,
      apply,
      frame: requestAnimationFrame(() => {
        const pending = pendingMove.current;
        pendingMove.current = null;
        pending?.apply(pending.point);
      })
    };
  }
  function start(event: React.PointerEvent<HTMLCanvasElement>) {
    if (event.button !== 0) return;
    const queuedMove = pendingMove.current;
    cancelMove();
    // The first pointer's position already includes this pan. Commit its camera update
    // before pinch updates apply deltas between the two current pointer positions.
    if (
      tool === 'pan' &&
      drag.current &&
      !drag.current.multiple &&
      !pointers.current.has(event.pointerId)
    ) {
      queuedMove?.apply(queuedMove.point);
    }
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
    setHover(null);
    setTrace(initialTrace);
  }
  function move(event: React.PointerEvent<HTMLCanvasElement>) {
    const next = position(event);
    const gesture = drag.current;
    if (!gesture) {
      scheduleMove(next, latest => {
        setKeyboard(false);
        setCursor(latest);
        if (tool === 'pan' && layer) {
          const row = pick(latest);
          setHover(row === null ? null : {row, layer, feature: layer.features[row]});
        }
      });
      return;
    }
    const previous = pointers.current.get(event.pointerId);
    if (!previous) return;
    pointers.current.set(event.pointerId, next);
    const other = [...pointers.current].find(([id]) => id !== event.pointerId)?.[1];
    if (other) {
      setCursor(next);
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
      scheduleMove(next, latest => {
        setCursor(latest);
        if (gesture.moved) {
          setCamera(getTransform(gesture.view, size).move(gesture.start, latest), gesture.token);
        }
      });
      return;
    }
    setCursor(next);
    if (tool === 'lasso') {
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
    const error = closed
      ? getClosedSketchError(vertices, vertices.map(transform.screen), transform.scale / 360)
      : '';
    if (error) {
      setRejectedRing({vertices, message: error});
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
    cancelMove();
    drag.current = null;
    setTrace(EMPTY);
    setHover(null);
    setCursor(null);
  }
  function end(event: React.PointerEvent<HTMLCanvasElement>) {
    if (!pointers.current.delete(event.pointerId)) return;
    cancelMove();
    const gesture = drag.current;
    drag.current = null;
    if (!gesture || gesture.multiple) return;
    const next = position(event);
    setCursor(next);
    const moved =
      gesture.moved || Math.hypot(next[0] - gesture.start[0], next[1] - gesture.start[1]) > 4;
    if (selecting) {
      applySelection(moved ? selectionPath(next, gesture.trace) : EMPTY);
    } else if (tool === 'pan') {
      if (moved)
        setCamera(getTransform(gesture.view, size).move(gesture.start, next), gesture.token);
      else onSelect(pick(next));
    } else if (!moved) {
      placeVertex(next);
    }
  }
  const displayedCursor = keyboard && tool === 'pan' ? center : (cursor ?? center);
  const coordinates = transform.world(displayedCursor);
  const guide =
    vertices.length && cursor && onMap(coordinates) && !finished
      ? [...vertices, coordinates]
      : vertices;
  const path = selecting && cursor ? selectionPath(cursor) : guide.map(transform.screen);
  const showMeasurement =
    measuring &&
    guide.length >= minimum &&
    (!closed ||
      (hasArea(guide, transform.screen) &&
        !getClosedSketchError(guide, path, transform.scale / 360)));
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
        const row = pick(point);
        setMessage(row === null ? 'No feature at the center.' : '');
        onSelect(row);
      } else if (selecting) {
        if (key === 'Enter' || (tool === 'box' && trace.length))
          applySelection(selectionPath(point));
        else setTrace([...trace, point]);
      } else if (tool === 'point' || key === ' ') placeVertex(point);
      else finish();
    } else return;
    cancelMove();
    setHover(null);
    setKeyboard(true);
    event.preventDefault();
    event.stopPropagation();
  }
  return (
    <div ref={container} className="gis-viewport" data-tool={tool} data-renderer="canvas">
      <span id={instructions} className="gis-sr-only">
        {MAP_TOOLS[tool]}. {help} Hold Shift for one-pixel steps. Plus and minus zoom. Home fits the
        layer. Left and right brackets revisit previous and next views. Escape exits the tool.
      </span>
      <span role="status" aria-atomic="true" className="gis-sr-only">
        {sketchError || message || (keyboard ? `${location}, zoom ${view.zoom.toFixed(1)}` : '')}
        {tool === 'pan' &&
          selected !== null &&
          ` ${labels[selected] ?? 'Feature ' + (selected + 1)}`}
        {keyboard &&
          tool !== 'pan' &&
          !finished &&
          ` ${selecting ? trace.length : vertices.length} vertices`}
      </span>
      <canvas
        {...dimensions}
        ref={canvas}
        tabIndex={0}
        aria-label="Interactive map"
        aria-describedby={instructions}
        onKeyDown={handleKey}
        onFocus={event => {
          const keyboardFocus = event.currentTarget.matches(':focus-visible');
          if (keyboardFocus) cancelMove();
          setKeyboard(keyboardFocus);
        }}
        onBlur={() => setKeyboard(false)}
        onPointerDown={start}
        onPointerMove={move}
        onPointerUp={end}
        onPointerLeave={() => {
          cancelMove();
          setHover(null);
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
      <canvas {...dimensions} ref={marks} aria-hidden="true" />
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
