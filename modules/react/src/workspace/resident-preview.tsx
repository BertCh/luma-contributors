// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {DeckRenderer, LayerManager, OrthographicView, OrthographicViewport} from '@deck.gl/core';
import type {CanvasContext, Device} from '@luma.gl/core/api';
import {destroyResources, toError} from '../core/resources';
import {Analysis} from '../core/analysis';
import {PRIMARY_VIEW, toDeckCamera} from '../map/deck/camera';
import {buildContextLayers, buildHighlightLayers, buildOverlayLayers} from '../map/deck/layers';
import {getFeatureBounds} from '../map/features';
import {
  fitBounds,
  getTransform,
  type Coordinate,
  type MapCamera,
  type MapSize
} from '../map/projection';
import {getMapHalo, pickRow, type MapContext} from '../map/render';
import {acquireSharedDevice} from './processing/gpu/device';
import type {ProcessingTool, ToolInput, ToolValues} from './processing/types';
import {useResidentTool, type ResidentToolSnapshot} from './use-resident-tool';
import './resident-preview.css';

type PreviewProps = {
  tool: ProcessingTool;
  input: ToolInput;
  values: ToolValues;
  context?: MapContext;
  busy?: boolean;
  onPublish: (result: ResidentToolSnapshot, computeTime: number) => void;
};

const PAGE_SIZE = 20;
const PREVIEW_VIEW = new OrthographicView({id: PRIMARY_VIEW});
const formatNumber = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 7});
type Page = {
  offset: number;
  rows: Awaited<ReturnType<ResidentToolSnapshot['readRows']>>;
};

/** Borrow the workspace's device and leave its default canvas attached to the main map. */
export default function ResidentPreview(props: PreviewProps) {
  const [lease, setLease] = React.useState<Awaited<ReturnType<typeof acquireSharedDevice>>>();
  const [failure, setFailure] = React.useState<Error>();
  React.useEffect(() => {
    const controller = new AbortController();
    let active: typeof lease;
    void acquireSharedDevice(controller.signal)
      .then(next => {
        if (controller.signal.aborted) {
          next.release();
          return;
        }
        active = next;
        function withdraw() {
          active = undefined;
          next.release();
          setLease(undefined);
          setFailure(toError(next.signal?.reason));
        }
        if (next.signal?.aborted) withdraw();
        else {
          next.signal?.addEventListener('abort', withdraw, {once: true, signal: controller.signal});
          setLease(next);
        }
      })
      .catch(cause => {
        if (!controller.signal.aborted) setFailure(toError(cause));
      });
    return () => {
      controller.abort();
      active?.release();
    };
  }, []);
  if (failure)
    return (
      <div role="alert" className="lab-issue">
        {failure.message}
      </div>
    );
  if (!lease) return <p role="status">Preparing GPU preview…</p>;
  return (
    <Analysis device={lease.device}>
      <PreviewMap {...props} deviceSignal={lease.signal} />
    </Analysis>
  );
}

function PreviewMap({
  tool,
  input,
  values,
  context,
  busy,
  onPublish,
  deviceSignal
}: PreviewProps & {deviceSignal?: AbortSignal}) {
  const [failure, setFailure] = React.useState<Error>();
  const [selection, setSelection] = React.useState<{
    result: ResidentToolSnapshot;
    row: number | null;
  }>();
  const {result, error} = useResidentTool(tool, input, values, {enabled: !failure}, deviceSignal);
  const issue = failure ?? error;
  const selected = selection && selection.result === result ? selection.row : null;
  const colors = result?.overlay.resident;
  if (issue)
    return (
      <div role="alert" className="lab-issue">
        {issue.message}
      </div>
    );
  return (
    <section className="lab-resident" aria-label="GPU preview">
      <div role="status">
        {result
          ? result.name + ' · ' + result.count.toLocaleString() + ' rows'
          : 'Preparing GPU preview…'}
      </div>
      {result && colors && (
        <PreviewSurface
          device={result.device}
          overlay={result.overlay}
          context={context}
          selected={selected}
          signal={deviceSignal}
          onSelect={row => setSelection({result, row})}
          onError={setFailure}
        />
      )}
      {colors?.format === 'float32' && (
        <div className="lab-row">
          {formatNumber.format(colors.scale.domain[0])}
          <span
            className="lab-resident-scale"
            style={{background: 'linear-gradient(to right,' + colors.scale.colors.join(',') + ')'}}
          />
          {formatNumber.format(colors.scale.domain[1])}
        </div>
      )}
      {result && (
        <PreviewActions
          result={result}
          selected={selected}
          busy={busy}
          onPublish={() => onPublish(result, result.computeTime)}
        />
      )}
    </section>
  );
}

function PreviewSurface({
  device,
  overlay,
  context,
  selected,
  signal,
  onSelect,
  onError
}: {
  device: Device;
  overlay: ResidentToolSnapshot['overlay'];
  context?: MapContext;
  selected: number | null;
  signal?: AbortSignal;
  onSelect(row: number | null): void;
  onError(error: Error): void;
}) {
  const canvas = React.useRef<HTMLCanvasElement>(null);
  const picking = React.useRef<HTMLCanvasElement | null>(null);
  const draw = React.useRef<(() => void) | null>(null);
  const [camera, setCamera] = React.useState<MapCamera>();
  const drag = React.useRef<{start: Coordinate; camera: MapCamera; moved: boolean} | null>(null);
  const bounds = React.useMemo(() => getFeatureBounds(overlay.features), [overlay]);
  const lookupCamera = (width: number, height: number) =>
    camera ?? fitBounds(bounds ?? [-180, -80, 180, 80], {width, height});
  const base = React.useMemo(() => {
    const {background, borders} = buildContextLayers(context, 'Light');
    return [
      ...background,
      ...buildOverlayLayers([overlay], getMapHalo('Light'), false, device).layers,
      ...borders
    ];
  }, [device, overlay, context]);
  const layers = React.useMemo(
    () => (selected === null ? base : [...base, ...buildHighlightLayers(overlay, [selected])]),
    [base, overlay, selected]
  );
  const drawFrame = React.useEffectEvent(
    (surface: CanvasContext, manager: LayerManager, renderer: DeckRenderer) => {
      const [width, height] = surface.getCSSSize();
      if (width < 1 || height < 1 || !surface.isInitialized) return false;
      const viewport = new OrthographicViewport({
        id: PRIMARY_VIEW,
        width,
        height,
        ...toDeckCamera(lookupCamera(width, height))
      });
      manager.setViewports([viewport], [PREVIEW_VIEW]);
      manager.setProps({layers});
      manager.updateLayers();
      renderer.renderLayers({
        pass: 'screen',
        canvasContext: surface,
        layers: manager.getLayers(),
        viewports: [viewport],
        views: {[PRIMARY_VIEW]: PREVIEW_VIEW},
        effects: [],
        onViewportActive: manager.activateViewport,
        clearCanvas: true
      });
      return manager.getLayers().every(layer => layer.isLoaded);
    }
  );
  React.useLayoutEffect(() => {
    const element = canvas.current!;
    const resources: {destroy(): void}[] = [];
    let frame = 0;
    const observer = new ResizeObserver(() => draw.current?.());
    try {
      const surface = device.createCanvasContext({
        canvas: element,
        pixelSizeSource: 'css-dpr',
        alphaMode: 'premultiplied'
      });
      resources.push(surface);
      const renderer = new DeckRenderer(device);
      resources.push({destroy: () => renderer.finalize()});
      const manager = new LayerManager(device, {});
      resources.push({destroy: () => manager.finalize()});
      manager.setProps({onError: (error: Error) => onError(toError(error))});
      function schedule() {
        cancelAnimationFrame(frame);
        frame = requestAnimationFrame(() => {
          if (device.isLost || signal?.aborted) return;
          try {
            if (
              !drawFrame(surface, manager, renderer) &&
              element.clientWidth &&
              element.clientHeight
            )
              schedule();
          } catch (cause) {
            onError(toError(cause));
          }
        });
      }
      draw.current = schedule;
      observer.observe(element);
    } catch (cause) {
      onError(toError(cause));
    }
    return () => {
      draw.current = null;
      cancelAnimationFrame(frame);
      observer.disconnect();
      destroyResources('Resident preview', resources);
    };
  }, [device, signal, onError]);
  React.useLayoutEffect(() => draw.current?.(), [layers, camera, bounds]);
  function pick(point: Coordinate, current: MapCamera, size: MapSize) {
    picking.current ??= document.createElement('canvas');
    onSelect(pickRow(picking.current, overlay, point, getTransform(current, size)));
  }

  return (
    <div className="gis-viewport" data-renderer="webgpu" style={{background: '#dbeaf2'}}>
      <canvas
        ref={canvas}
        aria-label="GPU preview map"
        tabIndex={0}
        style={{display: 'block', width: '100%', height: '100%', touchAction: 'none'}}
        onPointerDown={event => {
          const {clientWidth, clientHeight} = event.currentTarget;
          drag.current = {
            start: [event.clientX, event.clientY],
            camera: lookupCamera(clientWidth, clientHeight),
            moved: false
          };
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={event => {
          const start = drag.current;
          if (!start) return;
          const {clientWidth: width, clientHeight: height} = event.currentTarget;
          const horizontal = event.clientX - start.start[0];
          const vertical = event.clientY - start.start[1];
          if (!start.moved && Math.hypot(horizontal, vertical) < 3) return;
          start.moved = true;
          setCamera(
            getTransform(start.camera, {width, height}).move([horizontal, vertical], [0, 0])
          );
        }}
        onPointerCancel={() => {
          drag.current = null;
        }}
        onPointerUp={event => {
          const start = drag.current;
          drag.current = null;
          if (!start || start.moved) return;
          const bounds = event.currentTarget.getBoundingClientRect();
          const point: Coordinate = [event.clientX - bounds.left, event.clientY - bounds.top];
          pick(point, start.camera, bounds);
        }}
        onWheel={event => {
          const size = event.currentTarget.getBoundingClientRect();
          const current = lookupCamera(size.width, size.height);
          const point: Coordinate = [event.clientX - size.left, event.clientY - size.top];
          setCamera(
            getTransform(current, size).move(
              point,
              point,
              current.zoom - Math.sign(event.deltaY) * 0.25
            )
          );
        }}
        onKeyDown={event => {
          const {clientWidth: width, clientHeight: height} = event.currentTarget;
          const size = {width, height};
          const current = lookupCamera(width, height);
          const transform = getTransform(current, size);
          const center: Coordinate = [width / 2, height / 2];
          switch (event.key) {
            case 'ArrowLeft':
              setCamera(transform.move([-40, 0], [0, 0]));
              break;
            case 'ArrowRight':
              setCamera(transform.move([40, 0], [0, 0]));
              break;
            case 'ArrowUp':
              setCamera(transform.move([0, -40], [0, 0]));
              break;
            case 'ArrowDown':
              setCamera(transform.move([0, 40], [0, 0]));
              break;
            case 'Home':
              setCamera(undefined);
              break;
            case '+':
            case '=':
              setCamera(transform.move(center, center, current.zoom + 1));
              break;
            case '-':
              setCamera(transform.move(center, center, current.zoom - 1));
              break;
            case 'Enter':
            case ' ':
              pick(center, current, size);
              break;
            case 'Escape':
              onSelect(null);
              break;
            default:
              return;
          }
          event.preventDefault();
        }}
      />
    </div>
  );
}

function PreviewActions({
  result,
  selected,
  busy,
  onPublish
}: {
  result: ResidentToolSnapshot;
  selected: number | null;
  busy?: boolean;
  onPublish: () => void;
}) {
  const [page, setPage] = React.useState<Page>();
  const [reading, setReading] = React.useState(false);
  const [error, setError] = React.useState('');
  const request = React.useRef<AbortController | null>(null);
  React.useLayoutEffect(() => {
    setPage(undefined);
    setReading(false);
    setError('');
    return () => {
      request.current?.abort();
      request.current = null;
    };
  }, [result]);

  async function inspect(offset: number) {
    if (busy || request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setReading(true);
    setError('');
    try {
      const count = Math.min(PAGE_SIZE, result.count - offset);
      const rows = await result.readRows(offset, count, controller.signal);
      if (!controller.signal.aborted) setPage({offset, rows});
    } catch (cause) {
      if (!controller.signal.aborted) setError(toError(cause).message);
    } finally {
      if (request.current === controller) {
        request.current = null;
        setReading(false);
      }
    }
  }

  const offset = Math.floor((selected ?? 0) / PAGE_SIZE) * PAGE_SIZE;
  return (
    <>
      <div className="lab-row">
        <button
          className="lab-button"
          type="button"
          disabled={busy || reading}
          onClick={() => inspect(offset)}
        >
          {selected === null ? 'Inspect rows' : 'Inspect selected row'}
        </button>
        <button className="lab-button" type="button" disabled={busy || reading} onClick={onPublish}>
          Add to map
        </button>
      </div>
      <small>
        Inspection reads up to {PAGE_SIZE} values. Adding to the map copies all results.
      </small>
      {reading && <div role="status">Reading rows…</div>}
      {error && <div role="alert">{error}</div>}
      {page && (
        <>
          <div className="lab-row">
            <button
              className="lab-button"
              type="button"
              disabled={busy || reading || !page.offset}
              onClick={() => inspect(page.offset - PAGE_SIZE)}
            >
              Previous
            </button>
            {page.offset + 1}–{page.offset + page.rows.length} of {result.count.toLocaleString()}
            <button
              className="lab-button"
              type="button"
              disabled={busy || reading || page.offset + PAGE_SIZE >= result.count}
              onClick={() => inspect(page.offset + PAGE_SIZE)}
            >
              Next
            </button>
          </div>
          <table>
            <thead>
              <tr>
                <th>Source row</th>
                <th>{result.field}</th>
              </tr>
            </thead>
            <tbody>
              {page.rows.map(({row, value}, index) => (
                <tr key={row} data-selected={page.offset + index === selected}>
                  <td>{row + 1}</td>
                  <td>{value === null ? '—' : formatNumber.format(value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </>
  );
}
