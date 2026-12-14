// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {getVisibleBounds, isCameraValid, parseDestination, sameCamera} from './navigation';
import {type MapCamera, type MapSize, getTransform} from './projection';
import {renderMap, type MapContext} from './render';
import {MapIcon} from './toolbar';

type Bookmark = {name: string; camera: MapCamera};
type NavigationProps = {
  children: React.ReactNode;
  view: MapCamera;
  size: MapSize;
  context?: MapContext;
  canGoBack: boolean;
  canGoForward: boolean;
  onHistory: (direction: 'past' | 'future') => void;
  onNavigate: (camera: MapCamera) => void;
};

const WORLD_SIZE = {width: 96, height: 96};
const WORLD_CAMERA = {longitude: 0, latitude: 0, zoom: Math.log2(WORLD_SIZE.width / 256)};
const WORLD = getTransform(WORLD_CAMERA, WORLD_SIZE);

// Reuse the local geography. No layer attributes, tiles or network requests.
function Overview({view, size, context}: Pick<NavigationProps, 'view' | 'size' | 'context'>) {
  const canvas = React.useRef<HTMLCanvasElement>(null);
  React.useLayoutEffect(() => {
    renderMap(canvas.current!, {
      camera: WORLD_CAMERA,
      size: WORLD_SIZE,
      context: {land: context?.land, water: context?.water},
      layers: [],
      basemap: 'Light',
      showGrid: false,
      showLabels: false
    });
  }, [context]);
  const [west, south, east, north] = getVisibleBounds(view, size);
  const [left, top] = WORLD.screen([west, north]);
  const [right, bottom] = WORLD.screen([east, south]);
  const [horizontal, vertical] = WORLD.screen([view.longitude, view.latitude]);
  return (
    <div className="gis-overview" aria-hidden="true">
      <canvas ref={canvas} width={192} height={192} />
      <svg viewBox="0 0 96 96">
        <rect
          x={left}
          y={top}
          width={right - left}
          height={bottom - top}
          stroke="#3455dc"
          fill="#3455dc22"
        />
        <circle cx={horizontal} cy={vertical} r={3} fill="#3455dc" stroke="white" />
      </svg>
    </div>
  );
}

function formatCenter(camera: MapCamera) {
  // At the Mercator limit, rounding away from zero would make a paste invalid.
  return [camera.longitude, camera.latitude]
    .map(value => (Math.trunc(value * 1e8) / 1e8).toFixed(8))
    .join(', ');
}

export function MapNavigation({
  children,
  view,
  context,
  size,
  canGoBack,
  canGoForward,
  onHistory,
  onNavigate
}: NavigationProps) {
  const [open, setOpen] = React.useState(false);
  const [bookmarks, setBookmarks] = React.useState<Bookmark[]>([]);
  const [name, setName] = React.useState('');
  const [destination, setDestination] = React.useState('');
  const [message, setMessage] = React.useState('');
  const trigger = React.useRef<HTMLButtonElement>(null);
  const panel = React.useRef<HTMLDivElement>(null);
  const bookmarkInput = React.useRef<HTMLInputElement>(null);
  const identifier = React.useId();
  const places = context?.labels;
  const center = formatCenter(view);
  const label = name.trim();
  const duplicate = bookmarks.some(item => item.name.toLowerCase() === label.toLowerCase());

  React.useEffect(() => {
    if (!open) return;
    panel.current?.focus({preventScroll: true});
    function dismiss(event: Event) {
      if (
        event.target instanceof Node &&
        !panel.current?.contains(event.target) &&
        !trigger.current?.contains(event.target)
      )
        setOpen(false);
    }
    document.addEventListener('pointerdown', dismiss);
    document.addEventListener('focusin', dismiss);
    return () => {
      document.removeEventListener('pointerdown', dismiss);
      document.removeEventListener('focusin', dismiss);
    };
  }, [open]);

  function close() {
    setOpen(false);
    trigger.current?.focus({preventScroll: true});
  }
  function navigate(camera: MapCamera) {
    setOpen(false);
    setDestination('');
    onNavigate(camera);
  }
  function go(event: React.FormEvent) {
    event.preventDefault();
    const place = places?.find(
      item => item.name.toLowerCase() === destination.trim().toLowerCase()
    );
    const camera = place
      ? {
          longitude: place.point[0],
          latitude: place.point[1],
          zoom: Math.max(9, place.minimumZoom ?? 0)
        }
      : parseDestination(destination, view.zoom);
    if (!camera || !isCameraValid(camera)) {
      setMessage('Enter longitude (±180°), latitude (±85.0511°) and optional zoom (−2 to 22).');
      return;
    }
    navigate(camera);
  }
  async function copy() {
    try {
      await navigator.clipboard.writeText(center);
      setMessage('Center copied.');
    } catch {
      setMessage('Select the coordinates above to copy them manually.');
    }
  }
  return (
    <>
      <div className="gis-float gis-zoom">
        {children}
        <button
          type="button"
          ref={trigger}
          title="Map navigation and bookmarks"
          aria-label="Map navigation"
          aria-expanded={open}
          aria-controls={open ? identifier : undefined}
          onClick={() => {
            setMessage('');
            setOpen(!open);
          }}
        >
          <MapIcon name="bookmark" />
        </button>
      </div>
      {open && (
        <div
          id={identifier}
          ref={panel}
          className="gis-float gis-navigation"
          role="region"
          aria-label="Navigation and bookmarks"
          tabIndex={-1}
          onKeyDown={event => {
            if (event.key === 'Escape') {
              event.stopPropagation();
              event.preventDefault();
              close();
            }
          }}
        >
          <div className="gis-navigation-row">
            <strong>Navigate</strong>
            <button
              type="button"
              aria-label="Previous view"
              title="Previous view · ["
              disabled={!canGoBack}
              onClick={() => {
                setMessage('');
                onHistory('past');
              }}
            >
              <MapIcon name="back" />
            </button>
            <button
              type="button"
              aria-label="Next view"
              title="Next view · ]"
              disabled={!canGoForward}
              onClick={() => {
                setMessage('');
                onHistory('future');
              }}
            >
              <MapIcon name="forward" />
            </button>
            <button type="button" aria-label="Close navigation" onClick={close}>
              <MapIcon name="close" />
            </button>
          </div>
          <div className="gis-navigation-center">
            {context?.land?.length ? <Overview view={view} size={size} context={context} /> : null}
            <div>
              <span aria-live="polite">
                Center · Zoom {view.zoom.toFixed(2)}
                <br />
                <b>{center}</b>
              </span>
              <button type="button" onClick={copy}>
                Copy center
              </button>
            </div>
          </div>
          <form onSubmit={go}>
            <label htmlFor={identifier + '-destination'}>
              Longitude, latitude{places?.length ? ' or local place' : ''}
            </label>
            <div className="gis-navigation-row">
              <input
                id={identifier + '-destination'}
                list={places?.length ? identifier + '-places' : undefined}
                aria-label="Go to coordinates"
                autoComplete="off"
                placeholder="-87.63, 41.88, 10"
                value={destination}
                onChange={event => {
                  setDestination(event.target.value);
                  setMessage('');
                }}
              />
              {places?.length ? (
                <datalist id={identifier + '-places'}>
                  {places.map((place, index) => (
                    <option key={index} value={place.name} />
                  ))}
                </datalist>
              ) : null}
              <button type="submit" aria-label="Go to location" disabled={!destination.trim()}>
                Go
              </button>
            </div>
            <small>Decimal degrees · Optional third value sets zoom</small>
          </form>
          <div role="status">{message}</div>
          <form
            onSubmit={event => {
              event.preventDefault();
              if (!label || duplicate) return;
              setBookmarks([{name: label, camera: view}, ...bookmarks]);
              setMessage('Saved ' + label + '.');
              setName('');
              bookmarkInput.current?.focus();
            }}
          >
            <label htmlFor={identifier + '-name'}>Bookmark this view</label>
            <div className="gis-navigation-row">
              <input
                ref={bookmarkInput}
                id={identifier + '-name'}
                aria-label="Bookmark name"
                placeholder="Name this view"
                autoComplete="off"
                maxLength={80}
                value={name}
                onChange={event => {
                  setName(event.target.value);
                  setMessage('');
                }}
              />
              <button type="submit" aria-label="Save bookmark" disabled={!label || duplicate}>
                Save
              </button>
            </div>
            <small>
              {duplicate ? 'Choose a different name.' : 'Bookmarks stay in this session.'}
            </small>
          </form>
          {bookmarks.map(item => (
            <div className="gis-navigation-row gis-bookmark" key={item.name}>
              <button
                type="button"
                aria-label={'Show bookmark ' + item.name}
                aria-current={sameCamera(view, item.camera)}
                title={formatCenter(item.camera)}
                onClick={() => navigate(item.camera)}
              >
                <MapIcon name="bookmark" size={14} />
                <span>{item.name}</span>
                <small>{item.camera.zoom.toFixed(1)}z</small>
              </button>
              <button
                type="button"
                aria-label={'Remove bookmark ' + item.name}
                title="Remove bookmark"
                onClick={() => {
                  setBookmarks(bookmarks.filter(entry => entry !== item));
                  setMessage('Removed ' + item.name + '.');
                  bookmarkInput.current?.focus();
                }}
              >
                <MapIcon name="close" size={14} />
              </button>
            </div>
          ))}
        </div>
      )}
    </>
  );
}
