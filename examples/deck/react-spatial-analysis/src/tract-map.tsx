// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import lake from '../../spatial-analysis-showcase/public/data/chicago-boundary/lake.geojson?raw';
import {CHICAGO} from '../../spatial-analysis-showcase/src/cartography/gazetteer/chicago';
import {chicago} from './chicago';
import {type Field, getCommunity, getTract, rows} from './explorer-data';
import {Icon} from './icons';
import streets from './streets.json';

const LONGITUDE_SCALE = Math.cos((41.83 * Math.PI) / 180);
const HOME = {east: 0, south: -35, zoom: 1};
const SUBURBS: [string, number, number][] = [
  ['Des Plaines', -87.89, 42.042],
  ['Skokie', -87.74, 42.033],
  ['Elmhurst', -87.94, 41.9],
  ['Park Ridge', -87.84, 42.01],
  ['Franklin Park', -87.87, 41.935],
  ['Brookfield', -87.85, 41.82],
  ['Oak Lawn', -87.75, 41.72],
  ['Burbank', -87.78, 41.75],
  ['Blue Island', -87.68, 41.66],
  ['Hammond', -87.51, 41.62],
  ['Calumet City', -87.53, 41.615],
  ['Bridgeview', -87.8, 41.77],
  ['La Grange', -87.87, 41.81],
  ['Lombard', -88.02, 41.88],
  ['Downers Grove', -88.01, 41.79],
  ['Palos Hills', -87.82, 41.7],
  ['Orland Park', -87.85, 41.63],
  ['Hinsdale', -87.93, 41.8]
];

function project(longitude: number, latitude: number) {
  return [Math.round((longitude + 87.7) * 10000), Math.round((41.83 - latitude) * 10000)];
}

const shoreline: number[][] = JSON.parse(lake).features[0].geometry.coordinates[0][0];
const easternShore = [
  [-86.216, 42.3817],
  [-86.6219, 41.8944],
  [-86.8244, 41.7562],
  [-87.0944, 41.6462]
];
const water =
  'M' +
  shoreline
    .flatMap(([longitude, latitude]) =>
      longitude === -87.2 && latitude === 42.15 ? easternShore : [[longitude, latitude]]
    )
    .map(([longitude, latitude]) => project(longitude, latitude))
    .join('L') +
  'Z';
const polygons = rows.map(row => {
  let path = '';
  for (let ring = chicago.polygonOffsets[row]; ring < chicago.polygonOffsets[row + 1]; ring++) {
    const start = chicago.ringOffsets[ring];
    for (let vertex = start; vertex < chicago.ringOffsets[ring + 1]; vertex++) {
      path +=
        (vertex === start ? 'M' : 'L') +
        project(chicago.vertices[2 * vertex], chicago.vertices[2 * vertex + 1]);
    }
    path += 'Z';
  }
  return path;
});

const labels = [
  ...Object.values(CHICAGO.places)
    .filter(place => ['city', 'district', 'neighborhood', 'airport'].includes(place.kind))
    .map(place => ({
      name: place.name,
      position: project(...place.lngLat),
      city: place.kind === 'city',
      minimum:
        place.kind === 'city' ||
        ['loop', 'hyde-park', 'logan-square', 'englewood', 'ohare', 'rogers-park'].includes(
          place.id
        )
          ? 0
          : 1.6
    })),
  ...SUBURBS.map(([name, longitude, latitude]) => ({
    name,
    position: project(longitude, latitude),
    city: true,
    minimum: 0
  }))
];

type MapProps = {
  field: Field;
  colors: readonly string[];
  visible: ReadonlySet<number>;
  selected: number | null;
  highlighted: number | null;
  onSelect: (row: number | null) => void;
};

function getVisibleLabels(width: number, height: number, scale: number, camera: typeof HOME) {
  const placed: {name: string; city: boolean; left: number; top: number}[] = [];
  for (const {name, position, city, minimum} of labels) {
    if (camera.zoom < minimum) continue;
    const left = (position[0] - camera.east) * LONGITUDE_SCALE * scale + width / 2;
    const top = (position[1] - camera.south) * scale + height / 2;
    if (left < 30 || left > width - 30 || top < 10 || top > height - 10) continue;
    if (
      placed.some(
        other =>
          Math.abs(other.top - top) < 32 &&
          Math.abs(other.left - left) < (other.name.length + name.length) * 3.5 + 18
      )
    )
      continue;
    placed.push({name, city, left, top});
  }
  return placed;
}

const LAYERS = {
  labels: 'Place names',
  streets: 'Roads',
  borders: 'Tract outlines',
  dark: 'Dark basemap'
};

export function TractMap({field, colors, visible, selected, highlighted, onSelect}: MapProps) {
  const viewport = React.useRef<SVGSVGElement>(null);
  const [{width, height}, setSize] = React.useState({width: 900, height: 700});
  const [camera, setCamera] = React.useState(HOME);
  const [layers, setLayers] = React.useState({
    labels: true,
    streets: true,
    borders: true,
    dark: false
  });
  const [opacity, setOpacity] = React.useState(95);
  const [open, setOpen] = React.useState(false);
  const [hover, setHover] = React.useState<{row: number; left: number; top: number} | null>(null);
  const drag = React.useRef<{
    left: number;
    top: number;
    camera: typeof HOME;
    row: number | null;
    moved: boolean;
  } | null>(null);
  const fit = Math.min(width / (width < 550 ? 3850 : 4060), height / 4190);
  const scale = fit * camera.zoom;
  const kilometer = (scale * 10000) / 111.2;
  const distance = [10, 5, 2, 1, 0.5, 0.2].find(length => length * kilometer <= 110) ?? 0.1;
  const transform = `translate(${width / 2} ${height / 2}) scale(${scale * LONGITUDE_SCALE} ${scale}) translate(${-camera.east} ${-camera.south})`;
  const focus = highlighted ?? hover?.row ?? selected;

  function zoomBy(factor: number, left = 0, top = 0) {
    setHover(null);
    setCamera(previous => {
      const zoom = Math.min(12, Math.max(1, previous.zoom * factor));
      const shift = (1 / previous.zoom - 1 / zoom) / fit;
      return zoom === 1
        ? HOME
        : {
            zoom,
            east: previous.east + (left * shift) / LONGITUDE_SCALE,
            south: previous.south + top * shift
          };
    });
  }

  const wheel = React.useEffectEvent((event: WheelEvent) => {
    event.preventDefault();
    const bounds = viewport.current!.getBoundingClientRect();
    zoomBy(
      Math.exp(-Math.max(-200, Math.min(200, event.deltaY)) * 0.003),
      event.clientX - bounds.left - width / 2,
      event.clientY - bounds.top - height / 2
    );
  });
  React.useLayoutEffect(() => {
    const element = viewport.current!;
    const observer = new ResizeObserver(([entry]) =>
      setSize({width: entry.contentRect.width, height: entry.contentRect.height})
    );
    observer.observe(element);
    const handleWheel = (event: WheelEvent) => wheel(event);
    element.addEventListener('wheel', handleWheel, {passive: false});
    return () => {
      observer.disconnect();
      element.removeEventListener('wheel', handleWheel);
    };
  }, []);

  const features = React.useMemo(
    () =>
      polygons.map((path, row) => (
        <path
          key={row}
          data-row={row}
          d={path}
          fill={colors[row]}
          opacity={visible.has(row) ? 1 : 0.105}
          vectorEffect="non-scaling-stroke"
        />
      )),
    [colors, visible]
  );

  return (
    <div className="tract-map" data-dark={layers.dark}>
      <svg
        ref={viewport}
        aria-label="Chicago census tract map"
        role="img"
        width="100%"
        height="100%"
        onPointerDown={event => {
          if (event.button !== 0 || !event.isPrimary) return;
          setOpen(false);
          const row = (event.target as SVGElement).getAttribute('data-row');
          drag.current = {
            left: event.clientX,
            top: event.clientY,
            camera,
            row: row === null ? null : Number(row),
            moved: false
          };
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={event => {
          if (!event.isPrimary) return;
          const start = drag.current;
          if (start) {
            const horizontal = event.clientX - start.left,
              vertical = event.clientY - start.top;
            if (Math.hypot(horizontal, vertical) < 4 && !start.moved) return;
            start.moved = true;
            setHover(null);
            setCamera({
              ...start.camera,
              east: start.camera.east - horizontal / scale / LONGITUDE_SCALE,
              south: start.camera.south - vertical / scale
            });
          } else {
            const row = (event.target as SVGElement).getAttribute('data-row');
            const bounds = event.currentTarget.getBoundingClientRect();
            setHover(
              row === null
                ? null
                : {
                    row: Number(row),
                    left: Math.max(6, Math.min(width - 210, event.clientX - bounds.left + 14)),
                    top: Math.max(6, event.clientY - bounds.top - 82)
                  }
            );
          }
        }}
        onPointerUp={event => {
          if (!event.isPrimary) return;
          const start = drag.current;
          if (start && !start.moved) onSelect(start.row === selected ? null : start.row);
          drag.current = null;
          setHover(null);
        }}
        onPointerLeave={() => setHover(null)}
        onPointerCancel={() => {
          drag.current = null;
          setHover(null);
        }}
        onDoubleClick={() => zoomBy(1.5)}
      >
        <g transform={transform}>
          {layers.streets && (
            <g fill="none" pointerEvents="none">
              {streets.map((path, index) => (
                <path
                  key={index}
                  d={path}
                  stroke={`var(--road${index})`}
                  strokeWidth={[0.75, 1.65, 2.6][index]}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </g>
          )}
          <path d={water} fill="var(--water)" pointerEvents="none" />
          <g
            fillRule="evenodd"
            stroke={layers.borders ? '#ffffffba' : 'none'}
            strokeWidth={0.63}
            opacity={opacity / 100}
            className="tract-fills"
          >
            {features}
          </g>
          {focus !== null && (
            <g fill="none" pointerEvents="none">
              {['#17213a', '#ffffff'].map((color, index) => (
                <path
                  key={color}
                  d={polygons[focus]}
                  stroke={color}
                  strokeWidth={index ? 2 : 4}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </g>
          )}
        </g>
        {layers.labels && (
          <g pointerEvents="none" textAnchor="middle" className="map-labels">
            {getVisibleLabels(width, height, scale, camera).map(({name, city, left, top}) => (
              <text key={name} className={city ? 'suburb' : 'district'} x={left} y={top}>
                {name}
              </text>
            ))}
            <text
              className="lake-name"
              x={width / 2 + (1970 - camera.east) * LONGITUDE_SCALE * scale}
              y={height / 2 + (-790 - camera.south) * scale}
            >
              Lake Michigan
            </text>
          </g>
        )}
      </svg>
      {hover && (
        <div className="map-hover" style={{left: hover.left, top: hover.top}}>
          <strong>
            {getCommunity(hover.row)} · {getTract(hover.row)}
          </strong>
          <div>{field.format(field.values[hover.row])}</div>
        </div>
      )}
      <div className="map-actions">
        <button
          title="Map layers"
          aria-label="Map layers"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
        >
          <Icon name="layers" size={20} />
        </button>
        <div>
          <button
            title="Zoom in"
            aria-label="Zoom in"
            disabled={camera.zoom === 12}
            onClick={() => zoomBy(1.4)}
          >
            <Icon name="plus" size={20} />
          </button>
          <button
            title="Zoom out"
            aria-label="Zoom out"
            disabled={camera.zoom === 1}
            onClick={() => zoomBy(1 / 1.4)}
          >
            <Icon name="minus" size={20} />
          </button>
        </div>
        <button title="Fit to Chicago" aria-label="Fit to Chicago" onClick={() => setCamera(HOME)}>
          <Icon name="fit" size={20} />
        </button>
      </div>
      {open && (
        <div
          className="map-popover layer-options"
          onKeyDown={event => {
            if (event.key === 'Escape') setOpen(false);
          }}
        >
          <strong>Map layers</strong>
          {Object.entries(LAYERS).map(([key, label]) => (
            <label key={key}>
              <input
                type="checkbox"
                checked={layers[key as keyof typeof layers]}
                onChange={event => setLayers({...layers, [key]: event.target.checked})}
              />
              {label}
            </label>
          ))}
          <label>
            Fill opacity <output>{opacity}%</output>
            <input
              type="range"
              min="10"
              max="100"
              value={opacity}
              onChange={event => setOpacity(Number(event.target.value))}
            />
          </label>
        </div>
      )}
      <div className="map-scale" style={{width: distance * kilometer}}>
        {distance >= 1 ? `${distance} km` : `${distance * 1000} m`}
      </div>
      <div className="map-credit">US Census Bureau · City of Chicago · Natural Earth</div>
    </div>
  );
}
