// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {OrthographicView, type Deck} from '@deck.gl/core';
import {LineLayer, ScatterplotLayer, SolidPolygonLayer, TextLayer} from '@deck.gl/react/layers';
import {AnalysisDeckGL} from '@luma-contributors/react/core';
import {useAnalysisRow} from '@luma-contributors/react/statistics';
import {ReachabilityMap, useNetworkReachability} from '@luma-contributors/react/network';
import './routes.css';

type Position = [number, number];
type Street = {source: Position; target: Position; bridge: boolean};
type Junction = {position: Position; name: string; index: number; landmark: boolean};
const LANDMARKS = new Map([
  ['3,5', 'Market'],
  ['10,2', 'Library'],
  ['9,8', 'Harbor'],
  ['4,1', 'Gardens'],
  ['2,9', 'Station'],
  ['11,5', 'Museum']
]);

// Synthetic blocks in a local plane. Each bank follows the bend in the river.
function riverCenter(row: number) {
  return 0.74 * Math.sin(row * 0.68) - 0.085 * (row - 5);
}

function streetPosition(column: number, row: number): Position {
  const east = column > 6;
  const distance = column - 6.5;
  return [
    distance + (east ? 0.75 : -0.75) + riverCenter(row) * (1 - Math.abs(distance) * 0.065),
    row - 5 + distance * (east ? 0.09 : -0.13)
  ];
}

// Build each street once for Deck and both directed edges for the GPU search.
function makeDistrict() {
  const junctions: Junction[] = [];
  const indices = new Map<string, number>();
  const streets: Street[] = [];
  const adjacency: Array<Array<{neighbor: number; minutes: number}>> = [];
  const parks: Position[][] = [];
  const westBank: Position[] = [];
  const eastBank: Position[] = [];
  for (let row = -16; row <= 26; row += 0.25) {
    westBank.push([riverCenter(row) - 0.74, row - 5]);
    eastBank.push([riverCenter(row) + 0.74, row - 5]);
  }
  for (let row = 0; row <= 10; row++) {
    for (let column = 0; column <= 13; column++) {
      const key = `${column},${row}`;
      const name = LANDMARKS.get(key);
      if (!name && Math.min(column, 13 - column) + Math.min(row, 10 - row) < 2) continue;
      const index = junctions.length;
      const position = streetPosition(column, row);
      indices.set(key, index);
      const address = `${String.fromCharCode(65 + column)} · ${row + 1}`;
      junctions.push({position, index, name: name ?? address, landmark: Boolean(name)});
      adjacency.push([]);
      function connect(otherColumn: number, otherRow: number, bridge = false) {
        const neighbor = indices.get(`${otherColumn},${otherRow}`);
        if (neighbor === undefined) return;
        const target = junctions[neighbor].position;
        const length = Math.hypot(target[0] - position[0], target[1] - position[1]);
        const minutes = Math.round((length * 1.25 + (bridge ? 0.5 : 0)) * 4) / 4;
        streets.push({source: position, target, bridge});
        adjacency[index].push({neighbor, minutes});
        adjacency[neighbor].push({neighbor: index, minutes});
      }
      connect(column, row - 1);
      if (column !== 7) connect(column - 1, row);
      else if ([1, 5, 9].includes(row)) connect(column - 1, row, true);
      if ((column === row + 1 && column < 7) || (column === row + 5 && column > 7))
        connect(column - 1, row - 1);
      if (
        ['4,2', '5,2', '4,3', '5,3', '10,7', '10,8', '11,7', '11,8', '2,6', '12,4'].includes(key)
      ) {
        parks.push([
          streetPosition(column - 1, row - 1),
          streetPosition(column, row - 1),
          position,
          streetPosition(column - 1, row)
        ]);
      }
    }
  }
  const offsets = new Uint32Array(junctions.length + 1);
  const neighbors = new Uint32Array(streets.length * 2);
  const weights = new Float32Array(neighbors.length);
  let edge = 0;
  for (const [node, links] of adjacency.entries()) {
    for (const link of links) {
      neighbors[edge] = link.neighbor;
      weights[edge++] = link.minutes;
    }
    offsets[node + 1] = edge;
  }
  return {
    junctions,
    streets,
    parks,
    river: [westBank.concat(eastBank.reverse())],
    landmarks: junctions.filter(junction => junction.landmark),
    positions: Float32Array.from(junctions.flatMap(junction => junction.position)),
    network: {offsets, neighbors, weights}
  };
}

const district = makeDistrict();
const mapView = new OrthographicView({id: 'walking-map'});
function fitDistrict({width, height}: {width: number; height: number}) {
  const scale = Math.max(1, Math.min((width - 36) / 16, (height - 168) / 12));
  const zoom = Math.log2(scale);
  return {target: [0, 0.5] as Position, zoom, minZoom: zoom - 1, maxZoom: zoom + 3};
}
const getSource = (street: Street) => street.source;
const getTarget = (street: Street) => street.target;
const getJunctionPosition = (junction: Junction) => junction.position;

const PlaceOptions = React.memo(function PlaceOptions() {
  return (
    <>
      {district.landmarks.map(({index, name}) => (
        <option key={index} value={index}>
          {name}
        </option>
      ))}
      <optgroup label="Intersections">
        {district.junctions
          .filter(junction => !junction.landmark)
          .map(({index, name}) => (
            <option key={index} value={index}>
              {name}
            </option>
          ))}
      </optgroup>
    </>
  );
});

export default function Routes({onRetry}: {onRetry: () => void}) {
  const [origin, setOrigin] = React.useState(
    () => district.landmarks.find(place => place.name === 'Market')!.index
  );
  const [minutes, setMinutes] = React.useState(10);
  const [destination, setDestination] = React.useState<number | null>(null);
  const [initialView, setView] = React.useState(() => fitDistrict({width: 900, height: 720}));
  const [failure, setFailure] = React.useState<Error>();
  const deck = React.useRef<Deck | null>(null);
  const attachDeck = React.useCallback((instance: Deck | null) => {
    deck.current = instance;
  }, []);
  const resize = React.useCallback(
    (size: {width: number; height: number}) => setView(fitDistrict(size)),
    []
  );
  const {result, status, error, run} = useNetworkReachability({
    network: district.network,
    startNode: origin
  });
  const issue = failure ?? error;
  const source = React.useMemo(() => result && {readRow: result.readCost}, [result]);
  const inspection = useAnalysisRow(source, destination);
  const cost = inspection?.row;
  const radius = Math.min(7, Math.max(4, Math.pow(2, initialView.zoom) * 0.2));
  const markers = React.useMemo(
    () =>
      destination === null || destination === origin
        ? [district.junctions[origin]]
        : [district.junctions[origin], district.junctions[destination]],
    [origin, destination]
  );

  return (
    <main className="network-demo">
      <section className="map" aria-label="Synthetic walking network">
        <AnalysisDeckGL<OrthographicView>
          retainAnalysis={result?.retain}
          views={mapView}
          controller
          initialViewState={initialView}
          onResize={resize}
          onError={setFailure}
          onDeckChange={attachDeck}
        >
          <SolidPolygonLayer<Position[]>
            id="river"
            data={district.river}
            getPolygon={polygon => polygon}
            getFillColor={[186, 221, 233]}
          />
          <SolidPolygonLayer<Position[]>
            id="parks"
            data={district.parks}
            getPolygon={polygon => polygon}
            getFillColor={[213, 232, 205]}
          />
          <LineLayer<Street>
            id="street-borders"
            data={district.streets}
            getSourcePosition={getSource}
            getTargetPosition={getTarget}
            getWidth={street => (street.bridge ? 9 : 5)}
            getColor={[255, 255, 255]}
          />
          <LineLayer<Street>
            id="streets"
            data={district.streets}
            getSourcePosition={getSource}
            getTargetPosition={getTarget}
            getWidth={street => (street.bridge ? 4 : 1.5)}
            getColor={street => (street.bridge ? [95, 124, 134] : [164, 185, 190])}
          />
          <ScatterplotLayer<Junction>
            id="selected-places"
            data={markers}
            getPosition={getJunctionPosition}
            getRadius={radius + 4}
            radiusUnits="pixels"
            filled={false}
            stroked
            getLineWidth={2}
            lineWidthUnits="pixels"
            getLineColor={[25, 57, 66]}
          />
          {result && (
            <ReachabilityMap
              id="intersections"
              result={result}
              positions={district.positions}
              maximumCost={minutes}
              radius={radius}
              onSelect={setOrigin}
            />
          )}
          <TextLayer<Junction>
            id="place-names"
            data={district.landmarks}
            getText={junction => junction.name}
            getPosition={getJunctionPosition}
            getPixelOffset={[0, -radius - 14]}
            getColor={[27, 52, 61]}
            getSize={radius < 6 ? 10 : 13}
            fontFamily="sans-serif"
            fontWeight={600}
            background
            backgroundPadding={[4, 2]}
            backgroundBorderRadius={4}
            getBackgroundColor={[255, 255, 255, 234]}
          />
        </AnalysisDeckGL>
        <div className="legend">
          <div className="walk-scale">
            <strong>Walking time</strong>
            <div className="gradient" />
            <div className="split">
              <span>0</span>
              <span>{minutes} min</span>
            </div>
          </div>
          <div>
            <i style={{background: '#ffa30d'}} />
            Start
          </div>
          <div>
            <i style={{background: '#b8bfc7'}} />
            Over budget
          </div>
        </div>
        <div className="tools">
          <button
            onClick={() => {
              const instance = deck.current;
              if (!instance) return;
              const {initialViewState} = instance.props;
              instance.setProps({initialViewState: null});
              instance.setProps({initialViewState});
            }}
          >
            Reset view
          </button>
        </div>
        <p className="hint">Select any intersection to start there.</p>
        {issue && (
          <div className="message" role="alert">
            <p>{issue.message}</p>
            <button onClick={() => (failure ? onRetry() : run())}>Retry</button>
          </div>
        )}
      </section>
      <aside>
        <section>
          <div className="split">
            <h2>Walking range</h2>
            <span data-status={issue ? 'error' : status}>
              {issue ? 'Unavailable' : result ? 'WebGPU' : 'Preparing…'}
            </span>
          </div>
          <label>
            Starting point
            <select value={origin} onChange={event => setOrigin(Number(event.target.value))}>
              <PlaceOptions />
            </select>
          </label>
          <div className="split">
            <label htmlFor="walk-budget">Walking budget</label>
            <output htmlFor="walk-budget">{minutes} min</output>
          </div>
          <input
            id="walk-budget"
            type="range"
            min="1"
            max="25"
            value={minutes}
            onChange={event => setMinutes(event.target.valueAsNumber)}
          />
          <div className="split scale">
            <span>1 min</span>
            <span>25 min</span>
          </div>
        </section>
        <section>
          <h2>Check a walk</h2>
          <label>
            Destination
            <select
              value={destination ?? ''}
              onChange={event =>
                setDestination(event.target.value === '' ? null : Number(event.target.value))
              }
            >
              <option value="">Choose a place</option>
              <PlaceOptions />
            </select>
          </label>
          <div className="walk-result" aria-live="polite">
            {destination === null ? (
              <p>
                Choose a destination to see the shortest walking time from{' '}
                {district.junctions[origin].name}.
              </p>
            ) : inspection?.error ? (
              <p role="alert">{inspection.error.message}</p>
            ) : cost === undefined ? (
              <p>Calculating…</p>
            ) : (
              <>
                <strong>{Number.isFinite(cost) ? `${cost} min` : 'Unreachable'}</strong>{' '}
                <span>{cost <= minutes ? 'Within budget' : 'Over budget'}</span>
              </>
            )}
          </div>
        </section>
        <section className="notes">
          <h2>Two banks, three bridges</h2>
          <p>
            This synthetic district has {district.junctions.length} intersections and{' '}
            {district.streets.length} two-way streets. Crossing the river adds half a minute to the
            walking time for each bridge.
          </p>
          <p>
            Try walking from Market to Museum, then move the start to Library. The map colors each
            intersection by the fastest walk from your start.
          </p>
          <small>
            Changing the start runs a new GPU search. Moving the budget slider only updates the map
            colors.
          </small>
        </section>
      </aside>
    </main>
  );
}
