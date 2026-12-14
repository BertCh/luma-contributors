// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {OrthographicView, type Deck, type OrthographicViewState} from '@deck.gl/core';
import {useDeck} from '@deck.gl/react';
import {LineLayer, ScatterplotLayer, TextLayer} from '@deck.gl/react/layers';
import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {
  AnalysisDeckGL,
  createIDWSession,
  createKrigingSession,
  createPointCloudSurfacesSession,
  createTerrainSession,
  definePipeline,
  type RasterCell,
  RasterMap,
  RasterProfile,
  type RasterProfileSample,
  SunDirectionDial,
  TerrainMap,
  type TerrainResult,
  usePipeline,
  useResidentColumn
} from '@luma-contributors/react';
import * as React from 'react';
import './surfaces.css';
import {readSurfaceProfile} from './surface-profile';

const WIDTH = 480;
const HEIGHT = 360;
const CELL_SIZE = 10;
const BOUNDS = [0, 0, WIDTH * CELL_SIZE, HEIGHT * CELL_SIZE] as const;
const GRID = {
  width: WIDTH,
  height: HEIGHT,
  affine: [CELL_SIZE, 0, 0, 0, -CELL_SIZE, BOUNDS[3]],
  pixelInterpretation: 'area'
} as const;
const VIEW = new OrthographicView({flipY: false});
const SAMPLE_COUNT = 64 * 48;
const SAMPLE_GRID = {
  width: WIDTH,
  height: HEIGHT,
  sampleCount: SAMPLE_COUNT,
  bounds: BOUNDS,
  maximumNeighborCount: 8
};
const SEARCH = {searchRadius: 320, minimumNeighborCount: 3, neighborCount: 8};
type Method = 'kriging' | 'idw' | 'cloud';
type Controls = {
  positions?: Buffer;
  values?: Buffer;
  parameter: number;
  azimuthDegrees: number;
  altitudeDegrees: number;
};
type Source = {
  elevation: Buffer;
  variance?: Buffer;
  canopy?: Buffer;
  isCurrent(): boolean;
  retain(): () => void;
};
type SourceSession = {encode(encoder: CommandEncoder, controls: Controls): Source; destroy(): void};
type Relief = {terrain: TerrainResult; source: Source};

// Two sampling schemes for the same synthetic landscape, in a local metre grid.
// The formula supplies observations only. Interpolation and surface analysis run on the GPU.
function mountain(east: number, north: number) {
  const ridge = east + 0.44 * north + 190 * Math.sin(north / 315);
  const valley = east - 0.53 * north + 225 * Math.sin(north / 355);
  const crest = 1 - Math.abs(Math.sin(ridge / 675));
  const foothills = Math.sin(east / 260 + Math.sin(north / 180)) * Math.cos(north / 320);
  const terrain =
    540 +
    0.12 * north +
    530 * crest +
    115 * foothills +
    65 * Math.sin(ridge / 102 - north / 240) +
    38 * Math.cos(north / 62 + east / 140);
  return 800 + terrain * (1 - 0.85 * Math.exp(-(((valley - 1410) / 430) ** 2)));
}

function makeSurvey() {
  const positions = new Float32Array(SAMPLE_COUNT * 2);
  const values = new Float32Array(SAMPLE_COUNT);
  for (let index = 0; index < SAMPLE_COUNT; index++) {
    const east = 75 * ((index % 64) + 0.5 + 0.39 * Math.sin(index * 3.295));
    const north = 75 * (Math.floor(index / 64) + 0.5 + 0.39 * Math.cos(index * 1.842));
    positions[2 * index] = east;
    positions[2 * index + 1] = north;
    values[index] = mountain(east, north);
  }
  return {positions, values};
}
const SURVEY = makeSurvey();

async function createCloudSource(device: Device): Promise<SourceSession> {
  const pointCount = WIDTH * HEIGHT * 2;
  const positions = new Float32Array(pointCount * 3);
  const classifications = new Uint32Array(pointCount);
  for (let cell = 0; cell < WIDTH * HEIGHT; cell++) {
    const east = ((cell % WIDTH) + 0.5) * CELL_SIZE;
    const north = (Math.floor(cell / WIDTH) + 0.5) * CELL_SIZE;
    const ground = mountain(east, north);
    const density = Math.sin(east / 109 + Math.cos(north / 190)) * Math.cos(north / 205);
    const trees =
      Math.max(0, Math.min(1, (1900 - ground) / 350)) *
      Math.max(0, 15 + 16 * density + 3 * Math.sin(cell * 87.5));
    positions[cell * 6] = positions[cell * 6 + 3] = east;
    positions[cell * 6 + 1] = positions[cell * 6 + 4] = north;
    positions[cell * 6 + 2] = ground;
    positions[cell * 6 + 5] = ground + trees;
    classifications[cell * 2] = 2;
    classifications[cell * 2 + 1] = 5;
  }
  const session = await createPointCloudSurfacesSession(device, {
    pointCount,
    grid: {width: WIDTH, height: HEIGHT, cellSize: CELL_SIZE, origin: [0, 0]}
  });
  const buffers: Buffer[] = [];
  function upload(data: Float32Array | Uint32Array) {
    const buffer = device.createBuffer({data, usage: Buffer.STORAGE});
    buffers.push(buffer);
    return buffer;
  }
  function destroy() {
    session.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
  try {
    const input = {positions: upload(positions), classifications: upload(classifications)};
    return {
      encode(encoder) {
        const {terrain, canopy, retain, isCurrent} = session.encode(encoder, input);
        return {elevation: terrain, canopy, retain, isCurrent};
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

async function createSource(device: Device, method: Method): Promise<SourceSession> {
  if (method === 'cloud') return createCloudSource(device);
  if (method === 'kriging') {
    const session = await createKrigingSession(device, SAMPLE_GRID);
    return {
      encode(encoder, {positions, values, parameter}) {
        if (!positions || !values) throw new Error('Survey inputs unavailable');
        const prediction = session.encode(encoder, {
          positions,
          values,
          settings: {
            ...SEARCH,
            variogram: {model: 'gaussian', range: parameter, sill: 90000, nugget: 20}
          }
        });
        return {
          elevation: prediction.values,
          variance: prediction.variance,
          retain: prediction.retain,
          isCurrent: prediction.isCurrent
        };
      },
      destroy: session.destroy
    };
  }
  const session = await createIDWSession(device, SAMPLE_GRID);
  return {
    encode(encoder, {positions, values, parameter}) {
      if (!positions || !values) throw new Error('Survey inputs unavailable');
      const prediction = session.encode(encoder, {
        positions,
        values,
        settings: {...SEARCH, power: parameter}
      });
      return {
        elevation: prediction.values,
        retain: prediction.retain,
        isCurrent: prediction.isCurrent
      };
    },
    destroy: session.destroy
  };
}

// One command buffer feeds the resident elevation band to terrain. Lighting edits only
// enqueue the derivative passes. A band switch updates Deck without entering this pipeline.
const reliefPipeline = definePipeline<Method, Controls, Relief>({
  inputKey: ({positions, values, parameter, azimuthDegrees, altitudeDegrees}) => [
    positions,
    values,
    parameter,
    azimuthDegrees,
    altitudeDegrees
  ],
  async create(device, method) {
    const source = await createSource(device, method);
    try {
      const terrain = await createTerrainSession(device, {grid: GRID});
      let previous: {controls: Controls; source: Source} | undefined;
      return {
        run(controls) {
          const encoder = device.createCommandEncoder();
          try {
            const prediction =
              previous?.source.isCurrent() &&
              controls.parameter === previous.controls.parameter &&
              controls.values === previous.controls.values &&
              controls.positions === previous.controls.positions
                ? previous.source
                : source.encode(encoder, controls);
            const result = terrain.encode(encoder, {
              elevation: prediction.elevation,
              retainElevation: prediction.retain,
              azimuthDegrees: controls.azimuthDegrees,
              altitudeDegrees: controls.altitudeDegrees
            });
            device.submit(encoder.finish());
            previous = {controls, source: prediction};
            return {terrain: result, source: prediction};
          } catch (error) {
            encoder.destroy();
            throw error;
          }
        },
        destroy() {
          terrain.destroy();
          source.destroy();
        }
      };
    } catch (error) {
      source.destroy();
      throw error;
    }
  }
});

const BANDS = {
  relief: ['Shaded relief', '900 m', '2,250 m'],
  elevation: ['Elevation', '900 m', '2,250 m'],
  slope: ['Slope', '0°', '65°'],
  aspect: ['Aspect', 'North', 'East', 'South', 'West', 'North'],
  hillshade: ['Hillshade', 'Shadow', 'Sunlit'],
  variance: ['Kriging variance', '0 m²', '600 m²+'],
  canopy: ['Canopy height', '0 m', '34 m']
} as const;
type Band = keyof typeof BANDS;

type Transect = {start: RasterCell; end: RasterCell};
const CENTER_LINE: Transect = {
  start: {column: 0, row: HEIGHT / 2},
  end: {column: WIDTH - 1, row: HEIGHT / 2}
};
const UNITS = {
  elevation: ' m',
  slope: '°',
  aspect: '°',
  hillshade: '',
  variance: ' m²',
  canopy: ' m'
};

function cellPosition({column, row}: RasterCell): [number, number] {
  return [(column + 0.5) * CELL_SIZE, (HEIGHT - row - 0.5) * CELL_SIZE];
}

function ProfileLayers({
  line,
  drawing,
  cursor
}: {
  line: Transect;
  drawing: RasterCell[] | null;
  cursor?: RasterCell;
}) {
  const endpoints = drawing ?? [line.start, line.end];
  return (
    <>
      {!drawing &&
        [5, 2].map(width => (
          <LineLayer<Transect>
            key={width}
            id={'profile-line-' + width}
            data={[line]}
            getSourcePosition={segment => cellPosition(segment.start)}
            getTargetPosition={segment => cellPosition(segment.end)}
            getWidth={width}
            getColor={width === 5 ? [255, 255, 255] : [52, 85, 220]}
          />
        ))}
      <TextLayer<RasterCell>
        id="profile-endpoints"
        data={endpoints}
        getPosition={cellPosition}
        getPixelOffset={[0, -16]}
        getText={(_, {index}) => (index ? 'B' : 'A')}
        getSize={13}
        getColor={[255, 255, 255]}
        background
        backgroundPadding={[4, 2]}
        backgroundBorderRadius={4}
        getBackgroundColor={[38, 63, 168]}
      />
      {!drawing && cursor && (
        <ScatterplotLayer<RasterCell>
          id="profile-marker"
          data={[cursor]}
          getPosition={cellPosition}
          radiusUnits="pixels"
          getRadius={6}
          stroked
          lineWidthUnits="pixels"
          getLineWidth={2}
          getLineColor={[23, 34, 56]}
          getFillColor={[255, 190, 68]}
        />
      )}
    </>
  );
}

type Measurement = {
  result: Relief;
  line: Transect;
  band: Band;
  samples?: RasterProfileSample[];
  error?: string;
};

function SurfaceLayers({band, result}: {band: Band; result: Relief}) {
  const {terrain, source} = result;
  if (band === 'variance' || band === 'canopy') {
    const values = source[band];
    return values ? (
      <RasterMap
        values={values}
        width={WIDTH}
        height={HEIGHT}
        bounds={BOUNDS}
        domain={[0, band === 'variance' ? 600 : 34]}
        retain={source.retain}
      />
    ) : null;
  }
  if (band === 'relief' || band === 'elevation') {
    return (
      <>
        <TerrainMap
          id="elevation"
          result={terrain}
          band="elevation"
          bounds={BOUNDS}
          domain={[900, 2250]}
        />
        {band === 'relief' && (
          <TerrainMap id="illumination" result={terrain} bounds={BOUNDS} opacity={0.34} />
        )}
      </>
    );
  }
  return (
    <TerrainMap
      id="derivative"
      result={terrain}
      band={band}
      bounds={BOUNDS}
      domain={band === 'slope' ? [0, 65] : undefined}
    />
  );
}

function fitSurvey({width, height}: {width: number; height: number}): OrthographicViewState {
  const zoom = Math.log2(
    Math.max(0.05, Math.min((width - 22) / BOUNDS[2], (height - 22) / BOUNDS[3]))
  );
  return {target: [BOUNDS[2] / 2, BOUNDS[3] / 2, 0], zoom, minZoom: zoom - 1, maxZoom: zoom + 5};
}

// Leave camera control to Deck and unproject transect clicks through its live viewport.
function SurveyCamera({renderer}: {renderer: React.RefObject<Deck | null>}) {
  const deck = useDeck();
  React.useLayoutEffect(() => {
    renderer.current = deck;
    return () => {
      renderer.current = null;
    };
  }, [deck, renderer]);
  return null;
}

export default function Surfaces({onRetry}: {onRetry: () => void}) {
  const [method, setMethod] = React.useState<Method>('kriging');
  const [band, setBand] = React.useState<Band>('relief');
  const [azimuth, setAzimuth] = React.useState(315);
  const [altitude, setAltitude] = React.useState(35);
  const [range, setRange] = React.useState(520);
  const [power, setPower] = React.useState(2);
  const [failure, setFailure] = React.useState<Error>();
  const [initialView, setInitialView] = React.useState(() => fitSurvey({width: 900, height: 720}));
  const deck = React.useRef<Deck | null>(null);
  const [open, setOpen] = React.useState(false);
  const [line, setLine] = React.useState(CENTER_LINE);
  const [drawing, setDrawing] = React.useState<RasterCell[] | null>(null);
  const [measurement, setMeasurement] = React.useState<Measurement>();
  const [selected, setSelected] = React.useState(0);
  const resize = React.useCallback(
    (size: {width: number; height: number}) => setInitialView(fitSurvey(size)),
    []
  );
  const cloud = method === 'cloud';
  const kriging = method === 'kriging';
  const positions = useResidentColumn(SURVEY.positions, SURVEY.positions.length, {enabled: !cloud});
  const values = useResidentColumn(SURVEY.values, SURVEY.values.length, {enabled: !cloud});
  const {status, error, result, run} = usePipeline(
    reliefPipeline,
    method,
    {
      positions: positions.result?.buffer,
      values: values.result?.buffer,
      parameter: cloud ? 0 : kriging ? range : power,
      azimuthDegrees: azimuth,
      altitudeDegrees: altitude
    },
    {enabled: cloud || Boolean(positions.result && values.result)}
  );
  const issue = failure ?? positions.error ?? values.error ?? error;
  const [label, ...stops] = BANDS[band];
  const lit = band === 'relief' || band === 'hillshade';
  const field = band === 'relief' ? 'elevation' : band;
  const current =
    measurement &&
    measurement.result === result &&
    measurement.line === line &&
    measurement.band === field
      ? measurement
      : undefined;
  const pending = current && !current.samples && !current.error;

  async function measure() {
    if (!result || pending) return;
    const request = {result, line, band: field};
    setMeasurement(request);
    setSelected(0);
    try {
      const samples = await readSurfaceProfile(result, field, {
        ...line,
        width: WIDTH,
        height: HEIGHT,
        cellSize: CELL_SIZE
      });
      setMeasurement(previous => (previous === request ? {...request, samples} : previous));
    } catch (reason) {
      setMeasurement(previous =>
        previous === request ? {...request, error: String(reason)} : previous
      );
    }
  }

  function placeEndpoint(event: React.MouseEvent<HTMLDivElement>) {
    const viewport = deck.current?.getViewports()[0];
    if (!drawing || !viewport) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    const [east, north] = viewport.unproject([
      event.clientX - bounds.left,
      event.clientY - bounds.top
    ]);
    const column = Math.floor(east / CELL_SIZE);
    const row = Math.floor((BOUNDS[3] - north) / CELL_SIZE);
    if (column < 0 || column >= WIDTH || row < 0 || row >= HEIGHT) return;
    const start = drawing[0];
    if (!start) setDrawing([{column, row}]);
    else if (column !== start.column || row !== start.row) {
      setLine({start, end: {column, row}});
      setDrawing(null);
      setMeasurement(undefined);
    }
  }

  return (
    <main className="surfaces">
      <div className="surface-stage">
        <section className="map" aria-label="Synthetic mountain survey">
          <AnalysisDeckGL<OrthographicView>
            retainAnalysis={result?.terrain.retain}
            views={VIEW}
            controller
            initialViewState={initialView}
            onResize={resize}
            onError={setFailure}
          >
            <SurveyCamera renderer={deck} />
            {result && <SurfaceLayers band={band} result={result} />}
            {open && (
              <ProfileLayers line={line} drawing={drawing} cursor={current?.samples?.[selected]} />
            )}
          </AnalysisDeckGL>
          {drawing && <div className="surface-drawing" onClick={placeEndpoint} />}
          <div className="legend">
            <strong>{label}</strong>
            <div className="gradient" data-band={band} />
            <div className="split">
              {stops.map((text, index) => (
                <span key={index}>{text}</span>
              ))}
            </div>
          </div>
          <div className="tools">
            <button
              aria-expanded={open}
              onClick={() => {
                setOpen(!open);
                setDrawing(null);
              }}
            >
              Cross-section
            </button>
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
          {issue ? (
            <div className="message" role="alert">
              <p>{issue.message}</p>
              <button onClick={() => (error && !failure ? run() : onRetry())}>Retry</button>
            </div>
          ) : !result ? (
            <div className="message" role="status">
              Building terrain…
            </div>
          ) : null}
          <p className="hint">
            {drawing
              ? drawing.length
                ? 'Choose a different cell for B'
                : 'Choose point A on the raster'
              : 'Synthetic survey · 4.8 × 3.6 km · 10 m cells'}
          </p>
        </section>
        {open && (
          <section className="surface-section" aria-label="Cross-section">
            <div className="surface-actions">
              <button onClick={() => setDrawing(drawing ? null : [])}>
                {drawing ? 'Cancel' : 'Draw line'}
              </button>
              <button disabled={Boolean(drawing)} onClick={() => setLine(CENTER_LINE)}>
                Center line
              </button>
              <button disabled={!result || Boolean(drawing) || pending} onClick={measure}>
                {pending ? 'Reading…' : 'Read profile'}
              </button>
            </div>
            {drawing ? (
              <small>Tap two cells on the map to set the start and end.</small>
            ) : current?.error ? (
              <div role="alert">{current.error}</div>
            ) : current?.samples ? (
              <RasterProfile
                samples={current.samples}
                label={BANDS[field][0]}
                unit={UNITS[field]}
                distanceUnit="m"
                circular={field === 'aspect'}
                selected={selected}
                onSelect={setSelected}
              />
            ) : (
              <small>{BANDS[field][0]} · Up to 64 samples from A to B</small>
            )}
          </section>
        )}
      </div>
      <aside>
        <section>
          <div className="surface-heading">
            <h2>Elevation source</h2>
            <span data-status={issue ? 'error' : status}>
              {issue ? 'Unavailable' : result ? 'WebGPU' : 'Preparing…'}
            </span>
          </div>
          <div className="methods">
            {(['kriging', 'idw', 'cloud'] as const).map(key => (
              <button
                key={key}
                aria-pressed={method === key}
                onClick={() => {
                  if (method === key) return;
                  setMethod(key);
                  if (band === 'variance' || band === 'canopy') setBand('relief');
                }}
              >
                {key === 'kriging' ? 'Kriging' : key === 'idw' ? 'IDW' : 'Point cloud'}
              </button>
            ))}
          </div>
          {!cloud && (
            <div className="split">
              <label htmlFor="surface-parameter">
                {kriging ? 'Variogram range' : 'Distance power'}
              </label>
              <select
                id="surface-parameter"
                value={kriging ? range : power}
                onChange={event => (kriging ? setRange : setPower)(Number(event.target.value))}
              >
                {(kriging ? [180, 320, 520, 760] : [0, 1, 2, 3, 4]).map(value => (
                  <option key={value} value={value}>
                    {value}
                    {kriging ? ' m' : ''}
                  </option>
                ))}
              </select>
            </div>
          )}
          <small>
            {cloud
              ? '345,600 synthetic returns · LAS classes 2 and 5'
              : '3,072 survey points · 8 nearest within 320 m'}
          </small>
        </section>
        <section>
          <h2>Terrain</h2>
          <label>
            Surface band
            <select value={band} onChange={event => setBand(event.target.value as Band)}>
              {(Object.keys(BANDS) as Band[])
                .filter(key => (key !== 'variance' || kriging) && (key !== 'canopy' || cloud))
                .map(key => (
                  <option key={key} value={key}>
                    {BANDS[key][0]}
                  </option>
                ))}
            </select>
          </label>
          <SunDirectionDial
            azimuthDegrees={azimuth}
            altitudeDegrees={altitude}
            disabled={!lit}
            onChange={direction => {
              setAzimuth(direction.azimuthDegrees);
              setAltitude(direction.altitudeDegrees);
            }}
          />
          <small>
            {lit
              ? 'Drag clockwise from north for bearing, toward the center for higher sun.'
              : 'Choose shaded relief or hillshade to adjust the sun.'}
          </small>
        </section>
        <section className="notes">
          <h2>Reading the surface</h2>
          <p>
            {kriging
              ? 'Ordinary kriging estimates elevation from nearby survey points. Switch to variance to see where the illustrative Gaussian model is less certain.'
              : cloud
                ? 'Each cell has a ground return and a vegetation return. Canopy height measures the difference between the highest return and the ground.'
                : 'Inverse distance weighting favors nearby observations. Raise the power to emphasize the closest points, or choose zero for equal weights.'}
          </p>
          <p>
            All three sources sample the same simulated mountain valley. Slope measures steepness.
            Aspect shows the downhill direction.
          </p>
        </section>
      </aside>
    </main>
  );
}
