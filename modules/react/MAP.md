# GIS map toolkit

Import from `@luma-contributors/react/map` in a React client. Use `DeckMapViewport`
for Deck on WebGPU or `MapViewport` for Canvas 2D. Both accept the same navigation,
editing and selection props. To consume an existing GPU result, mount the Deck
viewport under `<Analysis device={device}>` and pass its [resident overlay](WORKSPACE.md#resident-results)
in `layers`. The renderer and leased storage buffer share the device. Deck
indexes one float32 value or one packed RGBA8 color per row using its row attribute.
Deck can give a compute-only device a temporary canvas context. A device canvas
already mounted elsewhere is unavailable to the workspace renderer. A standalone Deck viewport reports failure via `onUnavailable`.
A Canvas fallback for a resident column needs host colors or a materialized layer.
For a resident raster use [TerrainMap](TERRAIN.md).

The [GIS workspace](WORKSPACE.md) selects Deck automatically and falls back to
Canvas. It keeps the camera, view history, selected feature, drawing tool and
committed vertices across renderer switches. Finish an active pointer drag
before switching. Both renderers share the EPSG:3857 camera and support PNG capture. Give the viewport a parent with a defined
height and a layout that stretches it, such as a grid. The optional buffer operation
loads separately from `@luma-contributors/react/map/buffer`.

## Map a point attribute by district

```ts
import {
  createMapStyle,
  getMapEncoding,
  getFeatureBounds,
  joinPointStatistics,
  measureFeature,
  parseMapFeatures,
  type MapOverlay
} from '@luma-contributors/react/map';

const districts = parseMapFeatures(districtGeoJSON);
const observations = parseMapFeatures('lon,lat,reading\n-73.98,40.75,12\n-73.99,40.74,8');
const features = joinPointStatistics(districts, observations, 'reading');
const style = {...createMapStyle('mean'), palette: 'Ocean'};
const values = features.map(({properties}) => {
  const mean = properties['mean'];
  return typeof mean === 'number' ? mean : NaN;
});
const encoding = getMapEncoding(style, values);
const overlay: MapOverlay = {id: 'districts', features, style, fills: encoding.fills};
const measurements = features.map(measureFeature);
const bounds = getFeatureBounds(features);
```

Pass `layers={[overlay]}`, `active={overlay.id}` and `initialBounds={bounds}`
to `MapViewport` for a nonempty layer. Supply one label per row, and control `selected`
and `highlighted` with row indices or `null`. Set `basemap`, `showLabels` and `showGrid`
to choose the background. The optional `context` supplies local geography, labels and credit.
The first overlay draws on top. Keep feature objects immutable because the renderer caches
paths by identity. Replace any changed feature object. If you reuse the array,
also pass a new overlay or map context so the renderer sees the update.

Use `StyleEditor` to change the style and recompute the encoding. Numeric values, fills,
categories and labels all follow the original row order. Nonfinite numbers get a separate
**No data** class. Use `encoding.classes` for legend colors, labels and counts. To compare
two fields, supply a second array of fills as `overlay.comparison` and control the viewport's
`split` fraction with `onSplit`. Style classes must be integers from 2 to 9.
Size must be greater than 0 and at most 128. Opacity ranges from 0 to 1.
Use a six-digit hex color. The empty field name is reserved for solid color.

## Spatial operations

- `joinPointCounts(areas, points)` adds a `count` per Polygon or MultiPolygon. Each Point
  or MultiPoint position contributes once per containing area. Shared boundaries count
  in both areas. Hole interiors are excluded and their boundaries count.
- `joinPointStatistics(areas, points, field)` also adds `validCount`, `sum`, `mean`,
  `min` and `max`. Each position inherits the source feature's value. Finite numbers and
  decimal strings, including exponent notation, contribute to statistics. Blank, missing
  and nonnumeric values still contribute to `count`. With no valid observations, the four
  statistics are `null` and `validCount` is zero. An overflowing running sum raises a
  `RangeError`. Both joins return new area features in
  input order, retaining IDs and geometry. They cap index candidates at five
  million. Count-only joins reject ambiguous existing point summary fields.
  The workspace can replace the summary fields of its own live join outputs.
- `measureFeature(feature)` returns `lengthMeters` and `areaSquareMeters`. Lines sum
  individual parts without connecting them. Polygons sum all perimeters and subtract holes
  from area regardless of winding. Points have two nulls and lines have null area.
  Measurements ignore elevation and use a sphere of radius 6,371,008.8 m. Distances follow
  short great-circle arcs. Spherical area treats each edge as linear in
  longitude and latitude and integrates that path on the sphere.
- `aggregateGrid(points, cellMeters)` returns occupied cells with counts. Width is approximate
  at each latitude band's midpoint. A point belongs to one cell, including on a grid edge.
  Joining the same points back to the grid can produce different counts on shared edges.

Use longitude then latitude in degrees. `parseMapFeatures` accepts a GeoJSON Feature or
FeatureCollection with point, line or polygon geometries, including multipart variants.
CSV needs longitude and latitude columns and keeps other cells as strings. Export GeoJSON
with `exportMapFeatures(features, 'geojson')` to preserve geometry. Supply
large integer feature IDs as strings to preserve every digit. CSV uses a
bounding-box midpoint and is limited to four million cells including its header.
The default spreadsheet-safe CSV escapes formula-like text. For interchange
that requires the original cells, call `exportMapFeatures(features, 'csv', 'raw')`.

The viewport shows one Web Mercator world up to about ±85.05113°. The scale bar gives
local ground distance at the view center. Bounds, canvas paths and planar point joins
use the supplied longitude range. Split shapes at the antimeridian for these operations.
Drawn and measured polygons are validated in both projected and geographic
coordinates. Each edge can span at most 180° of longitude. Buffers that would cross
the antimeridian require a different regional input. Great-circle distances
use the short longitude change across the dateline.

## Selection and keyboard controls

**Box select** and **Lasso select** default to **Centers**. Switch to **Intersections**
to include crossing lines, individual points in multipart features, boundary touches and
polygons enclosing the gesture. A gesture entirely within a hole misses the polygon.
The test uses projected geometry and ignores marker radius and stroke width.

`onFilter(rows)` receives original indices in layer order. Each gesture replaces the
spatial filter across the entire active layer. Intersect those rows with other filters
and pass the resulting set as `overlay.included` to dim excluded rows and skip them during
inspection. Canvas highlights and focus marks respect that same filter.
Use `selectMapRows(features, ring, getTransform(camera, size).screen, 'intersects')`
for the same query outside React. The ring uses viewport CSS pixels and closes automatically.

Focus the map or activate a tool to use the keyboard. Shift reduces arrow movement to one pixel.

| Tool | Controls |
| --- | --- |
| All | Plus and minus zoom. Home fits the layer. Escape cancels the tool. |
| Pan and inspect | Arrows pan. Enter inspects the center. Page Up and Page Down visit included features and fit their bounds. |
| Box | Move with arrows, press Space at one corner, move to the opposite corner and press Enter. |
| Lasso | Use arrows and Space to place vertices. Enter includes the current position and closes the selection. |
| Draw point | Move with arrows and press Space. |
| Draw line or polygon, measure distance or area | Use arrows and Space for each vertex. Backspace undoes the last vertex. Enter finishes. |

`onSelect` receives an index or `null`. `onDraw` receives a new GeoJSON feature.
Measurements stay in the viewport until the next measurement or tool change. A
`MapHandle` ref provides `fit(bounds)`, `locate([longitude, latitude])` and `capture()`.
Workspace capture returns a PNG data URL of the base map, excluding transient
highlights, sketch guides and HTML controls. A standalone `DeckMapViewport`
includes its capture overlays by default. Pass `captureTransientOverlays={false}`
to capture the base map without those overlays.

## Camera and bookmarks

The navigation button opens an inset, previous and next views, and local bookmarks.
Enter longitude, latitude and optionally zoom, or match a supplied place label.
The control uses no geocoder. While the map has focus, `[` and `]` step through
up to 50 past views. A continuous pan or pinch counts as one gesture.

`MapHandle.getCamera()` returns a copy of the center and zoom. Restore it with
`setCamera(camera)` for exact zoom, including levels above the fit cap of 16.
The zoom range is −2 to 22. `getBounds()` returns the current extent clipped
to the projected world. Bookmarks and navigation history last for one mount.
