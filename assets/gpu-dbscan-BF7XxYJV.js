import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-compaction-By9Qv3eQ.js";import{t as i}from"./gpu-flag-offsets-CldO7WWq.js";import{t as a}from"./gpu-group-aggregation-DVEv2MBW.js";import{r as o,s,t as c,u as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as u,D as d,O as f,j as p,s as ee,w as m,y as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as _}from"./spatial-output-validation-j0DABPkV.js";import{i as v,n as y}from"./key-pair-grouping-DcTZfS57.js";import{d as b}from"./wgsl-common-BKrfDSni.js";import{t as x}from"./geodesic-wgsl-BfTTZBab.js";import{n as te,t as S}from"./point-neighbor-grid-index-VRPoS6gn.js";import{i as C,n as w,r as T}from"./spatial-clustering-parameters-DA-aVg2S.js";import{o as ne}from"./sorted-segment-sums-CXGMYNg_.js";import{n as E}from"./temporal-context-xddVhAJD.js";import{a as D,b as O,v as k}from"./spatial-context-DmS4L1rK.js";var A=`GPUDBSCAN`;function j(e,t,n,r=!1){let i=n!==void 0,a=i?String(Math.fround(n)):`1`,o=i?`return geodesicHaversineTerm(vec2<f32>(ax, ay), vec2<f32>(bx, by)) <= lattice.epsilonSquared;`:`let deltaX = bx - ax;
  let deltaY = by - ay;
  return deltaX * deltaX + deltaY * deltaY <= lattice.epsilonSquared;`;return`
${i?x:``}
const GEOGRAPHIC: bool = ${i};
const SPHERE_RADIUS: f32 = ${/[.e]/.test(a)?a:`${a}.0`};
const DEGREES_PER_RADIAN: f32 = 57.2957795130823;
const RADIANS_PER_DEGREE: f32 = 0.0174532925199433;
const COLUMNS: u32 = ${e}u;
const ROWS: u32 = ${t}u;
const NOISE: u32 = 0xffffffffu;
const CELL_MARGIN: f32 = 1.0009765625;

struct Lattice {
  valid: bool,
  minimumX: f32,
  minimumY: f32,
  maximumX: f32,
  maximumY: f32,
  cellWidth: f32,
  cellHeight: f32,
  columns: u32,
  rows: u32,
  epsilonSquared: f32,
  minimumSamples: u32${r?`,
  timeEpsilon: f32`:``}
}

${b}

fn readLattice() -> Lattice {
  var lattice: Lattice;
  lattice.cellWidth = 1.0;
  lattice.cellHeight = 1.0;
  lattice.columns = 1u;
  lattice.rows = 1u;
  lattice.epsilonSquared = 0.0;
  lattice.minimumSamples = 1u;${r?`
  lattice.timeEpsilon = 0.0;
  let timeEpsilon = parameters[parametersOffset + 6u];`:``}
  let minimumX = parameters[parametersOffset];
  let minimumY = parameters[parametersOffset + 1u];
  let maximumX = parameters[parametersOffset + 2u];
  let maximumY = parameters[parametersOffset + 3u];
  let epsilon = parameters[parametersOffset + 4u];
  let minimumSamplesValue = parameters[parametersOffset + 5u];
  let width = maximumX - minimumX;
  let height = maximumY - minimumY;
  // Planar: neighbors satisfy dx^2 + dy^2 <= epsilon^2, so a cell must be epsilon wide. Geographic:
  // the haversine term of neighbors is at most sin^2(epsilon / (2 R)).
  var epsilonSquared = epsilon * epsilon;
  var cellStepX = epsilon * CELL_MARGIN;
  var cellStepY = cellStepX;
  var inRange = epsilon >= ${l(T)} && epsilon <= ${l(w)};
  if (GEOGRAPHIC) {
    let halfAngle = 0.5 * epsilon / SPHERE_RADIUS;
    let sinHalf = sin(halfAngle);
    epsilonSquared = sinHalf * sinHalf;
    cellStepY = 2.0 * halfAngle * DEGREES_PER_RADIAN * CELL_MARGIN;
    let cosLatitude = cos(max(abs(minimumY), abs(maximumY)) * RADIANS_PER_DEGREE);
    let ratio = sinHalf / max(cosLatitude, 1e-6);
    cellStepX = select(2.0 * asin(ratio) * DEGREES_PER_RADIAN * CELL_MARGIN, 360.0, ratio >= 0.99);
    inRange = minimumX >= -180.0 && maximumX <= 180.0 && minimumY >= -90.0 && maximumY <= 90.0 &&
      halfAngle < 1.5707963;
  }
  lattice.valid = inRange &&
    isFiniteFloat(minimumX) && isFiniteFloat(minimumY) && isFiniteFloat(maximumX) &&
    isFiniteFloat(maximumY) && isFiniteFloat(epsilon) && isFiniteFloat(minimumSamplesValue) &&
    isFiniteFloat(width) && isFiniteFloat(height) && isFiniteFloat(epsilonSquared) &&
    isFiniteFloat(cellStepX) && isFiniteFloat(cellStepY) && epsilon > 0.0 && width >= 0.0 &&
    height >= 0.0${r?` &&
    isFiniteFloat(timeEpsilon) && timeEpsilon > 0.0`:``};
  if (!lattice.valid) {
    return lattice;
  }
  lattice.minimumX = minimumX;
  lattice.minimumY = minimumY;
  lattice.maximumX = maximumX;
  lattice.maximumY = maximumY;
  lattice.cellWidth = max(width / f32(COLUMNS), cellStepX);
  lattice.cellHeight = max(height / f32(ROWS), cellStepY);
  lattice.columns = min(COLUMNS - 1u, u32(floor(width / lattice.cellWidth))) + 1u;
  lattice.rows = min(ROWS - 1u, u32(floor(height / lattice.cellHeight))) + 1u;
  lattice.epsilonSquared = epsilonSquared;
  lattice.minimumSamples = u32(max(minimumSamplesValue, 0.0));${r?`
  lattice.timeEpsilon = timeEpsilon;`:``}
  return lattice;
}
${r?`
// Time filter of ST-DBSCAN: two points are related only when their relative times differ by at
// most the temporal epsilon. A non-finite time compares false, so such a point has no neighbor,
// not even itself, and ends as noise.
fn isWithinTime(lattice: Lattice, ta: f32, tb: f32) -> bool {
  return abs(tb - ta) <= lattice.timeEpsilon;
}
`:``}
fn isWithinEpsilon(lattice: Lattice, ax: f32, ay: f32, bx: f32, by: f32) -> bool {
  ${o}
}

fn isPointValid(lattice: Lattice, x: f32, y: f32) -> bool {
  return lattice.valid && isFiniteFloat(x) && isFiniteFloat(y) &&
    x >= lattice.minimumX && x <= lattice.maximumX &&
    y >= lattice.minimumY && y <= lattice.maximumY;
}

fn getCellColumn(lattice: Lattice, x: f32) -> u32 {
  return min(u32(floor((x - lattice.minimumX) / lattice.cellWidth)), lattice.columns - 1u);
}

fn getCellRow(lattice: Lattice, y: f32) -> u32 {
  return min(u32(floor((y - lattice.minimumY) / lattice.cellHeight)), lattice.rows - 1u);
}
`}function M(e,t=`true`,n=!1){let r=`let cell = cellRow * COLUMNS + cellColumn;
      let start = cellOffsets[cellOffsetsOffset + cell];
      let end = cellOffsets[cellOffsetsOffset + cell + 1u];
      for (var slot = start; slot < end && ${t}; slot++) {
        if (isWithinEpsilon(lattice, x, y, cellPositions[cellPositionsOffset + slot * 2u],
            cellPositions[cellPositionsOffset + slot * 2u + 1u])${n?` &&
            isWithinTime(lattice, time, cellTimes[cellTimesOffset + slot])`:``}) {
          let neighbor = sortedRows[sortedRowsOffset + slot];
          ${e}
        }
      }`;return`
  let column = getCellColumn(lattice, x);
  let row = getCellRow(lattice, y);
  let firstColumn = max(column, 1u) - 1u;
  let lastColumn = min(column + 1u, lattice.columns - 1u);
  let firstRow = max(row, 1u) - 1u;
  let lastRow = min(row + 1u, lattice.rows - 1u);
  for (var cellRow = firstRow; cellRow <= lastRow && ${t}; cellRow++) {
    for (var cellColumn = firstColumn; cellColumn <= lastColumn && ${t}; cellColumn++) {
      ${r}
    }
  }
  if (GEOGRAPHIC) {
    // Longitude is periodic: a neighbor across +-180 lies within one cell width of the point's
    // image at x - 360 or x + 360. Each image that reaches the bounds adds the columns its
    // interval covers, less the columns already scanned, so no point is visited twice. The slack
    // covers the rounding of x +- 360; a wider interval only adds candidates, which the haversine
    // test (periodic in longitude by itself) still decides.
    let imageSlack = 360.0 * 0x1p-20;
    var otherFirst = 1u;
    var otherLast = 0u;
    for (var wrapSide = 0u; wrapSide < 2u && ${t}; wrapSide++) {
      let image = x + select(-360.0, 360.0, wrapSide == 1u);
      let imageLow = image - lattice.cellWidth - imageSlack;
      let imageHigh = image + lattice.cellWidth + imageSlack;
      if (imageHigh < lattice.minimumX || imageLow > lattice.maximumX) {
        continue;
      }
      let wrappedFirst = getCellColumn(lattice, max(imageLow, lattice.minimumX));
      let wrappedLast = getCellColumn(lattice, min(imageHigh, lattice.maximumX));
      for (var cellRow = firstRow; cellRow <= lastRow && ${t}; cellRow++) {
        for (var cellColumn = wrappedFirst; cellColumn <= wrappedLast && ${t}; cellColumn++) {
          if ((cellColumn >= firstColumn && cellColumn <= lastColumn) ||
              (cellColumn >= otherFirst && cellColumn <= otherLast)) {
            continue;
          }
          ${r}
        }
      }
      otherFirst = wrappedFirst;
      otherLast = wrappedLast;
    }
  }`}var N=`if (index >= gridCount[gridCountOffset]) {
    return;
  }
  let point = sortedRows[sortedRowsOffset + index];
  let x = cellPositions[cellPositionsOffset + index * 2u];
  let y = cellPositions[cellPositionsOffset + index * 2u + 1u];`;function P(e){return e?`${N}
  let time = cellTimes[cellTimesOffset + index];`:N}function F(e){let t=e.cellTimes?[{name:`cellTimes`,view:e.cellTimes,type:`f32`,access:`read`}]:[];return[{name:`cellPositions`,view:e.cellPositions,type:`f32`,access:`read`},{name:`parameters`,view:e.parameters,type:`f32`,access:`read`},{name:`sortedRows`,view:e.sortedRows,type:`u32`,access:`read`},{name:`cellOffsets`,view:e.cellOffsets,type:`u32`,access:`read`},{name:`gridCount`,view:e.gridCount,type:`u32`,access:`read`},...t]}function I(e,t){return s(e,{id:t.id,operation:A,variant:`grid-positions`,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read`},{name:`gridPositions`,view:t.gridPositions,type:`f32`,access:`read_write`},{name:`rowIds`,view:t.rowIds,type:`u32`,access:`read_write`}],invocationCount:t.positions.length,declarations:`${j(t.gridSize[0],t.gridSize[1],t.geographicRadius)}
${S}`,body:`let lattice = readLattice();
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let valid = isPointValid(lattice, x, y);
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  let unit = getGridUnitPosition(lattice, x, y);
  gridPositions[gridPositionsOffset + index * 2u] = select(invalid, unit.x, valid);
  gridPositions[gridPositionsOffset + index * 2u + 1u] = select(invalid, unit.y, valid);
  rowIds[rowIdsOffset + index] = index;`})}function L(e,t){let n=t.variant===`cell-positions`,r=t.variant===`cell-core-flags`?`u32`:`f32`,i=n?`cellValues[cellValuesOffset + index * 2u] = values[valuesOffset + row * 2u];
  cellValues[cellValuesOffset + index * 2u + 1u] = values[valuesOffset + row * 2u + 1u];`:`cellValues[cellValuesOffset + index] = values[valuesOffset + row];`;return s(e,{id:t.id,operation:A,variant:t.variant,bindings:[{name:`values`,view:t.values,type:r,access:`read`},{name:`sortedRows`,view:t.sortedRows,type:`u32`,access:`read`},{name:`gridCount`,view:t.gridCount,type:`u32`,access:`read`},{name:`cellValues`,view:t.cellValues,type:r,access:`read_write`}],invocationCount:t.sortedRows.length,body:`if (index >= gridCount[gridCountOffset]) {
    return;
  }
  let row = sortedRows[sortedRowsOffset + index];
  ${i}`})}function re(e,t){let{boxCounts:n}=t,r=!!t.cellTimes;return s(e,{id:t.id,operation:A,variant:`${n?`core-dense-box`:`core`}${r?`-time`:``}`,bindings:[...F(t),{name:`coreFlags`,view:t.coreFlags,type:`u32`,access:`read_write`},...n?[{name:`boxCounts`,view:n,type:`u32`,access:`read`}]:[]],invocationCount:t.cellPositions.length,declarations:j(t.gridSize[0],t.gridSize[1],t.geographicRadius,r),body:`${P(r)}
  let lattice = readLattice();
  var isCore = 0u;
  if (isPointValid(lattice, x, y)) {
    ${n?`if (boxCounts[boxCountsOffset + point] >= lattice.minimumSamples) {
      isCore = 1u;
    } else {`:`{`}
      var neighborCount = 0u;
      ${M(`neighborCount++;`,`neighborCount < lattice.minimumSamples`,r)}
      isCore = select(0u, 1u, neighborCount >= lattice.minimumSamples);
    }
  }
  coreFlags[coreFlagsOffset + point] = isCore;`})}function R(e,t){return s(e,{id:t.id,operation:A,variant:`box-keys`,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read`},{name:`boxHigh`,view:t.boxHigh,type:`u32`,access:`read_write`},{name:`boxLow`,view:t.boxLow,type:`u32`,access:`read_write`}],invocationCount:t.positions.length,declarations:`${j(t.gridSize[0],t.gridSize[1],t.geographicRadius)}
const BOX_SIDE_FACTOR: f32 = 0.7;
const MAXIMUM_BOX_INDEX: f32 = 65536.0;`,body:`let lattice = readLattice();
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  var high = 0xffffffffu;
  var low = 0xffffffffu;
  if (isPointValid(lattice, x, y)) {
    let side = parameters[parametersOffset + 4u] * BOX_SIDE_FACTOR;
    let boxX = floor((x - lattice.minimumX) / side);
    let boxY = floor((y - lattice.minimumY) / side);
    if (boxX >= 0.0 && boxX < MAXIMUM_BOX_INDEX && boxY >= 0.0 && boxY < MAXIMUM_BOX_INDEX) {
      high = u32(boxX);
      low = u32(boxY);
    }
  }
  boxHigh[boxHighOffset + index] = high;
  boxLow[boxLowOffset + index] = low;`})}function z(e,t){return s(e,{id:t.id,operation:A,variant:`box-counts`,bindings:[{name:`sortedItems`,view:t.sortedItems,type:`u32`,access:`read`},{name:`groupIndex`,view:t.groupIndex,type:`u32`,access:`read`},{name:`groupStarts`,view:t.groupStarts,type:`u32`,access:`read`},{name:`boxHigh`,view:t.boxHigh,type:`u32`,access:`read`},{name:`boxCounts`,view:t.boxCounts,type:`u32`,access:`read_write`}],invocationCount:t.sortedItems.length,body:`let item = sortedItems[sortedItemsOffset + index];
  let group = groupIndex[groupIndexOffset + index] - 1u;
  let count = groupStarts[groupStartsOffset + group + 1u] - groupStarts[groupStartsOffset + group];
  boxCounts[boxCountsOffset + item] = select(0u, count, boxHigh[boxHighOffset + item] != 0xffffffffu);`})}function B(e,t){return s(e,{id:t.id,operation:A,variant:`parents-init`,bindings:[{name:`parents`,view:t.parents,type:`u32`,access:`read_write`}],invocationCount:t.parents.length,body:`parents[parentsOffset + index] = index;`})}function V(e,t){let n=!!t.cellTimes;return s(e,{id:t.id,operation:A,variant:n?`union-time`:`union`,bindings:[...F(t),{name:`cellCoreFlags`,view:t.cellCoreFlags,type:`u32`,access:`read`},{name:`parents`,view:t.parents,type:`atomic<u32>`,access:`read_write`}],invocationCount:t.cellPositions.length,declarations:`${j(t.gridSize[0],t.gridSize[1],t.geographicRadius,n)}
// Path halving: a visited node is a non-root forever, so any ancestor is a valid parent for it.
fn findRoot(start: u32) -> u32 {
  var current = start;
  loop {
    let parent = atomicLoad(&parents[parentsOffset + current]);
    if (parent == current) {
      return current;
    }
    let grandparent = atomicLoad(&parents[parentsOffset + parent]);
    if (grandparent != parent) {
      atomicStore(&parents[parentsOffset + current], grandparent);
    }
    current = parent;
  }
}

// Hooks the larger root under the smaller one; retries with fresh roots when another invocation
// hooked the larger root first (or the weak compare-exchange failed spuriously).
fn unite(first: u32, second: u32) {
  var a = findRoot(first);
  var b = findRoot(second);
  loop {
    if (a == b) {
      return;
    }
    let low = min(a, b);
    let high = max(a, b);
    let result = atomicCompareExchangeWeak(&parents[parentsOffset + high], high, low);
    if (result.exchanged) {
      return;
    }
    a = findRoot(low);
    b = findRoot(high);
  }
}`,body:`${P(n)}
  if (cellCoreFlags[cellCoreFlagsOffset + index] == 0u) {
    return;
  }
  let lattice = readLattice();
  ${M(`if (neighbor < point && cellCoreFlags[cellCoreFlagsOffset + slot] != 0u) {
            unite(point, neighbor);
          }`,`true`,n)}`})}function H(e,t){return s(e,{id:t.id,operation:A,variant:`resolve`,bindings:[{name:`coreFlags`,view:t.coreFlags,type:`u32`,access:`read`},{name:`parents`,view:t.parents,type:`u32`,access:`read`},{name:`rootLabels`,view:t.rootLabels,type:`u32`,access:`read_write`}],invocationCount:t.rootLabels.length,body:`var root = 0xffffffffu;
  if (coreFlags[coreFlagsOffset + index] != 0u) {
    root = index;
    loop {
      let parent = parents[parentsOffset + root];
      if (parent == root) {
        break;
      }
      root = parent;
    }
  }
  rootLabels[rootLabelsOffset + index] = root;`})}function U(e,t){let n=!!t.cellTimes;return s(e,{id:t.id,operation:A,variant:n?`border-time`:`border`,bindings:[...F(t),{name:`cellCoreFlags`,view:t.cellCoreFlags,type:`u32`,access:`read`},{name:`rootLabels`,view:t.rootLabels,type:`u32`,access:`read_write`}],invocationCount:t.cellPositions.length,declarations:j(t.gridSize[0],t.gridSize[1],t.geographicRadius,n),body:`${P(n)}
  if (cellCoreFlags[cellCoreFlagsOffset + index] != 0u) {
    return;
  }
  let lattice = readLattice();
  if (!isPointValid(lattice, x, y)) {
    return;
  }
  var bestRoot = NOISE;
  ${M(`if (cellCoreFlags[cellCoreFlagsOffset + slot] != 0u) {
            bestRoot = min(bestRoot, rootLabels[rootLabelsOffset + neighbor]);
          }`,`true`,n)}
  rootLabels[rootLabelsOffset + point] = bestRoot;`})}function W(e,t){return s(e,{id:t.id,operation:A,variant:`root-flags`,bindings:[{name:`coreFlags`,view:t.coreFlags,type:`u32`,access:`read`},{name:`rootLabels`,view:t.rootLabels,type:`u32`,access:`read`},{name:`rootFlags`,view:t.rootFlags,type:`u32`,access:`read_write`}],invocationCount:t.rootLabels.length,body:`let isRoot = coreFlags[coreFlagsOffset + index] != 0u &&
    rootLabels[rootLabelsOffset + index] == index;
  rootFlags[rootFlagsOffset + index] = select(0u, 1u, isRoot);`})}function G(e,t){let n=[{name:`rootLabels`,view:t.rootLabels,type:`u32`,access:`read`},{name:`clusterOffsets`,view:t.clusterOffsets,type:`u32`,access:`read`},{name:`labels`,view:t.labels,type:`u32`,access:`read_write`}],r=t.memberXs&&t.memberYs;return t.memberXs&&t.memberYs&&n.push({name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`memberXs`,view:t.memberXs,type:`f32`,access:`read_write`},{name:`memberYs`,view:t.memberYs,type:`f32`,access:`read_write`}),s(e,{id:t.id,operation:A,variant:`labels`,bindings:n,invocationCount:t.rootLabels.length,body:`let root = rootLabels[rootLabelsOffset + index];
  labels[labelsOffset + index] = select(clusterOffsets[clusterOffsetsOffset + min(root, INVOCATION_COUNT - 1u)], 0xffffffffu, root == 0xffffffffu);
  ${r?`memberXs[memberXsOffset + index] = positions[positionsOffset + index * 2u];
  memberYs[memberYsOffset + index] = positions[positionsOffset + index * 2u + 1u];`:``}`})}function K(e,t){return s(e,{id:t.id,operation:A,variant:`centroids`,bindings:[{name:`sizes`,view:t.sizes,type:`u32`,access:`read`},{name:`sumsX`,view:t.sumsX,type:`f32`,access:`read`},{name:`sumsY`,view:t.sumsY,type:`f32`,access:`read`},{name:`centroids`,view:t.centroids,type:`f32`,access:`read_write`}],invocationCount:t.sizes.length,body:`let size = sizes[sizesOffset + index];
  let divisor = f32(max(size, 1u));
  centroids[centroidsOffset + index * 2u] = select(0.0, sumsX[sumsXOffset + index] / divisor, size > 0u);
  centroids[centroidsOffset + index * 2u + 1u] = select(0.0, sumsY[sumsYOffset + index] / divisor, size > 0u);`})}var q=Object.freeze({...D,measure:`distance`}),J=`GPUDBSCAN`,Y=Object.freeze({encodings:Object.freeze([`float32-relative`])}),X=2**24-1;function Z(e){let t=n(e,[`id`,`spatialContext`,`positions`,`times`,`temporalContext`,`parameters`,`gridSize`,`sourceIds`,`output`,`sumOrder`,`denseBoxShortcut`]),r=n(t.output,[`labels`,`rootRows`,`coreFlags`,`clusterCount`,`clusters`,`clusterSizes`,`clusterCentroids`]),i=r.clusters&&n(r.clusters,[`ids`,`status`]);return Object.freeze({...t,gridSize:Object.freeze([...t.gridSize]),output:Object.freeze({...r,...i?{clusters:Object.freeze({...i,status:n(i.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`])})}:{}})})}var Q=class{id;props;spatialContext;temporalContext;geographicRadius;constructor(t){let n=Z(t);this.id=n.id??`spatial-clustering`,this.props=n;let r=this.id;this.spatialContext=O(r,n.spatialContext,q),e(r,this.spatialContext.coordinateSpace!==`longitude-latitude`||this.spatialContext.metric===`great-circle`,`longitude-latitude positions need the great-circle metric; received ${this.spatialContext.metric}`),this.geographicRadius=this.spatialContext.coordinateSpace===`longitude-latitude`?k(this.spatialContext):void 0,e(r,!(this.geographicRadius!==void 0&&n.denseBoxShortcut),`denseBoxShortcut is planar only; received ${n.denseBoxShortcut}`);let i=n.positions.length;n.times?(e(r,!!n.temporalContext,`times need a temporalContext; received ${n.temporalContext}`),this.temporalContext=E(r,n.temporalContext,Y),p(n.times,[`float32`],`${r} times`),e(r,n.times.length===i,`times length must equal positions length (${i}); received ${n.times.length}`),e(r,!n.denseBoxShortcut,`denseBoxShortcut cannot be combined with times; received ${n.denseBoxShortcut}`)):e(r,!n.temporalContext,`temporalContext needs times; received ${n.temporalContext}`),e(r,n.sumOrder===void 0||n.sumOrder===`atomic`||n.sumOrder===`sorted`,`sumOrder must be atomic or sorted; received ${n.sumOrder}`),p(n.positions,[`float32x2`],`${r} positions`),p(n.parameters,[`float32`],`${r} parameters`),e(r,!(n.parameters.length<8),`parameters must hold 8 float32 values; received ${n.parameters.length}`);let[a,o]=n.gridSize;e(r,!(!Number.isInteger(a)||!Number.isInteger(o)||a<1||o<1),`gridSize must be two positive integers; received ${a}, ${o}`);for(let[t,a]of[[`sourceIds`,n.sourceIds],[`output.labels`,n.output.labels],[`output.rootRows`,n.output.rootRows],[`output.coreFlags`,n.output.coreFlags]])a&&(p(a,[`uint32`],`${r} ${t}`),e(r,a.length===i,`${t} length must equal positions length (${i}); received ${a.length}`));n.output.clusterCount&&(p(n.output.clusterCount,[`uint32`],`${r} output.clusterCount`),e(r,!(n.output.clusterCount.length<1),`output.clusterCount must contain one uint32 row; received ${n.output.clusterCount.length}`)),n.output.clusters&&(h(r,n.output.clusters),e(r,!(n.output.clusters.ids.length<1),`output.clusters.ids must hold at least one row; received ${n.output.clusters.ids.length}`)),e(r,!((n.output.clusterSizes||n.output.clusterCentroids)&&!n.output.clusters),`output.clusterSizes and clusterCentroids require clusters; received ${n.output.clusterSizes}, ${n.output.clusterCentroids}, ${n.output.clusters}`);let s=n.output.clusters?.ids.length??0;n.output.clusterSizes&&(p(n.output.clusterSizes,[`uint32`],`${r} output.clusterSizes`),e(r,n.output.clusterSizes.length===s,`output.clusterSizes length must equal clusters.ids length (${s}); received ${n.output.clusterSizes.length}`)),n.output.clusterCentroids&&(p(n.output.clusterCentroids,[`float32x2`],`${r} output.clusterCentroids`),e(r,n.output.clusterCentroids.length===s,`output.clusterCentroids length must equal clusters.ids length (${s}); received ${n.output.clusterCentroids.length}`),n.sumOrder!==`atomic`&&f(r,`clusters.ids rows with sorted centroid sums`,s,X)),_(r,{labels:n.output.labels,rootRows:n.output.rootRows,coreFlags:n.output.coreFlags,clusterCount:n.output.clusterCount,clusterIds:i>0?n.output.clusters?.ids:void 0,count:n.output.clusters?.status.count,overflow:n.output.clusters?.status.overflow,requiredCount:n.output.clusters?.status.requiredCount,candidateOverflow:n.output.clusters?.status.candidateOverflow,clusterSizes:n.output.clusterSizes,clusterCentroids:n.output.clusterCentroids},[...i>0?[{read:[n.output.coreFlags],write:[n.output.rootRows]},{read:[n.output.rootRows],write:[n.output.labels]},...n.output.clusters?[{read:[n.output.labels],write:[n.output.clusterSizes]},{read:[n.output.clusterSizes],write:[n.output.clusterCentroids]}]:[]]:[],...n.output.clusters?[{read:[n.output.clusterCount],write:[i>0?n.output.clusters.ids:void 0,n.output.clusters.status.count,n.output.clusters.status.overflow,n.output.clusters.status.requiredCount,n.output.clusters.status.candidateOverflow]}]:[]]),m(r,[n.output.labels,n.output.rootRows,n.output.coreFlags,n.output.clusterCount,n.output.clusters?.ids,n.output.clusters?.status.count,n.output.clusters?.status.overflow,n.output.clusters?.status.requiredCount,n.output.clusters?.status.candidateOverflow,n.output.clusterSizes,n.output.clusterCentroids],i>0?[n.positions,n.parameters,n.sourceIds,n.times]:[])}_getBoxCountNodes(e,n){let{id:r,props:i}=this,a=i.positions.length,o=t(e,`${r}-box-high`,`uint32`,a),s=t(e,`${r}-box-low`,`uint32`,a),c=v(e,`${r}-box`,J,a,o,s),l=y(e,`${r}-box`,J,a,o,s,c.sortedItems);return[R(e,{id:`${r}-box-keys`,positions:i.positions,parameters:i.parameters,gridSize:i.gridSize,boxHigh:o,boxLow:s}),...c.nodes,...l.nodes,z(e,{id:`${r}-box-counts`,sortedItems:c.sortedItems,groupIndex:l.groupIndex,groupStarts:l.groupStarts,boxHigh:o,boxCounts:n})]}getParameterValues(t,n){return e(this.id,!this.props.times||t.timeEpsilon!==void 0&&Math.fround(t.timeEpsilon)>0,`timeEpsilon must be positive for times; received ${t.timeEpsilon}`),C({...t,spatialContext:this.spatialContext},n)}getCommandNodes(e){let{props:n,id:s}=this,{positions:l,parameters:p,gridSize:m}=n,{clusters:h}=n.output,_=this.geographicRadius;d(s,e,[l,p,n.times,n.sourceIds,n.output.labels,n.output.rootRows,n.output.coreFlags,n.output.clusterCount,h?.ids,h?.status.count,h?.status.overflow,h?.status.requiredCount,h?.status.candidateOverflow,n.output.clusterSizes,n.output.clusterCentroids]);let v=m[0]*m[1];f(s,`gridSize cells`,v,ee(e.device));let y=l.length,b=h?.ids.length??0;g(e,s,{...y>0?{positions:l,parameters:p,times:n.times,sourceIds:h?n.sourceIds:void 0,labels:n.output.labels,rootRows:n.output.rootRows,coreFlags:n.output.coreFlags}:{},clusterCount:n.output.clusterCount,...h?{clusterIds:y>0?h.ids:void 0,count:h.status.count,overflow:h.status.overflow,requiredCount:h.status.requiredCount,candidateOverflow:h.status.candidateOverflow,clusterSizes:n.output.clusterSizes,clusterCentroids:n.output.clusterCentroids}:{}});for(let[t,r]of[[`point scratch`,y*8],[`grid offsets`,y>0?(v+1)*4:0],[`centroid sums`,y>0&&n.output.clusterCentroids?b*4:0]])u(e.device,s,t,r,`reduce positions rows, gridSize or output capacity`);let x=!!n.output.clusterCentroids,S=[],C=n.output.clusterCount??t(e,`${s}-cluster-count`,`uint32`,1);if(y===0)return S.push(c(e,{id:`${s}-cluster-count`,operation:J,view:C,type:`u32`,value:`0u`,componentCount:1})),n.output.clusterSizes&&S.push(c(e,{id:`${s}-cluster-sizes`,operation:J,view:n.output.clusterSizes,type:`u32`,value:`0u`})),n.output.clusterCentroids&&S.push(c(e,{id:`${s}-cluster-centroids`,operation:J,view:n.output.clusterCentroids,type:`f32`,value:`0.0`,componentCount:b*2})),h&&S.push(o(e,{id:`${s}-publish`,operation:J,requiredCount:C,output:h})),S;let w=t(e,`${s}-grid-positions`,`float32x2`,y),T=t(e,`${s}-row-ids`,`uint32`,y),E=te(e,{id:s,positions:w,gridSize:[m[0],m[1]],rowCount:y}),{cellOffsets:D,sortedRows:O,gridCount:k}=E,A=t(e,`${s}-cell-positions`,`float32x2`,y),j=t(e,`${s}-cell-core-flags`,`uint32`,y),M=n.times?t(e,`${s}-cell-times`,`float32`,y):void 0,N=n.output.coreFlags??t(e,`${s}-core-flags`,`uint32`,y),P=t(e,`${s}-parents`,`uint32`,y),F=n.output.rootRows??t(e,`${s}-root-labels`,`uint32`,y),R=t(e,`${s}-root-flags`,`uint32`,y),z=t(e,`${s}-cluster-offsets`,`uint32`,y),q=n.denseBoxShortcut?t(e,`${s}-box-counts`,`uint32`,y):void 0,Y={cellPositions:A,parameters:p,sortedRows:O,gridCount:k,cellOffsets:D,cellTimes:M};S.push(I(e,{id:`${s}-grid-positions`,positions:l,parameters:p,gridSize:m,geographicRadius:_,gridPositions:w,rowIds:T}),...E.nodes,L(e,{id:`${s}-cell-positions`,variant:`cell-positions`,values:l,sortedRows:O,gridCount:k,cellValues:A}),...n.times&&M?[L(e,{id:`${s}-cell-times`,variant:`cell-times`,values:n.times,sortedRows:O,gridCount:k,cellValues:M})]:[],...q?this._getBoxCountNodes(e,q):[],c(e,{id:`${s}-core-flags-clear`,operation:`GPUDBSCAN`,view:N,type:`u32`,value:`0u`}),re(e,{id:`${s}-core`,...Y,gridSize:m,geographicRadius:_,coreFlags:N,boxCounts:q}),L(e,{id:`${s}-cell-core-flags`,variant:`cell-core-flags`,values:N,sortedRows:O,gridCount:k,cellValues:j}),B(e,{id:`${s}-parents-init`,parents:P}),V(e,{id:`${s}-union`,...Y,gridSize:m,geographicRadius:_,cellCoreFlags:j,parents:P}),H(e,{id:`${s}-resolve`,coreFlags:N,parents:P,rootLabels:F}),U(e,{id:`${s}-border`,...Y,gridSize:m,geographicRadius:_,cellCoreFlags:j,rootLabels:F}),W(e,{id:`${s}-root-flags`,coreFlags:N,rootLabels:F,rootFlags:R}),...new i({id:`${s}-cluster-offsets`,flags:R,offsets:z,count:C}).getCommandNodes(e));let X=x?t(e,`${s}-member-xs`,`float32`,y):void 0,Z=x?t(e,`${s}-member-ys`,`float32`,y):void 0;if(S.push(G(e,{id:`${s}-labels`,positions:l,rootLabels:F,clusterOffsets:z,labels:n.output.labels,memberXs:X,memberYs:Z})),!h)return S;let Q=t(e,`${s}-root-ids`,`uint32`,y),ie=t(e,`${s}-compact-count`,`uint32`,1),ae=n.sourceIds??T;S.push(...new r({id:`${s}-cluster-roots`,input:ae,flags:R,output:Q,count:ie}).getCommandNodes(e));let $=n.output.clusterSizes??(x?t(e,`${s}-cluster-size-values`,`uint32`,b):void 0);if($&&S.push(...new a({id:`${s}-cluster-sizes`,keys:n.output.labels,output:$}).getCommandNodes(e)),n.output.clusterCentroids&&$&&X&&Z){let r=t(e,`${s}-cluster-sum-values-x`,`float32`,b),i=t(e,`${s}-cluster-sum-values-y`,`float32`,b);if(n.sumOrder!==`atomic`)S.push(...ne(e,{id:`${s}-cluster-sums`,operation:J,segmentCount:b,segmentKeys:n.output.labels,reductions:[{name:`x`,contributions:X,output:r},{name:`y`,contributions:Z,output:i}]}));else{let{maxBufferSize:t,maxStorageBufferBindingSize:o}=e.device.limits,c=Math.min(t,o);S.push(...new a({id:`${s}-cluster-sums-x`,keys:n.output.labels,values:X,output:r,operation:`sum`,maxReductionScratchBytes:c}).getCommandNodes(e),...new a({id:`${s}-cluster-sums-y`,keys:n.output.labels,values:Z,output:i,operation:`sum`,maxReductionScratchBytes:c}).getCommandNodes(e))}S.push(K(e,{id:`${s}-cluster-centroids`,sizes:$,sumsX:r,sumsY:i,centroids:n.output.clusterCentroids}))}return S.push(o(e,{id:`${s}-publish`,operation:J,requiredCount:C,compactIds:Q,output:h})),S}};export{Q as t};