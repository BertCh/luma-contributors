import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-reduction-3lRYdrui.js";import{d as n,n as r,v as i}from"./construction-snapshot-DoJVhTks.js";import{b as a,d as o,s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as l}from"./wgsl-common-BKrfDSni.js";import{t as u}from"./quadrat-index-wgsl-D8LsrEQM.js";import{D as d,P as f,j as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h,c as g,i as _,l as v,n as y,o as b,s as x,t as S,u as C}from"./pair-statistics-grid-CQCoViRy.js";import{n as w,r as T}from"./pair-statistics-parameters-DcwX4ITx.js";import{b as E}from"./spatial-context-DmS4L1rK.js";import{n as D}from"./study-window-BV5H7ru0.js";import{n as ee}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as te}from"./exact-geometry-wgsl-CRlROAfp.js";import{a as ne,n as O,o as k}from"./study-window-wgsl-b-lhXA3-.js";import{n as A}from"./define-run-CmSjKmXo.js";import{B as j,M,N}from"./pointer-overlay-BrluZLp7.js";import{t as P}from"./convert-CetlEYhY.js";import{c as F,p as I,t as L,v as R}from"./helpers-Drz5mMx0.js";import{wh as z}from"./entry-preview-BpX85BBF.js";var B=`
// The square of this cap is finite (3.0625e38) and exceeds the point-pattern distance ceiling.
// Cap the clearance before squaring, including when the entire axis has been visited.
const POINT_NEIGHBOR_MAXIMUM_CLEARANCE: f32 = 1.75e19;

fn getPointNeighborAxisClearance(
  position: f32, minimum: f32, maximum: f32, cellSize: f32,
  firstCell: i32, lastCell: i32, axisLastCell: i32
) -> f32 {
  if (firstCell == 0 && lastCell == axisLastCell) {
    return POINT_NEIGHBOR_MAXIMUM_CLEARANCE;
  }
  let positionOffset = position - minimum;
  let extent = maximum - minimum;
  if (!isFiniteValue(positionOffset) || !isFiniteValue(extent) || !(cellSize > 0.0)) {
    return 0.0;
  }
  // Reconstruct only internal cell faces, in the same local coordinates as cell assignment.
  // The extent term covers rounding of subtraction, division, face reconstruction and the
  // distance comparison (it allows 32 float32 unit-scale spacings). The cell term also pads
  // the face at a rounded cell boundary. The normal-float floor covers flushed subnormals.
  let slack = extent * 0.000003814697265625 + cellSize * 0.0009765625 + 1.17549435e-38;
  var clearance = POINT_NEIGHBOR_MAXIMUM_CLEARANCE;
  if (firstCell > 0) {
    let boundary = f32(firstCell) * cellSize;
    if (!isFiniteValue(boundary)) { return 0.0; }
    let gap = max(positionOffset - boundary, 0.0);
    clearance = min(clearance, gap - slack);
  }
  if (lastCell < axisLastCell) {
    let boundary = f32(lastCell + 1) * cellSize;
    if (!isFiniteValue(boundary)) { return 0.0; }
    let gap = max(boundary - positionOffset, 0.0);
    clearance = min(clearance, gap - slack);
  }
  return max(clearance, 0.0);
}
`,V={none:0,donnelly:1,guard:2},H={"two-sided":0,greater:1,lesser:2},U=65536;function W(e,t=new Float32Array(8)){if(t.length<8)throw Error(`GPUPointPatternIndices target must hold 8 elements`);let{indexCellSizeHint:n}=e;if(T(`GPUPointPatternIndices`,`indexCellSizeHint`,n),w(`GPUPointPatternIndices`,e.bounds,n),e.bounds===`study-window`){if(e.clarkEvansCorrection===void 0)throw Error(`GPUPointPatternIndices needs an explicit clarkEvansCorrection ('guard' or 'none') with a study window`);if(e.clarkEvansCorrection===`donnelly`)throw Error(`GPUPointPatternIndices clarkEvansCorrection 'donnelly' is defined for rectangular windows only; use 'guard' or 'none' with a study window`)}let r=e.clarkEvansCorrection??`donnelly`;if(!Object.prototype.hasOwnProperty.call(V,r))throw Error(`GPUPointPatternIndices clarkEvansCorrection must be 'none', 'donnelly' or 'guard'`);if(r===`guard`&&(!Number.isFinite(e.guardDistance)||!(e.guardDistance>0)))throw Error(`GPUPointPatternIndices clarkEvansCorrection 'guard' needs a positive guardDistance`);r===`guard`&&T(`GPUPointPatternIndices`,`clarkEvansCorrection 'guard' guardDistance`,e.guardDistance);let i=e.analyticAlternative??`two-sided`;if(!Object.prototype.hasOwnProperty.call(H,i))throw Error(`GPUPointPatternIndices analyticAlternative received ${i}; must be 'two-sided', 'greater' or 'lesser'`);return t.set([...e.bounds===`study-window`?[NaN,NaN,NaN,NaN]:e.bounds,n,V[r],H[i],e.guardDistance??0]),t}var G=`GPUPointPatternIndices`,K=101,q=500,J=2048,Y=20,X=8,re=9,Z=1,ie=7-Z,ae=`
const MAXIMUM_SQUARED_DISTANCE: f32 = 3.0e38;
// Two ordinary components have a squared sum at most 2e38. The larger component cap
// exceeds sqrt(MAXIMUM_SQUARED_DISTANCE) and keeps each individual square finite.
const ORDINARY_DISTANCE_COMPONENT_LIMIT: f32 = 1.0e19;
const MAXIMUM_DISTANCE_COMPONENT: f32 = 1.75e19;
// Equivalent to a squared distance of 3.2e38, leaving room on both sides for rounding.
const MAXIMUM_QUARTER_SQUARED_DISTANCE: f32 = 8.0e37;
`,Q=`
fn getNormalPValue(z: f32, alternative: u32) -> f32 {
  let root = 0.70710678118655;
  if (alternative == 1u) {
    return 0.5 * erfcValue(z * root);
  }
  if (alternative == 2u) {
    return 0.5 * erfcValue(-z * root);
  }
  return erfcValue(abs(z) * root);
}
`,oe=`// Stirling's log-gamma expansion (DLMF 5.11.1), centered at x = a to avoid subtracting
// terms of order a * log(a). The log1p(delta) - delta series also avoids cancellation.
fn getGammaPrefix(shape: f32, value: f32) -> f32 {
  if (shape <= 50.0) {
    return exp(shape * log(value) - value - getLogGamma(shape));
  }
  let delta = (value - shape) / shape;
  var centeredLog: f32;
  if (abs(delta) <= 0.25) {
    var power = -delta * delta;
    centeredLog = 0.5 * power;
    for (var order = 3; order <= ${Y}; order++) {
      power *= -delta;
      centeredLog += power / f32(order);
    }
  } else {
    centeredLog = log(value / shape) - delta;
  }
  let inverse = 1.0 / shape;
  let correction = inverse * (0.08333333333333 - inverse * inverse * 0.00277777777778);
  return exp(shape * centeredLog + 0.5 * log(shape) - 0.91893853320467 - correction);
}

`;function se(e){let t=e>K;return`
fn getLogGamma(value: f32) -> f32 {
  var x = value;
  var shift = 0.0;
  // LOG_GAMMA_MAXIMUM_SHIFT_COUNT = ${re}, including eager shape -0.5.
  loop {
    if (x >= ${X}.0) { break; }
    shift += log(x);
    x += 1.0;
  }
  let inverse = 1.0 / x;
  let inverseSquared = inverse * inverse;
  return (x - 0.5) * log(x) - x + 0.91893853320467 +
    inverse * (0.08333333333333 - inverseSquared * (0.00277777777778 - inverseSquared * 0.00079365079365)) - shift;
}

${t?oe:``}// Returns (lower tail P(a, x), upper tail Q(a, x)) of the regularized incomplete gamma function.
fn getGammaTails(a: f32, x: f32) -> vec2<f32> {
  if (x <= 0.0) {
    return vec2<f32>(0.0, 1.0);
  }
  let prefix = ${t?`getGammaPrefix(a, x)`:`exp(a * log(x) - x - getLogGamma(a))`};
  if (x < a + 1.0) {
    var term = 1.0 / a;
    var sum = term;
    var denominator = a;
    for (var iteration = 0; iteration < ${t?J:q}; iteration++) {
      denominator += 1.0;
      term *= x / denominator;
      sum += term;
      if (abs(term) < abs(sum) * 1.0e-7) { break; }
    }
    let lower = clamp(sum * prefix, 0.0, 1.0);
    return vec2<f32>(lower, 1.0 - lower);
  }
  var b = x + 1.0 - a;
  var c = 1.0e30;
  var d = 1.0 / b;
  var h = d;
  for (var iteration = 1; iteration < ${q}; iteration++) {
    let an = -f32(iteration) * (f32(iteration) - a);
    b += 2.0;
    d = an * d + b;
    if (abs(d) < 1.0e-30) { d = 1.0e-30; }
    c = b + an / c;
    if (abs(c) < 1.0e-30) { c = 1.0e-30; }
    d = 1.0 / d;
    let delta = d * c;
    h *= delta;
    if (abs(delta - 1.0) < 1.0e-7) { break; }
  }
  let upper = clamp(prefix * h, 0.0, 1.0);
  return vec2<f32>(1.0 - upper, upper);
}

fn getChiSquarePValue(x: f32, degreesOfFreedom: f32, alternative: u32) -> f32 {
${t?`  let tails = getGammaTails(0.5 * degreesOfFreedom, 0.5 * x);
  let lower = tails.x;
  let upper = tails.y;`:`  var lower: f32;
  var upper: f32;
  if (degreesOfFreedom <= 100.0) {
    let tails = getGammaTails(0.5 * degreesOfFreedom, 0.5 * x);
    lower = tails.x;
    upper = tails.y;
  } else {
    let scale = 2.0 / (9.0 * degreesOfFreedom);
    let z = (pow(x / degreesOfFreedom, 1.0 / 3.0) - (1.0 - scale)) / sqrt(scale);
    lower = getNormalPValue(z, 2u);
    upper = getNormalPValue(z, 1u);
  }`}
  if (alternative == 1u) { return upper; }
  if (alternative == 2u) { return lower; }
  return min(1.0, 2.0 * min(lower, upper));
}
`}var ce=class{id;props;spatialContext;studyWindow;legacyIndex;constructor(t,n=!1){let a=r(t,[`id`,`spatialContext`,`studyWindow`,`positions`,`parameters`,`gridSize`,`mask`,`quadratGrid`,`quadratSamples`,`output`]),o=a.id??`point-pattern-indices`;e(o,a.output!==null&&typeof a.output==`object`&&!Array.isArray(a.output),`output needs at least one view`);let s=r(a.output,[`nearestNeighborDistances`,`nearestNeighborIds`,`clarkEvans`,`quadratCounts`,`quadratAreas`,`quadratStatistics`]),l=s.quadratCounts||s.quadratStatistics||s.quadratAreas,u=a.quadratGrid;e(o,!!l||u===void 0,`quadratGrid needs output.quadratCounts, output.quadratAreas or output.quadratStatistics`),l&&e(o,Array.isArray(u)&&u.length===2,`quadratGrid must be two positive integers with columns * rows <= ${U}`),e(o,Array.isArray(a.gridSize)&&a.gridSize.length===2,`gridSize must be two positive integers with columns * rows < 2^24 (16777216)`);let d=Object.freeze({...a,gridSize:Object.freeze([a.gridSize[0],a.gridSize[1]]),quadratGrid:u&&Object.freeze([u[0],u[1]]),output:s});this.legacyIndex=n,this.id=o,this.props=d,this.spatialContext=E(o,d.spatialContext),this.studyWindow=D(o,d.studyWindow,this.spatialContext);let h=v(o,{...d,parameterLength:8}),g=s.nearestNeighborDistances||s.nearestNeighborIds||s.clarkEvans;if(e(o,!!(g||l),`output needs at least one view`),s.nearestNeighborDistances&&(p(s.nearestNeighborDistances,[`float32`],`${o} output.nearestNeighborDistances`),e(o,s.nearestNeighborDistances.length===h,`output.nearestNeighborDistances length ${s.nearestNeighborDistances.length} must equal positions length (${h})`)),s.nearestNeighborIds&&(i(s.nearestNeighborIds,`${o} output.nearestNeighborIds`),e(o,s.nearestNeighborIds.length===h,`output.nearestNeighborIds length ${s.nearestNeighborIds.length} must equal positions length (${h})`)),s.clarkEvans&&(p(s.clarkEvans,[`float32`],`${o} output.clarkEvans`),e(o,s.clarkEvans.length>=7,`output.clarkEvans length ${s.clarkEvans.length} must hold at least 7 rows`)),l&&d.quadratGrid){let t=d.quadratGrid;e(o,Number.isInteger(t[0])&&Number.isInteger(t[1])&&t[0]>=1&&t[1]>=1&&t[0]*t[1]<=65536,`quadratGrid must be two positive integers with columns * rows <= ${U}`);let n=d.quadratSamples??16;e(o,Number.isInteger(n)&&n>=1&&n**2*t[0]*t[1]<=16777216,`quadratSamples must be a positive integer with quadratSamples squared times the quadrat count at most 16777216`),s.quadratAreas&&(p(s.quadratAreas,[`float32`],`${o} output.quadratAreas`),e(o,s.quadratAreas.length===t[0]*t[1],`output.quadratAreas length ${s.quadratAreas.length} must equal quadratGrid columns * rows (${t[0]*t[1]})`)),s.quadratCounts&&(i(s.quadratCounts,`${o} output.quadratCounts`),e(o,s.quadratCounts.length===t[0]*t[1],`output.quadratCounts length ${s.quadratCounts.length} must equal quadratGrid columns * rows (${t[0]*t[1]})`)),s.quadratStatistics&&(p(s.quadratStatistics,[`float32`],`${o} output.quadratStatistics`),e(o,s.quadratStatistics.length>=7,`output.quadratStatistics length ${s.quadratStatistics.length} must hold at least 7 rows`))}m(o,s,{positions:d.positions,parameters:d.parameters,mask:d.mask}),c(o,{"output.nearestNeighborDistances":s.nearestNeighborDistances,"output.nearestNeighborIds":s.nearestNeighborIds,"output.clarkEvans":s.clarkEvans,"output.quadratCounts":s.quadratCounts,"output.quadratAreas":s.quadratAreas,"output.quadratStatistics":s.quadratStatistics},{separateDispatches:!0}),c(o,{"output.nearestNeighborDistances":s.nearestNeighborDistances,"output.nearestNeighborIds":s.nearestNeighborIds}),f(o,{"output.quadratStatistics":s.quadratStatistics},{"output.quadratCounts":s.quadratCounts})}getCommandNodes(e){let{id:r,props:i}=this,{positions:c,parameters:f,gridSize:p,output:m}=i;C(r,e.device,c.length),d(r,e,[c,f,i.mask,m.nearestNeighborDistances,m.nearestNeighborIds,m.clarkEvans,m.quadratCounts,m.quadratAreas,m.quadratStatistics]);let v=this.studyWindow===`rectangle`?void 0:this.studyWindow.getViews(e);v&&d(r,e,[v.edges,v.summary,v.slabs.params,v.slabs.slabOffsets,v.slabs.slabEntries,v.sampleCells,v.sampleCellCount,v.packed]);let w=v?g(e,{id:r,operation:G,parameters:f,parameterLength:f.length,window:v}):void 0,T=w?.parameters??f,E=v?`${ee}
${te}
${ne(k(v))}`:``,D=c.length,A=p[0]*p[1],j=_(e,{id:r,operation:G,positions:c,parameters:T,gridSize:p,mask:i.mask,studyWindow:v,legacyIndex:this.legacyIndex,cellSizeHintOnly:!0}),M=[...w?.nodes??[],...j.nodes],N=h(p,!1,!0);if(m.nearestNeighborDistances||m.nearestNeighborIds||m.clarkEvans){let t=m.nearestNeighborDistances??n(e,`${r}-nearest-distances`,`float32`,D),i=m.nearestNeighborIds??n(e,`${r}-nearest-ids`,`uint32`,D),a=b(e,{id:r,operation:G,positions:c,sortedRows:j.sortedRows,cellOffsets:j.cellOffsets,gridSize:p});if(M.push(...a.nodes,s(e,{id:`${r}-nearest`,operation:G,variant:`nearest-neighbor`,bindings:[{name:`parameters`,view:T,type:`f32`,access:`read`},{name:`sortedRows`,view:j.sortedRows,type:`u32`,access:`read`},{name:`sortedPoints`,view:a.sortedPoints,type:`u32`,access:`read`},{name:`cellOffsets`,view:j.cellOffsets,type:`u32`,access:`read`},{name:`distances`,view:t,type:`f32`,access:`read_write`},{name:`ids`,view:i,type:`u32`,access:`read_write`}],invocationCount:D,declarations:`${N}${ae}${this.legacyIndex?``:B}`,body:`let lattice = readLattice();
  let focus = sortedRows[sortedRowsOffset + index];
  var nearestDistance = getQuietNaN(index);
  var nearestId = 0xffffffffu;
  if (index < cellOffsets[cellOffsetsOffset + CELL_COUNT] && lattice.valid) {
    let x = bitcast<f32>(sortedPoints[sortedPointsOffset + index * 3u]);
    let y = bitcast<f32>(sortedPoints[sortedPointsOffset + index * 3u + 1u]);
    let queryColumn = i32(getCellColumn(lattice, x));
    let queryRow = i32(getCellRow(lattice, y));
    let lastColumn = i32(lattice.columns) - 1;
    let lastRow = i32(lattice.rows) - 1;
    var bestSquared = MAXIMUM_SQUARED_DISTANCE;
    var bestId = 0xffffffffu;
    let ringCount = ${this.legacyIndex?`max(lattice.columns, lattice.rows)`:`u32(max(max(queryColumn, lastColumn - queryColumn), max(queryRow, lastRow - queryRow))) + 1u`};
${this.legacyIndex?`    // Absolute slack covering f32 rounding of the cell assignment (as in the kNN search).
    let slack = (lattice.cellWidth + lattice.cellHeight) * 0.0009765625 +
      (abs(lattice.minimumX) + abs(lattice.maximumX) + abs(lattice.minimumY) + abs(lattice.maximumY)) * 0.00000095367431640625;
`:`    // On unusually large axes the initial squared-distance ceiling can prune cells even
    // before finding a neighbor. Ordinary windows need the bound only after finding one.
    let canPruneAtDistanceCeiling =
      lattice.maximumX - lattice.minimumX > POINT_NEIGHBOR_MAXIMUM_CLEARANCE ||
      lattice.maximumY - lattice.minimumY > POINT_NEIGHBOR_MAXIMUM_CLEARANCE;
`}    for (var ringIndex = 0u; ringIndex < ringCount; ringIndex++) {
      let ring = i32(ringIndex);
      let firstColumn = max(queryColumn - ring, 0);
      let endColumn = min(queryColumn + ring, lastColumn);
      let firstRow = max(queryRow - ring, 0);
      let endRow = min(queryRow + ring, lastRow);
${this.legacyIndex?`      for (var cellRow = firstRow; cellRow <= endRow; cellRow++) {`:`      var firstSearchRow = firstRow;
      var lastSearchRow = endRow;
      var rowStep = 1;
      if (queryColumn - ring < 0 && queryColumn + ring > lastColumn) {
        // Both side columns are outside the grid. Jump directly between the two full rows,
        // using only the one that exists when the ring extends beyond an edge.
        let upperRow = queryRow - ring;
        let lowerRow = queryRow + ring;
        firstSearchRow = select(lowerRow, upperRow, upperRow >= 0);
        lastSearchRow = select(upperRow, lowerRow, lowerRow <= lastRow);
        rowStep = 2 * ring;
      }
      for (var cellRow = firstSearchRow; cellRow <= lastSearchRow; cellRow += rowStep) {`}
        let rowBase = u32(cellRow) * lattice.columns;
        // The top and bottom rows of the ring are full (one contiguous slot range, as cells are
        // row major); the others only hold its two end cells.
        let isFullRow = abs(cellRow - queryRow) == ring;
        let step = select(max(2 * ring, 1), 1, isFullRow);
        var columnRangeEnd = endColumn;
        if (!isFullRow) {
          columnRangeEnd = queryColumn + ring;
        }
        var cellColumn = select(queryColumn - ring, firstColumn, isFullRow);
        loop {
          if (cellColumn > columnRangeEnd) { break; }
          if (cellColumn >= 0 && cellColumn <= lastColumn) {
            var begin = cellOffsets[cellOffsetsOffset + rowBase + u32(cellColumn)];
            var end = cellOffsets[cellOffsetsOffset + rowBase + u32(cellColumn) + 1u];
            if (isFullRow) {
              end = cellOffsets[cellOffsetsOffset + rowBase + u32(endColumn) + 1u];
            }
            for (var slot = begin; slot < end; slot++) {
              let neighbor = sortedPoints[sortedPointsOffset + slot * 3u + 2u];
              if (neighbor == focus) {
                continue;
              }
              let deltaX = bitcast<f32>(sortedPoints[sortedPointsOffset + slot * 3u]) - x;
              let deltaY = bitcast<f32>(sortedPoints[sortedPointsOffset + slot * 3u + 1u]) - y;
              let maximumComponent = max(abs(deltaX), abs(deltaY));
              if (maximumComponent > ORDINARY_DISTANCE_COMPONENT_LIMIT) {
                if (maximumComponent > MAXIMUM_DISTANCE_COMPONENT) { continue; }
                // Above this quarter-square cutoff the full square is over 3.2e38, safely
                // above the 3.0e38 comparison ceiling. Both quarter-squares and their sum
                // are finite after the component guard. The ordinary calculation is unchanged.
                let halfX = deltaX * 0.5;
                let halfY = deltaY * 0.5;
                if (halfX * halfX + halfY * halfY > MAXIMUM_QUARTER_SQUARED_DISTANCE) { continue; }
              }
              let distanceSquared = deltaX * deltaX + deltaY * deltaY;
              if (distanceSquared < bestSquared || (distanceSquared == bestSquared && neighbor < bestId)) {
                bestSquared = distanceSquared;
                bestId = neighbor;
              }
            }
          }
          if (isFullRow) { break; }
          cellColumn += step;
        }
      }
${this.legacyIndex?`      // Clearance of the visited box on each side; a side at the lattice edge has nothing beyond
      // it. Every unvisited point is at least that far away, so stop once the best is strictly
      // closer (ties at the best distance therefore always resolve to the lowest ID).
      var clearance = 3.0e38;
      var open = false;
      if (queryColumn - ring > 0) {
        clearance = min(clearance, x - (lattice.minimumX + f32(queryColumn - ring) * lattice.cellWidth));
        open = true;
      }
      if (queryColumn + ring < lastColumn) {
        clearance = min(clearance, lattice.minimumX + f32(queryColumn + ring + 1) * lattice.cellWidth - x);
        open = true;
      }
      if (queryRow - ring > 0) {
        clearance = min(clearance, y - (lattice.minimumY + f32(queryRow - ring) * lattice.cellHeight));
        open = true;
      }
      if (queryRow + ring < lastRow) {
        clearance = min(clearance, lattice.minimumY + f32(queryRow + ring + 1) * lattice.cellHeight - y);
        open = true;
      }
      if (!open) {
        break;
      }
      let safeClearance = clamp(clearance - slack, 0.0, MAXIMUM_DISTANCE_COMPONENT);
      if (bestId != 0xffffffffu && bestSquared < safeClearance * safeClearance) {
        break;
      }
`:`      // When all cells qualify, visit every ring through the furthest cell, including the
      // single-cell case. A strict bound keeps equal-distance rows eligible for the ID tie-break.
      if ((bestId != 0xffffffffu || canPruneAtDistanceCeiling) && ringIndex + 1u < ringCount) {
        let columnClearance = getPointNeighborAxisClearance(
          x, lattice.minimumX, lattice.maximumX, lattice.cellWidth, firstColumn, endColumn, lastColumn);
        let rowClearance = getPointNeighborAxisClearance(
          y, lattice.minimumY, lattice.maximumY, lattice.cellHeight, firstRow, endRow, lastRow);
        let safeClearance = min(columnClearance, rowClearance);
        if (bestSquared < safeClearance * safeClearance) {
          break;
        }
      }
`}    }
    if (bestId != 0xffffffffu) {
      nearestDistance = sqrt(bestSquared);
      nearestId = bestId;
    }
  }
  distances[distancesOffset + focus] = nearestDistance;
  ids[idsOffset + focus] = nearestId;`})),m.clarkEvans){let i=n(e,`${r}-nearest-terms`,`float32`,D),a=n(e,`${r}-nearest-total`,`float32`,1),o=n(e,`${r}-missing-distances`,`uint32`,1);M.push(y(e,`${r}-clear-missing-distances`,G,o),s(e,{id:`${r}-nearest-terms`,operation:G,variant:`nearest-terms`,bindings:[{name:`distances`,view:t,type:`f32`,access:`read`},{name:`cellKeys`,view:j.cellKeys,type:`u32`,access:`read`},{name:`missingDistances`,view:o,type:`atomic<u32>`,access:`read_write`},{name:`terms`,view:i,type:`f32`,access:`read_write`}],invocationCount:D,declarations:`${S}
const CELL_COUNT: u32 = ${A}u;`,body:`let distance = distances[distancesOffset + index];
  let hasDistance = isFiniteValue(distance);
  if (!hasDistance && cellKeys[cellKeysOffset + index] < CELL_COUNT) {
    atomicOr(&missingDistances[missingDistancesOffset], 1u);
  }
  terms[termsOffset + index] = select(0.0, distance, hasDistance);`}),...x(e,{id:`${r}-nearest-sum`,operation:G,input:i,output:a}),s(e,{id:`${r}-clark-evans`,operation:G,variant:`clark-evans`,bindings:[...v?[O(v)]:[],{name:`total`,view:a,type:`f32`,access:`read`},{name:`cellOffsets`,view:j.cellOffsets,type:`u32`,access:`read`},{name:`missingDistances`,view:o,type:`u32`,access:`read`},{name:`parameters`,view:T,type:`f32`,access:`read`},{name:`clarkEvans`,view:m.clarkEvans,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${S}${E}
${l}
${Q}
const CELL_COUNT: u32 = ${A}u;`,body:`let n = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
  let width = parameters[parametersOffset + 2u] - parameters[parametersOffset];
  let height = parameters[parametersOffset + 3u] - parameters[parametersOffset + 1u];
  let area = ${v?`studyWindowSummaryValue(4u)`:`width * height`};
  let correction = u32(parameters[parametersOffset + 5u] + 0.5);
  let alternative = u32(parameters[parametersOffset + 6u] + 0.5);
  let nan = getQuietNaN(index);
  var observed = nan;
  var expected = nan;
  var ratio = nan;
  var standardError = nan;
  var zScore = nan;
  var pValue = nan;
  if (n >= 2.0 && isFiniteValue(area) && area > 0.0) {
    expected = 0.5 * sqrt(area / n);
    standardError = 0.26136 * sqrt(area) / n;
    if (correction == 1u) {
      // Donnelly (1978) edge correction for a rectangle of perimeter P. sqrt(A / n^5) is
      // evaluated as sqrt(A) / (n^2 sqrt(n)) to stay inside the f32 range for large n.
      let perimeter = 2.0 * (width + height);
      expected += (0.0514 + 0.041 / sqrt(n)) * perimeter / n;
      standardError = sqrt(0.0703 * area / (n * n) + 0.037 * perimeter * sqrt(area) / (n * n * sqrt(n)));
    }
    ${v?`if (correction == 1u) { expected = nan; standardError = nan; }
    `:``}if ((missingDistances[missingDistancesOffset] & 1u) == 0u) {
      observed = total[totalOffset] / n;
      ratio = observed / expected;
      zScore = (observed - expected) / standardError;
      pValue = getNormalPValue(zScore, alternative);
    }
  }
  clarkEvans[clarkEvansOffset] = n;
  clarkEvans[clarkEvansOffset + 1u] = observed;
  clarkEvans[clarkEvansOffset + 2u] = expected;
  clarkEvans[clarkEvansOffset + 3u] = ratio;
  clarkEvans[clarkEvansOffset + 4u] = standardError;
  clarkEvans[clarkEvansOffset + 5u] = zScore;
  clarkEvans[clarkEvansOffset + 6u] = pValue;`}));let u=n(e,`${r}-guard-terms`,`float32`,D),d=n(e,`${r}-guard-focus`,`float32`,D),f=n(e,`${r}-guard-total`,`float32`,1),p=n(e,`${r}-guard-count`,`float32`,1);M.push(s(e,{id:`${r}-guard-terms`,operation:G,variant:`guard-terms`,bindings:[{name:`positions`,view:c,type:`f32`,access:`read`},{name:`parameters`,view:T,type:`f32`,access:`read`},{name:`distances`,view:t,type:`f32`,access:`read`},{name:`cellKeys`,view:j.cellKeys,type:`u32`,access:`read`},{name:`missingDistances`,view:o,type:`atomic<u32>`,access:`read_write`},{name:`guardTerms`,view:u,type:`f32`,access:`read_write`},{name:`guardFocus`,view:d,type:`f32`,access:`read_write`},...v?[O(v)]:[]],invocationCount:D,declarations:`${S}${E}
const CELL_COUNT: u32 = ${A}u;`,body:`let distance = distances[distancesOffset + index];
  let guardDistance = parameters[parametersOffset + 7u];
  var focus = false;
  if (parameters[parametersOffset + 5u] == 2.0 && cellKeys[cellKeysOffset + index] < CELL_COUNT &&
      isFiniteValue(guardDistance) && guardDistance > 0.0) {
    let point = vec2f(positions[positionsOffset + index * 2u], positions[positionsOffset + index * 2u + 1u]);
    let boundaryDistance = ${v?`getStudyWindowBoundaryDistance(point, guardDistance)`:`min(min(point.x - parameters[parametersOffset], parameters[parametersOffset + 2u] - point.x),
      min(point.y - parameters[parametersOffset + 1u], parameters[parametersOffset + 3u] - point.y))`};
    focus = boundaryDistance >= guardDistance;
  }
  let hasDistance = isFiniteValue(distance);
  if (focus && !hasDistance) {
    atomicOr(&missingDistances[missingDistancesOffset], 2u);
  }
  guardTerms[guardTermsOffset + index] = select(0.0, distance, focus && hasDistance);
  guardFocus[guardFocusOffset + index] = select(0.0, 1.0, focus);`}),...x(e,{id:`${r}-guard-sum`,operation:G,input:u,output:f}),...x(e,{id:`${r}-guard-count-sum`,operation:G,input:d,output:p}),s(e,{id:`${r}-guard-clark-evans`,operation:G,variant:`guard-clark-evans`,bindings:[{name:`guardTotal`,view:f,type:`f32`,access:`read`},{name:`guardCount`,view:p,type:`f32`,access:`read`},{name:`missingDistances`,view:o,type:`u32`,access:`read`},{name:`parameters`,view:T,type:`f32`,access:`read`},{name:`clarkEvans`,view:m.clarkEvans,type:`f32`,access:`read_write`},...v?[O(v)]:[]],invocationCount:1,declarations:`${S}${E}
${l}
${Q}`,body:`if (parameters[parametersOffset + 5u] != 2.0) { return; }
  let count = clarkEvans[clarkEvansOffset];
  let focusCount = guardCount[guardCountOffset];
  let area = ${v?`studyWindowSummaryValue(4u)`:`(parameters[parametersOffset + 2u] - parameters[parametersOffset]) * (parameters[parametersOffset + 3u] - parameters[parametersOffset + 1u])`};
  let nan = getQuietNaN(index);
  for (var row = ${Z}u; row < ${Z+ie}u; row++) { clarkEvans[clarkEvansOffset + row] = nan; }
  if (count >= 2.0 && focusCount > 0.0 && isFiniteValue(area) && area > 0.0) {
    let expected = 0.5 * sqrt(area / count);
    let standardError = 0.26136 * sqrt(area / (count * focusCount));
    clarkEvans[clarkEvansOffset + 2u] = expected;
    clarkEvans[clarkEvansOffset + 4u] = standardError;
    if ((missingDistances[missingDistancesOffset] & 2u) == 0u) {
      let observed = guardTotal[guardTotalOffset] / focusCount;
      let zScore = (observed - expected) / standardError;
      clarkEvans[clarkEvansOffset + 1u] = observed;
      clarkEvans[clarkEvansOffset + 3u] = observed / expected;
      clarkEvans[clarkEvansOffset + 5u] = zScore;
      clarkEvans[clarkEvansOffset + 6u] = getNormalPValue(zScore, u32(parameters[parametersOffset + 6u] + 0.5));
    }
  }`}))}}if(m.quadratCounts||m.quadratStatistics||m.quadratAreas){let[d,f]=i.quadratGrid,p=d*f,h=m.quadratCounts??n(e,`${r}-quadrat-counts`,`uint32`,p);M.push(y(e,`${r}-quadrat-clear`,G,h),s(e,{id:`${r}-quadrat-counts`,operation:G,variant:`quadrat-counts`,bindings:[{name:`positions`,view:c,type:`f32`,access:`read`},{name:`parameters`,view:T,type:`f32`,access:`read`},{name:`cellKeys`,view:j.cellKeys,type:`u32`,access:`read`},{name:`quadratCounts`,view:h,type:`atomic<u32>`,access:`read_write`}],invocationCount:D,declarations:`${N}
const QUADRAT_COLUMNS: u32 = ${d}u;
const QUADRAT_ROWS: u32 = ${f}u;
${u}`,body:`if (cellKeys[cellKeysOffset + index] < CELL_COUNT) {
    let x = positions[positionsOffset + index * 2u];
    let y = positions[positionsOffset + index * 2u + 1u];
    let width = readParameter(2u) - readParameter(0u);
    let height = readParameter(3u) - readParameter(1u);
    var column = 0u;
    var row = 0u;
    if (width > 0.0) {
      column = getQuadratIndex(x - readParameter(0u), width, QUADRAT_COLUMNS);
    }
    if (height > 0.0) {
      row = getQuadratIndex(y - readParameter(1u), height, QUADRAT_ROWS);
    }
    atomicAdd(&quadratCounts[quadratCountsOffset + row * QUADRAT_COLUMNS + column], 1u);
  }`}));let g=v?n(e,`${r}-quadrat-area-samples`,`uint32`,p):void 0,_=v?n(e,`${r}-quadrat-area-totals`,`uint32`,3):void 0;if(v&&g&&_){let n=i.quadratSamples??16,o=a(e,`${r}-internal-active-quadrats`,`uint32`,p),c=a(e,`${r}-internal-quadrat-area-extent`,`uint32`,2);M.push(s(e,{id:`${r}-quadrat-area-samples`,operation:G,variant:`quadrat-area-samples`,bindings:[O(v),{name:`areaSamples`,view:g,type:`u32`,access:`read_write`},{name:`activeQuadrats`,view:o,type:`u32`,access:`read_write`}],invocationCount:p,declarations:E,body:`let minimum = vec2f(studyWindowSummaryValue(0u), studyWindowSummaryValue(1u));
  let size = (vec2f(studyWindowSummaryValue(2u), studyWindowSummaryValue(3u)) - minimum) / vec2f(${d}.0, ${f}.0);
  let cell = vec2f(f32(index % ${d}u), f32(index / ${d}u));
  var count = 0u;
  for (var sample = 0u; sample < ${n**2}u; sample++) {
    let fraction = (vec2f(f32(sample % ${n}u), f32(sample / ${n}u)) + vec2f(0.5)) / ${n}.0;
    let point = minimum + (cell + fraction) * size;
    if (isInsideStudyWindow(point)) { count++; }
  }
  areaSamples[areaSamplesOffset + index] = count;
  activeQuadrats[activeQuadratsOffset + index] = u32(count > 0u);`}),...new t({id:`${r}-internal-quadrat-area-sample-sum`,input:g,output:e.createDataView(_.buffer,{format:`uint32`,length:1,byteOffset:_.byteOffset}),operation:`sum`}).getCommandNodes(e),...new t({id:`${r}-internal-active-quadrat-sum`,input:o,output:e.createDataView(_.buffer,{format:`uint32`,length:1,byteOffset:_.byteOffset+Uint32Array.BYTES_PER_ELEMENT}),operation:`sum`}).getCommandNodes(e),...new t({id:`${r}-internal-quadrat-area-extent-reduction`,input:g,output:c,operation:`extent`}).getCommandNodes(e),s(e,{id:`${r}-quadrat-area-totals`,operation:G,variant:`quadrat-area-totals`,bindings:[{name:`areaExtent`,view:c,type:`u32`,access:`read`},{name:`areaTotals`,view:_,type:`u32`,access:`read_write`}],invocationCount:1,body:`areaTotals[areaTotalsOffset + 2u] =
    u32(areaExtent[areaExtentOffset] == areaExtent[areaExtentOffset + 1u]);`}))}if(m.quadratAreas&&M.push(s(e,{id:`${r}-quadrat-areas`,operation:G,variant:`quadrat-areas`,bindings:[{name:`parameters`,view:T,type:`f32`,access:`read`},{name:`quadratAreas`,view:m.quadratAreas,type:`f32`,access:`read_write`},...v&&g&&_?[O(v),{name:`areaSamples`,view:g,type:`u32`,access:`read`},{name:`areaTotals`,view:_,type:`u32`,access:`read`}]:[]],invocationCount:p,declarations:`${S}${E}`,body:v?`let total = areaTotals[areaTotalsOffset];
  var area = getQuietNaN(index);
  if (total > 0u && isStudyWindowUsable()) {
    area = f32(areaSamples[areaSamplesOffset + index]) * studyWindowSummaryValue(4u) / f32(total);
  }
  quadratAreas[quadratAreasOffset + index] = area;`:`quadratAreas[quadratAreasOffset + index] =
    (parameters[parametersOffset + 2u] - parameters[parametersOffset]) *
    (parameters[parametersOffset + 3u] - parameters[parametersOffset + 1u]) / ${p}.0;`})),m.quadratStatistics){let t=p>K?le(e,{id:r,counts:h,cellOffsets:j.cellOffsets,cellCount:A,window:g&&_?{areaSamples:g,areaTotals:_}:void 0}):void 0;if(t&&M.push(...t.nodes),M.push(s(e,{id:`${r}-quadrat-statistics`,operation:G,variant:`quadrat-statistics`,bindings:[{name:`quadratCounts`,view:h,type:`u32`,access:`read`},...g&&_?[{name:`areaSamples`,view:g,type:`u32`,access:`read`},{name:`areaTotals`,view:_,type:`u32`,access:`read`}]:[],{name:`parameters`,view:T,type:`f32`,access:`read`},{name:`cellOffsets`,view:j.cellOffsets,type:`u32`,access:`read`},...t?[o(`squareSum`,t.squareSum)]:[],...t?.chiSquareSum?[o(`chiSquareSum`,t.chiSquareSum)]:[],{name:`quadratStatistics`,view:m.quadratStatistics,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${S}
${l}
${Q}
${se(p)}
const CELL_COUNT: u32 = ${A}u;
const QUADRAT_COUNT: u32 = ${p}u;`,body:v?`let nan = getQuietNaN(index);
  let m = f32(areaTotals[areaTotalsOffset + 1u]);
  let total = f32(areaTotals[areaTotalsOffset]);
  let equalAreas = areaTotals[areaTotalsOffset + 2u] != 0u;
  let n = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
  let mean = select(nan, n / m, m > 0.0);
  ${t?`let squares = squareSum[squareSumOffset];
  var chiSquare = chiSquareSum[chiSquareSumOffset];`:`var squares = 0.0;
  var chiSquare = 0.0;
  for (var quadrat = 0u; quadrat < QUADRAT_COUNT; quadrat++) {
    let samples = areaSamples[areaSamplesOffset + quadrat];
    if (samples > 0u) {
      let expected = select(n * f32(samples) / total, mean, equalAreas);
      let centered = f32(quadratCounts[quadratCountsOffset + quadrat]) - expected;
      squares += centered * centered;
      chiSquare += centered * centered / expected;
    }
  }`}
  let variance = select(nan, squares / (m - 1.0), m > 1.0);
  var ratio = select(nan, chiSquare / (m - 1.0), m > 1.0 && n > 0.0);
  if (equalAreas) {
    // Preserve the legacy operations exactly when every quadrat has the same positive area.
    ratio = select(nan, variance / mean, m > 1.0 && mean > 0.0);
    chiSquare = (m - 1.0) * ratio;
  }
  if (!(m > 1.0 && n > 0.0)) { chiSquare = nan; }
  quadratStatistics[quadratStatisticsOffset] = m;
  quadratStatistics[quadratStatisticsOffset + 1u] = mean;
  quadratStatistics[quadratStatisticsOffset + 2u] = variance;
  quadratStatistics[quadratStatisticsOffset + 3u] = ratio;
  quadratStatistics[quadratStatisticsOffset + 4u] = chiSquare;
  quadratStatistics[quadratStatisticsOffset + 5u] = m - 1.0;
  quadratStatistics[quadratStatisticsOffset + 6u] = select(nan,
    getChiSquarePValue(chiSquare, m - 1.0, u32(parameters[parametersOffset + 6u] + 0.5)),
    isFiniteValue(chiSquare));`:`let nan = getQuietNaN(index);
  let m = f32(QUADRAT_COUNT);
  let n = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
  let mean = n / m;
  ${t?`let squares = squareSum[squareSumOffset];`:`// One serial fixed-order loop: bitwise reproducible.
  var squares = 0.0;
  for (var quadrat = 0u; quadrat < QUADRAT_COUNT; quadrat++) {
    let centered = f32(quadratCounts[quadratCountsOffset + quadrat]) - mean;
    squares += centered * centered;
  }`}
  let hasVariance = QUADRAT_COUNT > 1u;
  let variance = select(nan, squares / (m - 1.0), hasVariance);
  let ratio = select(nan, variance / mean, hasVariance && mean > 0.0);
  quadratStatistics[quadratStatisticsOffset] = m;
  quadratStatistics[quadratStatisticsOffset + 1u] = mean;
  quadratStatistics[quadratStatisticsOffset + 2u] = variance;
  quadratStatistics[quadratStatisticsOffset + 3u] = ratio;
  let chiSquare = select(nan, (m - 1.0) * ratio, isFiniteValue(ratio));
  quadratStatistics[quadratStatisticsOffset + 4u] = chiSquare;
  quadratStatistics[quadratStatisticsOffset + 5u] = m - 1.0;
  quadratStatistics[quadratStatisticsOffset + 6u] = select(
    nan,
    getChiSquarePValue(chiSquare, m - 1.0, u32(parameters[parametersOffset + 6u] + 0.5)),
    isFiniteValue(chiSquare));`})),g){let t=n(e,`${r}-quadrat-invalid`,`uint32`,1);M.push(y(e,`${r}-quadrat-invalid-clear`,G,t),s(e,{id:`${r}-quadrat-unsampled`,operation:G,variant:`quadrat-unsampled`,bindings:[{name:`quadratCounts`,view:h,type:`u32`,access:`read`},{name:`areaSamples`,view:g,type:`u32`,access:`read`},{name:`unsampled`,view:t,type:`atomic<u32>`,access:`read_write`}],invocationCount:p,body:`if (areaSamples[areaSamplesOffset + index] == 0u &&
      quadratCounts[quadratCountsOffset + index] > 0u) {
    atomicOr(&unsampled[unsampledOffset], 1u);
  }`}),s(e,{id:`${r}-quadrat-invalid-finish`,operation:G,variant:`quadrat-invalid-finish`,bindings:[{name:`unsampled`,view:t,type:`u32`,access:`read`},{name:`quadratStatistics`,view:m.quadratStatistics,type:`f32`,access:`read_write`}],invocationCount:1,declarations:S,body:`if (unsampled[unsampledOffset] != 0u) {
    let nan = getQuietNaN(index);
    quadratStatistics[quadratStatisticsOffset + 1u] = nan;
    quadratStatistics[quadratStatisticsOffset + 2u] = nan;
    quadratStatistics[quadratStatisticsOffset + 3u] = nan;
    quadratStatistics[quadratStatisticsOffset + 4u] = nan;
    quadratStatistics[quadratStatisticsOffset + 6u] = nan;
  }`}))}}}return M}};function le(e,t){let{id:n,counts:r,cellOffsets:i,cellCount:c,window:l}=t,u=r.length,d=(t,r)=>a(e,`${n}-internal-${t}`,`float32`,r),f=d(`quadrat-square-terms`,u),p=d(`quadrat-square-sum`,1),m=l?d(`quadrat-chi-square-terms`,u):void 0,h=l?d(`quadrat-chi-square-sum`,1):void 0,g=[s(e,{id:`${n}-quadrat-moment-terms`,operation:G,variant:`quadrat-moment-terms`,invocationCount:u,bindings:[o(`quadratCounts`,r),o(`cellOffsets`,i),o(`squareTerms`,f,`read_write`),...l&&m?[o(`areaSamples`,l.areaSamples),o(`areaTotals`,l.areaTotals),o(`chiSquareTerms`,m,`read_write`)]:[]],body:`let n = f32(cellOffsets[cellOffsetsOffset + ${c}u]);
  ${l?`let samples = areaSamples[areaSamplesOffset + index];
  if (samples == 0u) {
    squareTerms[squareTermsOffset + index] = 0.0;
    chiSquareTerms[chiSquareTermsOffset + index] = 0.0;
    return;
  }
  let m = f32(areaTotals[areaTotalsOffset + 1u]);
  let total = f32(areaTotals[areaTotalsOffset]);
  let equalAreas = areaTotals[areaTotalsOffset + 2u] != 0u;
  let expected = select(n * f32(samples) / total, n / m, equalAreas);`:`let expected = n / ${u}.0;`}
  let centered = f32(quadratCounts[quadratCountsOffset + index]) - expected;
  let square = centered * centered;
  squareTerms[squareTermsOffset + index] = square;
  ${l?`chiSquareTerms[chiSquareTermsOffset + index] = square / expected;`:``}`}),...x(e,{id:`${n}-internal-quadrat-squares`,operation:G,input:f,output:p})];return m&&h&&g.push(...x(e,{id:`${n}-internal-quadrat-chi-squares`,operation:G,input:m,output:h})),{nodes:g,squareSum:p,chiSquareSum:h}}var $=700;function ue({random:e,world:t}){return{source:F(e,$),world:t,pattern:{key:``,positions:new Float32Array(2),index:N(new Float32Array(2)),nearest:new Int32Array,clarkEvans:0},focus:{row:-1}}}function de(e,t,n){let r=`${t}:${n}`;if(e.pattern.key===r)return e.pattern;let i=R(e.source,e.world.width,1,t),a=L(i,I(e.world.width,1,n)),o=Array.from({length:$},(e,t)=>t).filter(e=>a[e]),s=new Int32Array($).fill(-1),c=0;for(let e of o){let t=1/0;for(let n of o){if(n===e)continue;let r=Math.hypot(i[e*2]-i[n*2],i[e*2+1]-i[n*2+1]);r<t&&(t=r,s[e]=n)}c+=t}let l=e.world.width*(n/100),u=.5/Math.sqrt(o.length/l);return e.pattern={key:r,positions:i,index:N(i),nearest:s,clarkEvans:o.length>1?c/o.length/u:0},e.pattern}var fe=A({parameters:z,caption:`Quadrat counts (grid) and nearest-neighbor distance (dots, dark is close).`,createInputs:ue,build(e,t,n){let r=n.quadratGrid,{world:i}=t,a=e.allocate(`positions`,`float32x2`,$),o=e.allocate(`mask`,`uint32`,$),s=e.allocate(`parameters`,`float32`,8),c=e.allocate(`nearest`,`float32`,$),l=e.allocate(`quadrat-counts`,`uint32`,r*r);return e.graph.add(new ce({positions:a.view,mask:o.view,parameters:s.view,gridSize:[32,32],quadratGrid:[r,r],output:{nearestNeighborDistances:c.view,quadratCounts:l.view}})),{outputs:{positions:a,nearest:c,cells:P(e,`cells`,l,r*r,{flipColumns:r})},update:e=>{a.write(R(t.source,i.width,1,e.clustering)),o.write(L(R(t.source,i.width,1,e.clustering),I(i.width,1,e.mask))),s.write(W({bounds:[0,0,i.width,1],indexCellSizeHint:.05}))}}},rebuildOn:[`quadratGrid`],interaction:{kind:`probe`,hint:`hover a point or a quadrat`,rest:[.4,.5],resolve(e,{inputs:t,outputs:n,values:r,pixelSize:i,peek:a}){let o=de(t,r.clustering,r.mask),s=r.quadratGrid,c=M(o.index,e.x,e.y,t.focus.row),l=c>=0&&o.nearest[c]>=0&&o.index.distanceTo(c,e.x,e.y)<i*9;t.focus.row=l?c:-1;let u=`R ${o.clarkEvans.toFixed(2)}`,d=[];if(l){let e=o.nearest[c],t=[o.positions[c*2],o.positions[c*2+1]],n=[o.positions[e*2],o.positions[e*2+1]];return d.push({shape:`line`,from:t,to:n},{shape:`dot`,at:n},{shape:`ring`,at:t,radius:i*7}),{glyphs:d,readout:`nn ${Math.hypot(n[0]-t[0],n[1]-t[1]).toFixed(3)} · ${u}`}}let f=j(s,s,[0,0,t.world.width,1],e.x,e.y),p=f.column/s*t.world.width,m=(f.column+1)/s*t.world.width;d.push({shape:`box`,minimum:[p,1-(f.row+1)/s],maximum:[m,1-f.row/s]});let h=a(n.cells)?.[f.index],g=$*(r.mask/100)/(s*s);return{glyphs:d,readout:`quadrat ${h??`…`} points (expected ${g.toFixed(0)}) · ${u}`}}},draw:({outputs:e,values:t})=>[{layer:`raster`,values:e.cells,columns:t.quadratGrid,rows:t.quadratGrid,range:[0,$/(t.quadratGrid*t.quadratGrid)*3.5],alpha:.8},{layer:`dots`,positions:e.positions,values:e.nearest,ramp:`sequential`,range:[0,.04],radius:2.8}]});export{fe as default};