import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./empty-geometry-nodes-CZ7VnqYu.js";import{t as n}from"./geometry-output-destinations-D4w2Li4k.js";import{c as r,d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{b as o,s}from"./spatial-context-DmS4L1rK.js";import{_ as c,j as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as f}from"./polygon-ring-ranges-wgsl-CHUTFPQq.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{N as m,j as h,l as g,s as _,u as v}from"./pointer-overlay-BrluZLp7.js";import{n as y}from"./define-run-CmSjKmXo.js";import{s as b,v as x,y as S}from"./polygon-set-DMrGwuDH.js";import{i as C,p as w}from"./pointer-support-0C5G28pV.js";import{tf as T}from"./entry-preview-BpX85BBF.js";var E=`GPULabelPoint`,D=Object.freeze({...s,measure:`distance`}),O=64,k=Math.floor(4294967295/O),A=Math.floor(Math.sqrt(4294967295));function j(e){let t=a(e,[`id`,`spatialContext`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`initialGridSize`,`refinementGridSize`,`refinementRounds`,`refinementCandidates`,`smallFeatureVertexLimit`,`output`]),n=a(t.output,[`points`,`publishedCenterClearance`,`precisionLimited`,`degenerate`]);return Object.freeze({...t,...t.spatialContext?{spatialContext:r(t.spatialContext)}:{},output:Object.freeze({...n})})}var M=class{id;props;spatialContext;featureCount;initialGridSize;refinementGridSize;refinementRounds;refinementCandidates;smallFeatureVertexLimit;constructor(t){let r=j(t);this.id=r.id??`label-point`,this.props=r,this.spatialContext=o(this.id,r.spatialContext,D),this.initialGridSize=r.initialGridSize??16,this.refinementGridSize=r.refinementGridSize??8,this.refinementRounds=r.refinementRounds??6,this.refinementCandidates=r.refinementCandidates??4,this.smallFeatureVertexLimit=r.smallFeatureVertexLimit??32;let{id:i}=this;c(i,`initialGridSize`,this.initialGridSize,2,A),c(i,`refinementGridSize`,this.refinementGridSize,3,A),c(i,`refinementRounds`,this.refinementRounds,0),c(i,`refinementCandidates`,this.refinementCandidates,1,16),c(i,`smallFeatureVertexLimit`,this.smallFeatureVertexLimit,0),l(r.positions,[`float32x2`],`${i} positions`);for(let e of[`ringOffsets`,`polygonOffsets`,`featureOffsets`])if(l(r[e],[`uint32`],`${i} ${e}`),r[e].length<1)throw Error(`${i} ${e} must contain a terminal row`);this.featureCount=r.featureOffsets.length-1,c(i,`feature count`,this.featureCount,0,k);let{points:a,publishedCenterClearance:s,degenerate:d}=r.output;if(l(a,[`float32x2`],`${i} output.points`),a.length!==this.featureCount)throw Error(`${i} output.points must hold ${this.featureCount} rows`);if(s&&(l(s,[`float32`],`${i} output.publishedCenterClearance`),s.length!==this.featureCount))throw Error(`${i} output.publishedCenterClearance must hold ${this.featureCount} rows`);if(d&&(l(d,[`uint32`],`${i} output.degenerate`),d.length!==this.featureCount))throw Error(`${i} output.degenerate must hold ${this.featureCount} rows`);r.output.precisionLimited&&(l(r.output.precisionLimited,[`uint32`],`${i} output.precisionLimited`),e(i,r.output.precisionLimited.length===this.featureCount,`output.precisionLimited must hold ${this.featureCount} rows`)),n(i,`precisionLimited`,r.output.precisionLimited,{points:a,publishedCenterClearance:s,degenerate:d}),u(i,[a,s,d,r.output.precisionLimited],[r.positions,r.ringOffsets,r.featureOffsets,r.polygonOffsets])}getCommandNodes(e){let{props:n,id:r}=this,{points:a,publishedCenterClearance:o,degenerate:s,precisionLimited:c}=n.output;if(p(e,r,{positions:n.positions,ringOffsets:n.ringOffsets,featureOffsets:n.featureOffsets,polygonOffsets:n.polygonOffsets,"output.points":a,"output.publishedCenterClearance":o,"output.precisionLimited":c,"output.degenerate":s}),n.positions.length===0)return t(e,r,E,{points:{view:a,value:NaN},clearance:{view:o,value:NaN},degenerate:{view:s,value:1},precisionLimited:{view:c,value:0}});let l=i(e,`${r}-search-clearance`,`float32`,this.featureCount),u=[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:n.ringOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:n.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:n.polygonOffsets,type:`u32`,access:`read`}];u.push({name:`pointsOut`,view:a,type:`f32`,access:`read_write`}),l&&u.push({name:`distancesOut`,view:l,type:`f32`,access:`read_write`}),s&&u.push({name:`degenerateOut`,view:s,type:`u32`,access:`read_write`});let m=`const ROW_COUNT: u32 = ${n.positions.length}u;
const RING_COUNT: u32 = ${n.ringOffsets.length-1}u;
const POLYGON_COUNT: u32 = ${n.polygonOffsets.length-1}u;
const FEATURE_COUNT: u32 = ${this.featureCount}u;
const INITIAL_GRID_SIZE: u32 = ${this.initialGridSize}u;
const REFINEMENT_GRID_SIZE: u32 = ${this.refinementGridSize}u;
const REFINEMENT_ROUNDS: u32 = ${this.refinementRounds}u;
const CANDIDATE_COUNT: u32 = ${this.refinementCandidates}u;
const SMALL_FEATURE_VERTEX_LIMIT: u32 = ${this.smallFeatureVertexLimit}u;
const WORKGROUP_SIZE: u32 = ${O}u;
const LARGE: f32 = 3.0e38;
${N}${P}
// Feature -> polygons -> rings.
${f}`,h=(e,t)=>`
  pointsOut[pointsOutOffset + 2u * ${e}] = result.x;
  pointsOut[pointsOutOffset + 2u * ${e} + 1u] = result.y;
  ${l?`distancesOut[distancesOutOffset + ${e}] = select(max(bestDistance, 0.0), nan, ${t});`:``}
  ${s?`degenerateOut[degenerateOutOffset + ${e}] = isDegenerate;`:``}`,g=[d(e,{id:`${r}-search`,operation:E,variant:`small`,bindings:u,invocationCount:this.featureCount,declarations:m,body:`let nan = bitcast<f32>(0x7fc00000u | (index & 0u));
  let ringStart = getRingStart(index);
  let ringEnd = max(getRingEnd(index), ringStart);
  let rowStart = getRingRowStart(ringStart);
  let rowEnd = max(getRingRowStart(ringEnd), rowStart);
  if (rowEnd - rowStart > SMALL_FEATURE_VERTEX_LIMIT) {
    return;
  }
  var result = vec2<f32>(nan);
  var bestDistance = nan;
  var isDegenerate = 1u;
  if (rowEnd > rowStart) {
    var minimum = getPosition(rowStart);
    var maximum = minimum;
    for (var row = rowStart + 1u; row < rowEnd; row++) {
      let p = getPosition(row);
      minimum = min(minimum, p);
      maximum = max(maximum, p);
    }
    let origin = 0.5 * (minimum + maximum);
    let size = maximum - minimum;
    var halfSize = 0.5 * max(size.x, size.y);
    // Seeds: first vertex (on the boundary, the fallback), then scanline midpoints.
    var best = vec3<f32>(getPosition(rowStart) - origin, 0.0);
    var bestIsSet = false;
    for (var seedIndex = 0u; seedIndex < 3u; seedIndex++) {
      let fraction = select(select(0.0, -0.2, seedIndex == 1u), 0.2, seedIndex == 2u);
      let seed = getScanlineSeed(ringStart, ringEnd, origin, fraction * size.y);
      if (seed.z > 0.0) {
        let candidate = vec3<f32>(seed.xy, getSignedDistance(seed.xy, ringStart, ringEnd, origin));
        if (!bestIsSet || candidate.z > best.z) {
          best = candidate;
          bestIsSet = true;
        }
      }
    }
    if (!bestIsSet) {
      // Archipelago fallback: every part missed the three feature scanlines, so repeat them through
      // the bounds of the largest ring instead of settling for a boundary vertex.
      let part = getLargestRingBounds(ringStart, ringEnd, origin);
      for (var seedIndex = 0u; seedIndex < 3u; seedIndex++) {
        let fraction = select(select(0.0, -0.2, seedIndex == 1u), 0.2, seedIndex == 2u);
        let seed = getScanlineSeed(ringStart, ringEnd, origin, 0.5 * (part.y + part.w) + fraction * (part.w - part.y));
        if (seed.z > 0.0) {
          let candidate = vec3<f32>(seed.xy, getSignedDistance(seed.xy, ringStart, ringEnd, origin));
          if (!bestIsSet || candidate.z > best.z) {
            best = candidate;
            bestIsSet = true;
          }
        }
      }
    }
    if (!bestIsSet) {
      best.z = getSignedDistance(best.xy, ringStart, ringEnd, origin);
    }
    if (halfSize > 0.0) {
      var top = array<vec3<f32>, CANDIDATE_COUNT>();
      for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
        top[slot] = vec3<f32>(0.0, 0.0, -LARGE);
      }
      scoreGrid(vec2<f32>(0.0), halfSize, INITIAL_GRID_SIZE, ringStart, ringEnd, origin, &top);
      let cellHalfSize = halfSize / f32(INITIAL_GRID_SIZE);
      for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
        var local = top[slot];
        // Candidates are sorted by distance, so once the cell bound cannot beat the best, stop.
        if (local.z + 1.4142135 * cellHalfSize <= best.z) {
          break;
        }
        if (local.z > best.z) {
          best = local;
        }
        var windowHalfSize = 2.0 * cellHalfSize;
        for (var round = 0u; round < REFINEMENT_ROUNDS; round++) {
          local = searchWindow(local.xy, windowHalfSize, REFINEMENT_GRID_SIZE, ringStart, ringEnd, origin, local);
          windowHalfSize = 2.0 * windowHalfSize / f32(REFINEMENT_GRID_SIZE);
        }
        if (local.z > best.z) {
          best = local;
        }
      }
    }
    result = origin + best.xy;
    bestDistance = best.z;
    isDegenerate = select(0u, 1u, best.z <= 0.0);
  }${h(`index`,`rowEnd <= rowStart`)}`}),d(e,{id:`${r}-search-workgroup`,operation:E,variant:`workgroup`,bindings:u,invocationCount:this.featureCount*O,workgroupSize:O,guardIndex:!1,declarations:m,body:`let feature = workgroupIndex;
  let lane = localInvocationIndex;
  if (feature >= FEATURE_COUNT) {
    return;
  }
  let nan = bitcast<f32>(0x7fc00000u | (feature & 0u));
  let ringStart = getRingStart(feature);
  let ringEnd = max(getRingEnd(feature), ringStart);
  let rowStart = getRingRowStart(ringStart);
  let rowEnd = max(getRingRowStart(ringEnd), rowStart);
  if (lane == 0u) {
    sharedUint[0] = select(0u, 1u, rowEnd - rowStart > SMALL_FEATURE_VERTEX_LIMIT);
  }
  if (workgroupUniformLoad(&sharedUint[0]) == 0u) {
    return;
  }
  var localMinimum = vec2<f32>(LARGE);
  var localNegativeMaximum = vec2<f32>(LARGE);
  for (var row = rowStart + lane; row < rowEnd; row += WORKGROUP_SIZE) {
    let p = getPosition(row);
    localMinimum = min(localMinimum, p);
    localNegativeMaximum = min(localNegativeMaximum, -p);
  }
  let minimum = vec2<f32>(reduceMinFloat(lane, localMinimum.x), reduceMinFloat(lane, localMinimum.y));
  let maximum = -vec2<f32>(reduceMinFloat(lane, localNegativeMaximum.x), reduceMinFloat(lane, localNegativeMaximum.y));
  let origin = 0.5 * (minimum + maximum);
  let size = maximum - minimum;
  let halfSize = 0.5 * max(size.x, size.y);
  var best = vec3<f32>(getPosition(rowStart) - origin, 0.0);
  var bestIsSet = false;
  for (var seedIndex = 0u; seedIndex < 3u; seedIndex++) {
    let fraction = select(select(0.0, -0.2, seedIndex == 1u), 0.2, seedIndex == 2u);
    let seed = getScanlineSeedCooperative(lane, ringStart, ringEnd, origin, fraction * size.y);
    if (seed.z > 0.0) {
      let candidate = vec3<f32>(seed.xy, getSignedDistanceCooperative(lane, seed.xy, ringStart, ringEnd, origin));
      if (!bestIsSet || candidate.z > best.z) {
        best = candidate;
        bestIsSet = true;
      }
    }
  }
  if (!bestIsSet) {
    // Archipelago fallback (see the serial kernel): scanlines through the largest ring's bounds.
    let part = getLargestRingBoundsCooperative(lane, ringStart, ringEnd, origin);
    for (var seedIndex = 0u; seedIndex < 3u; seedIndex++) {
      let fraction = select(select(0.0, -0.2, seedIndex == 1u), 0.2, seedIndex == 2u);
      let seed = getScanlineSeedCooperative(lane, ringStart, ringEnd, origin, 0.5 * (part.y + part.w) + fraction * (part.w - part.y));
      if (seed.z > 0.0) {
        let candidate = vec3<f32>(seed.xy, getSignedDistanceCooperative(lane, seed.xy, ringStart, ringEnd, origin));
        if (!bestIsSet || candidate.z > best.z) {
          best = candidate;
          bestIsSet = true;
        }
      }
    }
  }
  if (!bestIsSet) {
    best.z = getSignedDistanceCooperative(lane, best.xy, ringStart, ringEnd, origin);
  }
  if (halfSize > 0.0) {
    var topDistance = array<f32, CANDIDATE_COUNT>();
    var topCell = array<u32, CANDIDATE_COUNT>();
    for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
      topDistance[slot] = -LARGE;
      topCell[slot] = NO_CELL;
    }
    // Each lane scores the first-grid cells lane, lane + 64, ... in order and keeps its best few.
    let initialCellSize = 2.0 * halfSize / f32(INITIAL_GRID_SIZE);
    for (var cellIndex = lane; cellIndex < INITIAL_GRID_SIZE * INITIAL_GRID_SIZE; cellIndex += WORKGROUP_SIZE) {
      let p = getGridPoint(vec2<f32>(0.0), halfSize, initialCellSize, INITIAL_GRID_SIZE, cellIndex);
      var entryDistance = getSignedDistance(p, ringStart, ringEnd, origin);
      var entryCell = cellIndex;
      for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
        if (entryDistance > topDistance[slot]) {
          let displacedDistance = topDistance[slot];
          let displacedCell = topCell[slot];
          topDistance[slot] = entryDistance;
          topCell[slot] = entryCell;
          entryDistance = displacedDistance;
          entryCell = displacedCell;
        }
      }
    }
    let cellHalfSize = halfSize / f32(INITIAL_GRID_SIZE);
    for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
      // Next best first-grid cell over all lanes: highest distance, earliest cell on ties.
      let winner = reduceArgMax(lane, topDistance[0], topCell[0]);
      if (winner.cell != NO_CELL && lane == winner.cell % WORKGROUP_SIZE) {
        for (var shift = 0u; shift + 1u < CANDIDATE_COUNT; shift++) {
          topDistance[shift] = topDistance[shift + 1u];
          topCell[shift] = topCell[shift + 1u];
        }
        topDistance[CANDIDATE_COUNT - 1u] = -LARGE;
        topCell[CANDIDATE_COUNT - 1u] = NO_CELL;
      }
      var local = vec3<f32>(0.0, 0.0, -LARGE);
      if (winner.cell != NO_CELL) {
        local = vec3<f32>(getGridPoint(vec2<f32>(0.0), halfSize, initialCellSize, INITIAL_GRID_SIZE, winner.cell), winner.distance);
      }
      if (local.z + 1.4142135 * cellHalfSize <= best.z) {
        break;
      }
      if (local.z > best.z) {
        best = local;
      }
      var windowHalfSize = 2.0 * cellHalfSize;
      for (var round = 0u; round < REFINEMENT_ROUNDS; round++) {
        local = searchWindowCooperative(lane, local.xy, windowHalfSize, REFINEMENT_GRID_SIZE, ringStart, ringEnd, origin, local);
        windowHalfSize = 2.0 * windowHalfSize / f32(REFINEMENT_GRID_SIZE);
      }
      if (local.z > best.z) {
        best = local;
      }
    }
  }
  if (lane == 0u) {
    let result = origin + best.xy;
    let bestDistance = best.z;
    let isDegenerate = select(0u, 1u, best.z <= 0.0);${h(`feature`,`false`)}
  }`})],_=c||s?i(e,`${r}-publication-flags`,`uint32x2`,this.featureCount):void 0,v=`const ROW_COUNT: u32 = ${n.positions.length}u;
const RING_COUNT: u32 = ${n.ringOffsets.length-1}u;
const POLYGON_COUNT: u32 = ${n.polygonOffsets.length-1}u;
const CANDIDATE_COUNT: u32 = ${this.refinementCandidates}u;
const LARGE: f32 = 3.0e38;
${N}
${f}`;return g.push(d(e,{id:`${r}-published-clearance`,operation:E,variant:`published-clearance`,invocationCount:this.featureCount,declarations:v,bindings:[...u.filter(e=>[`positions`,`ringOffsets`,`featureOffsets`,`polygonOffsets`].includes(e.name)),{name:`points`,view:a,type:`f32`,access:`read_write`},...o||_?[{name:`searchClearance`,view:l,type:`f32`,access:`read`}]:[],...o?[{name:`clearance`,view:o,type:`f32`,access:`read_write`}]:[],..._?[{name:`flags`,view:_,type:`u32`,access:`read_write`}]:[]],body:`var point = vec2f(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
  let empty = any((bitcast<vec2u>(point) & vec2u(0x7f800000u)) == vec2u(0x7f800000u));
  var signedClearance = bitcast<f32>(0x7fc00000u | (index & 0u));
  var usedFallback = false;
  if (!empty) {
    // Project segments in center-relative coordinates: an absolute projected witness can round
    // across the entire local distance even when the center itself is exactly representable.
    signedClearance = getSignedDistance(vec2f(0.0), getRingStart(index), getRingEnd(index), point);
    if (signedClearance < 0.0) {
      point = getPosition(getRingRowStart(getRingStart(index)));
      signedClearance = getSignedDistance(vec2f(0.0), getRingStart(index), getRingEnd(index), point);
      points[pointsOffset + index * 2u] = point.x;
      points[pointsOffset + index * 2u + 1u] = point.y;
      usedFallback = true;
    }
  }
  let distance = max(0.0, signedClearance);
  ${o||_?`let searchRadius = searchClearance[searchClearanceOffset + index];`:``}
  ${o?`clearance[clearanceOffset + index] = select(distance, searchRadius, empty);`:``}
  ${_?`flags[flagsOffset + index * 2u] = select(0u, 1u, !empty && (usedFallback || distance < searchRadius)); flags[flagsOffset + index * 2u + 1u] = select(0u, 1u, empty || distance <= 0.0);`:``}`})),_&&g.push(d(e,{id:`${r}-published-status`,operation:E,variant:`published-status`,invocationCount:this.featureCount,bindings:[{name:`flags`,view:_,type:`u32`,access:`read`},...c?[{name:`precisionLimited`,view:c,type:`u32`,access:`read_write`}]:[],...s?[{name:`publishedDegenerate`,view:s,type:`u32`,access:`read_write`}]:[]],body:`${c?`precisionLimited[precisionLimitedOffset + index] = flags[flagsOffset + index * 2u];`:``}
  ${s?`publishedDegenerate[publishedDegenerateOffset + index] = flags[flagsOffset + index * 2u + 1u];`:``}`})),g}},N=`
fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

fn getRingRowStart(ring: u32) -> u32 {
  return min(ringOffsets[ringOffsetsOffset + ring], ROW_COUNT);
}

fn getRingRowEnd(ring: u32) -> u32 {
  return min(ringOffsets[ringOffsetsOffset + ring + 1u], ROW_COUNT);
}

fn getSegmentDistanceSquared(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
  let edge = b - a;
  let lengthSquared = dot(edge, edge);
  var t = 0.0;
  if (lengthSquared > 0.0) {
    t = clamp(dot(p - a, edge) / lengthSquared, 0.0, 1.0);
  }
  let offset = p - (a + t * edge);
  return dot(offset, offset);
}

// Signed distance to the boundary of all rings: positive inside under the even-odd rule.
fn getSignedDistance(p: vec2<f32>, ringStart: u32, ringEnd: u32, origin: vec2<f32>) -> f32 {
  var minimumSquared = LARGE;
  var inside = false;
  for (var ring = ringStart; ring < ringEnd; ring++) {
    let rowStart = getRingRowStart(ring);
    let rowEnd = getRingRowEnd(ring);
    if (rowEnd > rowStart) {
      var previous = getPosition(rowEnd - 1u) - origin;
      for (var row = rowStart; row < rowEnd; row++) {
        let current = getPosition(row) - origin;
        minimumSquared = min(minimumSquared, getSegmentDistanceSquared(p, previous, current));
        // f32 sampling test: it only places the candidate label point; topology uses utils/exact-geometry-wgsl.ts.
        if ((current.y > p.y) != (previous.y > p.y)) {
          let crossingX = previous.x + (p.y - previous.y) * (current.x - previous.x) / (current.y - previous.y);
          if (p.x < crossingX) {
            inside = !inside;
          }
        }
        previous = current;
      }
    }
  }
  let distance = sqrt(minimumSquared);
  return select(-distance, distance, inside);
}

// Bounds (minimum.xy, maximum.xy) relative to origin of ring 'ring'.
fn getRingBounds(ring: u32, origin: vec2<f32>) -> vec4<f32> {
  let rowStart = getRingRowStart(ring);
  let rowEnd = getRingRowEnd(ring);
  var minimum = vec2<f32>(LARGE);
  var maximum = vec2<f32>(-LARGE);
  for (var row = rowStart; row < rowEnd; row++) {
    let p = getPosition(row) - origin;
    minimum = min(minimum, p);
    maximum = max(maximum, p);
  }
  return vec4<f32>(minimum, maximum);
}

// Bounds of the ring with the largest extent (first on ties), used only when the feature-wide
// scanlines found no interior seed.
fn getLargestRingBounds(ringStart: u32, ringEnd: u32, origin: vec2<f32>) -> vec4<f32> {
  var largest = vec4<f32>(0.0);
  var largestExtent = -LARGE;
  for (var ring = ringStart; ring < ringEnd; ring++) {
    let bounds = getRingBounds(ring, origin);
    let extent = max(bounds.z - bounds.x, bounds.w - bounds.y);
    if (extent > largestExtent) {
      largestExtent = extent;
      largest = bounds;
    }
  }
  return largest;
}

// Midpoint of the leftmost interior interval on the horizontal line y = lineY (relative to the
// bounds center). f32 sampling code like getSignedDistance (see utils/exact-geometry-wgsl.ts for topology). Returns (x, y, 1) or z = 0 when there is none.
fn getScanlineSeed(ringStart: u32, ringEnd: u32, origin: vec2<f32>, lineY: f32) -> vec3<f32> {
  var firstX = LARGE;
  var firstCount = 0u;
  for (var scanPass = 0u; scanPass < 2u; scanPass++) {
    var secondX = LARGE;
    for (var ring = ringStart; ring < ringEnd; ring++) {
      let rowStart = getRingRowStart(ring);
      let rowEnd = getRingRowEnd(ring);
      if (rowEnd > rowStart) {
        var previous = getPosition(rowEnd - 1u) - origin;
        for (var row = rowStart; row < rowEnd; row++) {
          let current = getPosition(row) - origin;
          if ((current.y > lineY) != (previous.y > lineY)) {
            let crossingX = previous.x + (lineY - previous.y) * (current.x - previous.x) / (current.y - previous.y);
            if (scanPass == 0u) {
              if (crossingX < firstX) {
                firstX = crossingX;
                firstCount = 1u;
              } else if (crossingX == firstX) {
                firstCount += 1u;
              }
            } else if (crossingX > firstX) {
              secondX = min(secondX, crossingX);
            }
          }
          previous = current;
        }
      }
    }
    if (scanPass == 1u) {
      if (firstCount % 2u == 1u && secondX < LARGE) {
        return vec3<f32>(0.5 * (firstX + secondX), lineY, 1.0);
      }
    }
  }
  return vec3<f32>(0.0);
}

// Scores an n x n grid like searchWindow but keeps the best CANDIDATE_COUNT cells, sorted by
// signed distance descending (ties keep the earlier cell).
fn scoreGrid(
  center: vec2<f32>,
  halfSize: f32,
  gridSize: u32,
  ringStart: u32,
  ringEnd: u32,
  origin: vec2<f32>,
  top: ptr<function, array<vec3<f32>, CANDIDATE_COUNT>>
) {
  let cell = 2.0 * halfSize / f32(gridSize);
  for (var j = 0u; j < gridSize; j++) {
    for (var i = 0u; i < gridSize; i++) {
      let p = center - vec2<f32>(halfSize) + cell * (vec2<f32>(f32(i), f32(j)) + vec2<f32>(0.5));
      var entry = vec3<f32>(p, getSignedDistance(p, ringStart, ringEnd, origin));
      for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
        if (entry.z > (*top)[slot].z) {
          let displaced = (*top)[slot];
          (*top)[slot] = entry;
          entry = displaced;
        }
      }
    }
  }
}

// Scores an n x n grid of cell centers over [center - halfSize, center + halfSize]^2 and returns
// the better of the grid winner and \`best\` (ties keep the earlier candidate).
fn searchWindow(
  center: vec2<f32>,
  halfSize: f32,
  gridSize: u32,
  ringStart: u32,
  ringEnd: u32,
  origin: vec2<f32>,
  bestIn: vec3<f32>
) -> vec3<f32> {
  var best = bestIn;
  let cell = 2.0 * halfSize / f32(gridSize);
  for (var j = 0u; j < gridSize; j++) {
    for (var i = 0u; i < gridSize; i++) {
      let p = center - vec2<f32>(halfSize) + cell * (vec2<f32>(f32(i), f32(j)) + vec2<f32>(0.5));
      let distance = getSignedDistance(p, ringStart, ringEnd, origin);
      if (distance > best.z) {
        best = vec3<f32>(p, distance);
      }
    }
  }
  return best;
}

`,P=`// Workgroup-cooperative variants used by the one-workgroup-per-feature kernel. Reductions end in
// workgroupUniformLoad so their results are workgroup-uniform, which keeps later barriers legal.
const NO_CELL: u32 = 0xffffffffu;
var<workgroup> sharedUint: array<u32, 1>;
var<workgroup> reduceFloat: array<f32, WORKGROUP_SIZE>;
var<workgroup> reduceUint: array<u32, WORKGROUP_SIZE>;

struct ArgMax {
  distance: f32,
  cell: u32
}

fn reduceMinFloat(lane: u32, value: f32) -> f32 {
  reduceFloat[lane] = value;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      reduceFloat[lane] = min(reduceFloat[lane], reduceFloat[lane + stride]);
    }
    workgroupBarrier();
  }
  return workgroupUniformLoad(&reduceFloat[0]);
}

fn reduceSumUint(lane: u32, value: u32) -> u32 {
  reduceUint[lane] = value;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      reduceUint[lane] = reduceUint[lane] + reduceUint[lane + stride];
    }
    workgroupBarrier();
  }
  return workgroupUniformLoad(&reduceUint[0]);
}

// Highest distance over the workgroup, the lowest cell index among equal distances.
fn reduceArgMax(lane: u32, distance: f32, cell: u32) -> ArgMax {
  reduceFloat[lane] = distance;
  reduceUint[lane] = cell;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      let otherDistance = reduceFloat[lane + stride];
      let otherCell = reduceUint[lane + stride];
      if (otherDistance > reduceFloat[lane] || (otherDistance == reduceFloat[lane] && otherCell < reduceUint[lane])) {
        reduceFloat[lane] = otherDistance;
        reduceUint[lane] = otherCell;
      }
    }
    workgroupBarrier();
  }
  let winnerDistance = workgroupUniformLoad(&reduceFloat[0]);
  let winnerCell = workgroupUniformLoad(&reduceUint[0]);
  return ArgMax(winnerDistance, winnerCell);
}

fn getGridPoint(center: vec2<f32>, halfSize: f32, cell: f32, gridSize: u32, cellIndex: u32) -> vec2<f32> {
  let i = cellIndex % gridSize;
  let j = cellIndex / gridSize;
  return center - vec2<f32>(halfSize) + cell * (vec2<f32>(f32(i), f32(j)) + vec2<f32>(0.5));
}

// Same value as getSignedDistance: lanes stride over the segments of every ring.
fn getSignedDistanceCooperative(lane: u32, p: vec2<f32>, ringStart: u32, ringEnd: u32, origin: vec2<f32>) -> f32 {
  var minimumSquared = LARGE;
  var crossings = 0u;
  for (var ring = ringStart; ring < ringEnd; ring++) {
    let ringRowStart = getRingRowStart(ring);
    let ringRowEnd = getRingRowEnd(ring);
    for (var row = ringRowStart + lane; row < ringRowEnd; row += WORKGROUP_SIZE) {
      let current = getPosition(row) - origin;
      let previous = getPosition(select(row - 1u, ringRowEnd - 1u, row == ringRowStart)) - origin;
      minimumSquared = min(minimumSquared, getSegmentDistanceSquared(p, previous, current));
      // f32 sampling test: it only places the candidate label point; topology uses utils/exact-geometry-wgsl.ts.
      if ((current.y > p.y) != (previous.y > p.y)) {
        let crossingX = previous.x + (p.y - previous.y) * (current.x - previous.x) / (current.y - previous.y);
        if (p.x < crossingX) {
          crossings += 1u;
        }
      }
    }
  }
  let distance = sqrt(reduceMinFloat(lane, minimumSquared));
  return select(-distance, distance, (reduceSumUint(lane, crossings) & 1u) == 1u);
}

// Same ring as getLargestRingBounds: lanes stride over the rings, the largest extent wins (lowest
// ring on ties), and every lane then reads that ring's bounds. Workgroup-uniform result.
fn getLargestRingBoundsCooperative(lane: u32, ringStart: u32, ringEnd: u32, origin: vec2<f32>) -> vec4<f32> {
  var laneExtent = -LARGE;
  var laneRing = NO_CELL;
  for (var ring = ringStart + lane; ring < ringEnd; ring += WORKGROUP_SIZE) {
    let bounds = getRingBounds(ring, origin);
    let extent = max(bounds.z - bounds.x, bounds.w - bounds.y);
    if (extent > laneExtent) {
      laneExtent = extent;
      laneRing = ring;
    }
  }
  let winner = reduceArgMax(lane, laneExtent, laneRing);
  if (winner.cell == NO_CELL) { return vec4<f32>(0.0); }
  return getRingBounds(winner.cell, origin);
}

// Same value as getScanlineSeed. Pass 0 finds the leftmost crossing, pass 1 counts the crossings
// sharing it, pass 2 finds the next crossing to its right.
fn getScanlineSeedCooperative(lane: u32, ringStart: u32, ringEnd: u32, origin: vec2<f32>, lineY: f32) -> vec3<f32> {
  var firstX = LARGE;
  var firstCount = 0u;
  for (var scanPass = 0u; scanPass < 3u; scanPass++) {
    var localX = LARGE;
    var localCount = 0u;
    for (var ring = ringStart; ring < ringEnd; ring++) {
      let ringRowStart = getRingRowStart(ring);
      let ringRowEnd = getRingRowEnd(ring);
      for (var row = ringRowStart + lane; row < ringRowEnd; row += WORKGROUP_SIZE) {
        let current = getPosition(row) - origin;
        let previous = getPosition(select(row - 1u, ringRowEnd - 1u, row == ringRowStart)) - origin;
        if ((current.y > lineY) != (previous.y > lineY)) {
          let crossingX = previous.x + (lineY - previous.y) * (current.x - previous.x) / (current.y - previous.y);
          if (scanPass == 0u) {
            localX = min(localX, crossingX);
          } else if (scanPass == 1u) {
            if (crossingX == firstX) {
              localCount += 1u;
            }
          } else if (crossingX > firstX) {
            localX = min(localX, crossingX);
          }
        }
      }
    }
    if (scanPass == 0u) {
      firstX = reduceMinFloat(lane, localX);
    } else if (scanPass == 1u) {
      firstCount = reduceSumUint(lane, localCount);
    } else {
      let secondX = reduceMinFloat(lane, localX);
      if (firstCount % 2u == 1u && secondX < LARGE) {
        return vec3<f32>(0.5 * (firstX + secondX), lineY, 1.0);
      }
    }
  }
  return vec3<f32>(0.0);
}

// Same result as searchWindow: every lane scores cells lane, lane + 64, ... and the best cell
// (earliest on ties) replaces bestIn only by a strictly larger distance.
fn searchWindowCooperative(
  lane: u32,
  center: vec2<f32>,
  halfSize: f32,
  gridSize: u32,
  ringStart: u32,
  ringEnd: u32,
  origin: vec2<f32>,
  bestIn: vec3<f32>
) -> vec3<f32> {
  let cell = 2.0 * halfSize / f32(gridSize);
  var laneDistance = -LARGE;
  var laneCell = NO_CELL;
  for (var cellIndex = lane; cellIndex < gridSize * gridSize; cellIndex += WORKGROUP_SIZE) {
    let distance = getSignedDistance(getGridPoint(center, halfSize, cell, gridSize, cellIndex), ringStart, ringEnd, origin);
    if (distance > laneDistance) {
      laneDistance = distance;
      laneCell = cellIndex;
    }
  }
  let winner = reduceArgMax(lane, laneDistance, laneCell);
  if (winner.cell != NO_CELL && winner.distance > bestIn.z) {
    return vec3<f32>(getGridPoint(center, halfSize, cell, gridSize, winner.cell), winner.distance);
  }
  return bestIn;
}
`,F=_(T,`refinementRounds`),I=y({parameters:T,caption:`Label anchors at the widest part of each polygon.`,buildCache:5,createInputs:({seed:e,world:t})=>{let n=b(h(e),t,{irregularity:.2,bend:.6});return{seed:e,world:t,set:n,index:m(n.centers),pointGuard:C(),distanceGuard:C()}},build(e,t,n){let r=x(e,t.set),i=e.allocate(`points`,`float32x2`,t.set.count),a=e.allocate(`distances`,`float32`,t.set.count);return e.graph.add(new M({positions:r.positions.view,featureOffsets:r.featureOffsets.view,polygonOffsets:r.polygonOffsets.view,ringOffsets:r.ringOffsets.view,initialGridSize:n.initialGridSize,refinementRounds:n.refinementRounds,output:{points:i.view,publishedCenterClearance:a.view}})),{outputs:{...r,points:i,distances:a},update:e=>S(r,b(h(t.seed),t.world,{irregularity:.2,bend:e.bend}))}},rebuildOn:[`initialGridSize`,`refinementRounds`],interaction:{kind:`time`,hint:`refine the search`,rest:[g(F,F.default),.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=v(F,e.unitX),o=t.index.nearest(e.x,e.y),s=`${r.initialGridSize}/${r.refinementRounds}`,c=w(t.pointGuard,s,i(n.points)),l=w(t.distanceGuard,s,i(n.distances)),u=c&&l&&o>=0;return{settle:{refinementRounds:a},glyphs:u?[{shape:`ring`,at:[c[o*2],c[o*2+1]],radius:l[o]},{shape:`dot`,at:[c[o*2],c[o*2+1]]}]:[],readout:a===r.refinementRounds?`refinementRounds ${a} · distance ${u?l[o].toFixed(3):`...`}`:`refinementRounds ${r.refinementRounds} -> ${a}`}}},draw:({inputs:e,outputs:t,theme:n})=>[{layer:`polygons`,positions:t.fillVertices,indices:t.fillIndices,owners:t.fillOwners,values:t.distances,triangleCount:e.set.fillTriangleCount,range:[0,.1]},{layer:`lines`,context:!0,segments:t.outline,count:e.set.outlineCount},{layer:`dots`,positions:t.points,radius:5,color:[...n.ink,1]}]});export{I as default};