import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n,t as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,_ as a,j as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as c,n as l}from"./pair-histogram-BBoOYX8Q.js";import{a as u,c as d,i as f,l as p,t as m,u as h}from"./pair-statistics-grid-CQCoViRy.js";import{n as g}from"./pair-statistics-parameters-DcwX4ITx.js";import{b as _}from"./spatial-context-DmS4L1rK.js";import{n as v}from"./study-window-BV5H7ru0.js";import{n as y}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as b}from"./exact-geometry-wgsl-CRlROAfp.js";import{a as x,n as S,o as C}from"./study-window-wgsl-b-lhXA3-.js";import{n as w}from"./define-run-CmSjKmXo.js";import{a as T,c as E,d as D,f as O,i as k,l as A,o as j,s as M,t as N}from"./distance-probe-BWvFM22x.js";import{c as P,v as F}from"./helpers-Drz5mMx0.js";import{Zm as I}from"./entry-preview-BpX85BBF.js";var L={none:0,border:1,"kaplan-meier":2,hanisch:3};function R(e,t=new Float32Array(8)){if(t.length<8)throw Error(`GPURipleyDistanceFunctions target must hold 8 elements`);g(`GPURipleyDistanceFunctions`,e.bounds,e.maximumDistance);let n=e.edgeCorrection??`border`;if(!Object.prototype.hasOwnProperty.call(L,n))throw Error(`GPURipleyDistanceFunctions edgeCorrection must be 'none', 'border', 'kaplan-meier' or 'hanisch'`);return t.set([...e.bounds===`study-window`?[NaN,NaN,NaN,NaN]:e.bounds,e.maximumDistance,L[n],0,0]),t}var z=`
fn getExactHanischCellNearest(point: vec2f, excludedRow: u32, cell: u32, limit: f32) -> vec2f {
  var nearestSquared = limit;
  var found = false;
  let begin = cellOffsets[cellOffsetsOffset + cell];
  let end = cellOffsets[cellOffsetsOffset + cell + 1u];
  for (var candidate = begin; candidate < end; candidate++) {
    let base = sortedPointsOffset + candidate * 3u;
    if (sortedPoints[base + 2u] == excludedRow) { continue; }
    let delta = vec2f(bitcast<f32>(sortedPoints[base]), bitcast<f32>(sortedPoints[base + 1u])) - point;
    let squared = dot(delta, delta);
    if (squared <= nearestSquared) { nearestSquared = squared; found = true; }
  }
  return vec2f(nearestSquared, select(0.0, 1.0, found));
}

// Only distances at most the boundary distance can contribute to the Hanisch denominator.
// The returned y is 1 iff such an event exists; x is its exact nearest distance.
// Each cell is visited once: at most columns*rows <= 2^24-1 cell visits and four side
// checks per ring (<4*max(columns,rows)). Thin lattices do not rescan their interior rows.
fn getExactHanischDistance(lattice: Lattice, point: vec2f, excludedRow: u32, border: f32) -> vec2f {
  let column = getCellColumn(lattice, point.x);
  let row = getCellRow(lattice, point.y);
  var nearestSquared = border * border;
  var found = false;
  for (var ring = 0u; ring < max(lattice.columns, lattice.rows); ring++) {
    let firstColumn = column - min(column, ring);
    let lastColumn = min(column + ring, lattice.columns - 1u);
    let firstRow = row - min(row, ring);
    let lastRow = min(row + ring, lattice.rows - 1u);
    for (var side = 0u; side < 4u; side++) {
      var first = firstColumn;
      var last = lastColumn;
      var fixed = firstRow;
      if (side == 0u && row < ring) { continue; }
      if (side == 1u) {
        if (ring == 0u || row + ring >= lattice.rows) { continue; }
        fixed = row + ring;
      }
      if (side >= 2u) {
        if (ring == 0u) { continue; }
        // Vertical sides exclude the two corner rows already covered horizontally.
        first = row - min(row, ring - 1u);
        last = min(row + ring - 1u, lattice.rows - 1u);
        fixed = firstColumn;
        if (side == 2u && column < ring) { continue; }
        if (side == 3u) {
          if (column + ring >= lattice.columns) { continue; }
          fixed = column + ring;
        }
      }
      for (var along = first; along <= last; along++) {
        let cell = select(fixed * lattice.columns + along, along * lattice.columns + fixed, side >= 2u);
        let nearest = getExactHanischCellNearest(point, excludedRow, cell, nearestSquared);
        nearestSquared = nearest.x;
        found = found || nearest.y > 0.0;
      }
    }
    // Every unvisited cell lies beyond one of these four sides. No need to search farther
    // than the nearest event already found, or the censoring boundary if none was found.
    // Index assignment floors fl(fl(x-minimum)/cellWidth), not the exact real quotient.
    // Bound subtraction, division (including reciprocal compilation), plane construction and
    // final distance rounding by 32*f32-epsilon times the coordinate/extent magnitudes.
    // Subtraction costs <=epsilon*(|x|+|minimum|); quotient accuracy (2.5 ulps plus a
    // reciprocal multiply) costs <8*epsilon*columns cell widths. Reconstructing the plane
    // and subtracting the focus adds <4*epsilon*(|minimum|+columns*cellWidth+|focus|).
    // For included x, |x| <= |minimum|+columns*cellWidth. The factor 32 covers this sum,
    // including rounding the bound itself. If the magnitude sum overflows, no exit is proved.
    // This deliberately becomes loose under cancellation at a large origin; a nominal plane
    // alone is not a lower bound on coordinates assigned to the next cell (B1).
    let errorX = 0.000003814697265625 * (max(abs(lattice.minimumX), abs(point.x)) + f32(lattice.columns) * lattice.cellWidth);
    let errorY = 0.000003814697265625 * (max(abs(lattice.minimumY), abs(point.y)) + f32(lattice.rows) * lattice.cellHeight);
    var unvisitedDistance = border + lattice.cellWidth + lattice.cellHeight;
    if (firstColumn > 0u) { unvisitedDistance = min(unvisitedDistance, max(0.0, point.x - (lattice.minimumX + f32(firstColumn) * lattice.cellWidth) - errorX)); }
    if (lastColumn + 1u < lattice.columns) { unvisitedDistance = min(unvisitedDistance, max(0.0, lattice.minimumX + f32(lastColumn + 1u) * lattice.cellWidth - point.x - errorX)); }
    if (firstRow > 0u) { unvisitedDistance = min(unvisitedDistance, max(0.0, point.y - (lattice.minimumY + f32(firstRow) * lattice.cellHeight) - errorY)); }
    if (lastRow + 1u < lattice.rows) { unvisitedDistance = min(unvisitedDistance, max(0.0, lattice.minimumY + f32(lastRow + 1u) * lattice.cellHeight - point.y - errorY)); }
    // A zero/overflowed uncertainty bound cannot establish an early exit.
    if (unvisitedDistance > 0.0 && unvisitedDistance * unvisitedDistance > nearestSquared * 1.000001) { break; }
  }
  return vec2f(sqrt(nearestSquared), select(0.0, 1.0, found));
}`,B=`GPURipleyDistanceFunctions`,V=256,H=2**24,U=8,W=64,G=class{id;props;spatialContext;studyWindow;constructor(t){this.id=t.id??`ripley-distance-functions`,this.props=t;let n=this.id;this.spatialContext=_(n,t.spatialContext),this.studyWindow=v(n,t.studyWindow,this.spatialContext),e(n,t.hanischSearch===void 0||t.hanischSearch===`capped`||t.hanischSearch===`exact`,`hanischSearch must be 'capped' or 'exact'`),e(n,t.hanischSearch!==`exact`||this.studyWindow===`rectangle`,`hanischSearch 'exact' requires studyWindow 'rectangle'`),p(n,{...t,parameterLength:8});let{radiusCount:r,referenceGrid:i,output:l}=t;a(n,`radiusCount`,r,1,V),c(n,r,U),e(n,i.length===2&&Number.isInteger(i[0])&&Number.isInteger(i[1])&&i[0]>=1&&i[1]>=1&&i[0]*i[1]<=H,`referenceGrid must be two positive integers with a product of at most ${H}`),e(n,!!(l.g||l.f||l.j),`output needs at least one of g, f or j`);for(let[t,i]of[[`output.g`,l.g],[`output.f`,l.f],[`output.j`,l.j],[`output.radii`,l.radii]])i&&(o(i,[`float32`],`${n} ${t}`),e(n,i.length>=r,`${t} length ${i.length} must be at least radiusCount (${r})`));s(n,[l.g,l.f,l.j,l.radii],[t.positions,t.parameters,t.mask])}getCommandNodes(e){let{id:a,props:o}=this,{positions:s,parameters:c,gridSize:p,radiusCount:g,referenceGrid:_,output:v}=o;h(a,e.device,s.length),i(a,e,[s,c,o.mask,v.g,v.f,v.j,v.radii]);let w=this.studyWindow===`rectangle`?void 0:this.studyWindow.getViews(e);w&&i(a,e,[w.edges,w.summary,w.slabs.params,w.slabs.slabOffsets,w.slabs.slabEntries,w.sampleCells,w.sampleCellCount,w.packed]);let T=w?d(e,{id:a,operation:B,parameters:c,parameterLength:c.length,window:w}):void 0,E=T?.parameters??c,D=w?C(w):void 0,O=D?`${y}
${b}
${x(D)}`:``,k=_[0]*_[1],A=f(e,{id:a,operation:B,positions:s,parameters:E,gridSize:p,mask:o.mask,studyWindow:w}),j=[...T?.nodes??[],...A.nodes],M=`
const RADIUS_COUNT: u32 = ${g}u;
const PI: f32 = 3.14159265358979;
`,N=w?t(e,`${a}-hanisch-counts`,`uint32`,4*g+1):void 0,P=w?[S(w),{name:`erosionCounts`,view:N,type:`u32`,access:`read`}]:[];if(w){let i=t(e,`${a}-hanisch-histogram`,`uint32`,4*g+1);j.push(r(e,{id:`${a}-hanisch-clear`,operation:B,view:i,type:`u32`,value:`0u`}),n(e,{id:`${a}-hanisch-reference`,operation:B,variant:`hanisch-reference`,bindings:[S(w),{name:`parameters`,view:E,type:`f32`,access:`read`},{name:`borderHistogram`,view:i,type:`atomic<u32>`,access:`read_write`}],invocationCount:k,declarations:`${u(p)}${O}`,body:`let lattice = readLattice();
  if (!lattice.valid || u32(parameters[parametersOffset + 5u] + 0.5) != 3u) { return; }
  let point = vec2f(lattice.minimumX, lattice.minimumY) +
    (vec2f(f32(index % ${_[0]}u), f32(index / ${_[0]}u)) + vec2f(0.5)) *
    vec2f(lattice.maximumX - lattice.minimumX, lattice.maximumY - lattice.minimumY) /
    vec2f(${_[0]}.0, ${_[1]}.0);
  if (isInsideStudyWindow(point)) {
    let distance = min(getStudyWindowBoundaryDistance(point, lattice.maximumDistance), lattice.maximumDistance);
    let slot = min(u32(floor(distance / lattice.maximumDistance * ${4*g}.0)), ${4*g}u);
    atomicAdd(&borderHistogram[borderHistogramOffset + slot], 1u);
  }`}),n(e,{id:`${a}-hanisch-suffix`,operation:B,variant:`hanisch-suffix`,bindings:[{name:`borderHistogram`,view:i,type:`u32`,access:`read`},{name:`erosionCounts`,view:N,type:`u32`,access:`read_write`}],invocationCount:4*g+1,body:`var total = 0u;
  for (var slot = index; slot <= ${4*g}u; slot++) { total += borderHistogram[borderHistogramOffset + slot]; }
  erosionCounts[erosionCountsOffset + index] = total;`}))}let F=o.hanischSearch===`exact`,I=`${M}${O}
${F?z:``}
const HANISCH_SCALE: f32 = 16384.0;
const HANISCH_CAP: f32 = 1024.0;

// Fixed-point Hanisch weight |W| / |W eroded by distance| of one observation; at most 2^24.
fn getHanischAmount(lattice: Lattice, distance: f32) -> u32 {
  ${w?`let scaled = clamp(distance / lattice.maximumDistance * ${4*g}.0, 0.0, ${4*g}.0);
  let lower = u32(floor(scaled));
  let upper = min(lower + 1u, ${4*g}u);
  let remaining = mix(f32(erosionCounts[erosionCountsOffset + lower]), f32(erosionCounts[erosionCountsOffset + upper]), scaled - f32(lower));
  let total = f32(erosionCounts[erosionCountsOffset]);
  // A cancels in |W| / (A * remaining / total).
  let ratio = select(HANISCH_CAP, min(total / remaining, HANISCH_CAP), remaining > 0.0);`:`let width = lattice.maximumX - lattice.minimumX;
  let height = lattice.maximumY - lattice.minimumY;
  let eroded = max(width - 2.0 * distance, 0.0) * max(height - 2.0 * distance, 0.0);
  let ratio = select(HANISCH_CAP, min(width * height / eroded, HANISCH_CAP), eroded > 0.0);`}
  return u32(ratio * HANISCH_SCALE + 0.5);
}

// Slot of a censoring distance; slots at or above RADIUS_COUNT lie beyond every radius.
fn getCensorSlot(distance: f32, step: f32) -> u32 {
  return min(u32(max(ceil(distance / step) - 1.0, 0.0)), RADIUS_COUNT);
}
`,L=l(e,{id:`${a}-g`,operation:B,positions:s,parameters:E,gridSize:p,sortedRows:A.sortedRows,cellOffsets:A.cellOffsets,slotCount:g,channelCount:U,pairOrder:`ordered`,extraBindings:P,declarations:I,focusPrologue:`var nearestDistance = lattice.maximumDistance;
    var hasNeighbor = false;
    let borderDistance = ${w?`min(getStudyWindowBoundaryDistance(vec2f(x, y), lattice.maximumDistance), lattice.maximumDistance)`:`min(min(x - lattice.minimumX, lattice.maximumX - x), min(y - lattice.minimumY, lattice.maximumY - y))`};
    let borderCount = min(u32(floor(borderDistance / lattice.maximumDistance * f32(RADIUS_COUNT))), RADIUS_COUNT);`,pairAction:`if (!hasNeighbor || pairDistance < nearestDistance) {
              nearestDistance = pairDistance;
            }
            hasNeighbor = true;`,focusEpilogue:`accumulate(borderCount, 3u, 1u);
    var annulus = 0u;
    if (hasNeighbor) {
      let scaled = nearestDistance / lattice.maximumDistance * f32(RADIUS_COUNT);
      annulus = min(u32(max(ceil(scaled) - 1.0, 0.0)), RADIUS_COUNT - 1u);
      accumulate(annulus, 0u, 1u);
      if (annulus < borderCount) {
        accumulate(annulus, 1u, 1u);
        accumulate(borderCount, 2u, 1u);
      }
    }
    // Kaplan-Meier and Hanisch: observed when the neighbor is no farther than the border.
    if (hasNeighbor && nearestDistance <= borderDistance) {
      accumulate(annulus, 4u, 1u);
      accumulate(annulus, 6u, getHanischAmount(lattice, nearestDistance));
    } else {
      accumulate(getCensorSlot(borderDistance, lattice.maximumDistance / f32(RADIUS_COUNT)), 5u, 1u);
      if (!hasNeighbor && borderDistance >= lattice.maximumDistance) {
        ${F?`if (u32(parameters[parametersOffset + 5u] + 0.5) == 3u) {
          let tail = getExactHanischDistance(lattice, vec2f(x, y), focus, borderDistance);
          if (tail.y > 0.0) { accumulate(0u, 7u, getHanischAmount(lattice, tail.x)); }
        }`:`accumulate(0u, 7u, getHanischAmount(lattice, lattice.maximumDistance));`}
      }
    }`});j.push(...L.nodes);let R=t(e,`${a}-f-accumulators`,`uint32`,(g+1)*U*2);j.push(r(e,{id:`${a}-f-clear`,operation:B,view:R,type:`u32`,value:`0u`}),n(e,{id:`${a}-f-reference`,operation:B,variant:`f-reference`,bindings:[...P,{name:`parameters`,view:E,type:`f32`,access:`read`},{name:`sortedPoints`,view:L.sortedPoints,type:`u32`,access:`read`},{name:`cellOffsets`,view:A.cellOffsets,type:`u32`,access:`read`},{name:`referenceAccumulators`,view:R,type:`atomic<u32>`,access:`read_write`}],invocationCount:k,workgroupSize:W,guardIndex:!1,declarations:`${u(p)}
${I}
const REFERENCE_COLUMNS: u32 = ${_[0]}u;
const REFERENCE_ROWS: u32 = ${_[1]}u;
const CHANNELS: u32 = ${U}u;

const ACCUMULATOR_COUNT: u32 = ${(g+1)*U}u;
var<workgroup> localReferences: array<atomic<u32>, ${(g+1)*U}>;

// Workgroup partial sums (they fit 32 bits, see REFERENCE_WORKGROUP_SIZE).
fn addReference(slot: u32, channel: u32, amount: u32) {
  atomicAdd(&localReferences[slot * CHANNELS + channel], amount);
}`,body:`for (var word = localInvocationIndex; word < ACCUMULATOR_COUNT; word += ${W}u) {
    atomicStore(&localReferences[word], 0u);
  }
  workgroupBarrier();
  let lattice = readLattice();
  if (index < INVOCATION_COUNT && lattice.valid) {
    let referenceColumn = index % REFERENCE_COLUMNS;
    let referenceRow = index / REFERENCE_COLUMNS;
    let x = lattice.minimumX + (f32(referenceColumn) + 0.5) * (lattice.maximumX - lattice.minimumX) / f32(REFERENCE_COLUMNS);
    let y = lattice.minimumY + (f32(referenceRow) + 0.5) * (lattice.maximumY - lattice.minimumY) / f32(REFERENCE_ROWS);
    ${w?`if (isInsideStudyWindow(vec2f(x, y))) {
    `:``}let borderDistance = ${w?`min(getStudyWindowBoundaryDistance(vec2f(x, y), lattice.maximumDistance), lattice.maximumDistance)`:`min(min(x - lattice.minimumX, lattice.maximumX - x), min(y - lattice.minimumY, lattice.maximumY - y))`};
    let borderCount = min(u32(floor(borderDistance / lattice.maximumDistance * f32(RADIUS_COUNT))), RADIUS_COUNT);
    var nearestSquared = lattice.radiusSquared;
    var hasEvent = false;
    let column = getCellColumn(lattice, x);
    let row = getCellRow(lattice, y);
    let firstColumn = max(column, 1u) - 1u;
    let lastColumn = min(column + 1u, lattice.columns - 1u);
    let firstRow = max(row, 1u) - 1u;
    let lastRow = min(row + 1u, lattice.rows - 1u);
    for (var cellRow = firstRow; cellRow <= lastRow; cellRow++) {
      let rowBase = cellRow * lattice.columns;
      let begin = cellOffsets[cellOffsetsOffset + rowBase + firstColumn];
      let end = cellOffsets[cellOffsetsOffset + rowBase + lastColumn + 1u];
      for (var candidateSlot = begin; candidateSlot < end; candidateSlot++) {
        let deltaX = bitcast<f32>(sortedPoints[sortedPointsOffset + candidateSlot * 3u]) - x;
        let deltaY = bitcast<f32>(sortedPoints[sortedPointsOffset + candidateSlot * 3u + 1u]) - y;
        let distanceSquared = deltaX * deltaX + deltaY * deltaY;
        if (distanceSquared <= lattice.radiusSquared && (!hasEvent || distanceSquared < nearestSquared)) {
          nearestSquared = distanceSquared;
          hasEvent = true;
        }
      }
    }
    addReference(borderCount, 3u, 1u);
    let nearestDistance = sqrt(nearestSquared);
    var annulus = 0u;
    if (hasEvent) {
      let scaled = nearestDistance / lattice.maximumDistance * f32(RADIUS_COUNT);
      annulus = min(u32(max(ceil(scaled) - 1.0, 0.0)), RADIUS_COUNT - 1u);
      addReference(annulus, 0u, 1u);
      if (annulus < borderCount) {
        addReference(annulus, 1u, 1u);
        addReference(borderCount, 2u, 1u);
      }
    }
    if (hasEvent && nearestDistance <= borderDistance) {
      addReference(annulus, 4u, 1u);
      addReference(annulus, 6u, getHanischAmount(lattice, nearestDistance));
    } else {
      addReference(getCensorSlot(borderDistance, lattice.maximumDistance / f32(RADIUS_COUNT)), 5u, 1u);
      if (!hasEvent && borderDistance >= lattice.maximumDistance) {
        ${F?`if (u32(parameters[parametersOffset + 5u] + 0.5) == 3u) {
          let tail = getExactHanischDistance(lattice, vec2f(x, y), 0xffffffffu, borderDistance);
          if (tail.y > 0.0) { addReference(0u, 7u, getHanischAmount(lattice, tail.x)); }
        }`:`addReference(0u, 7u, getHanischAmount(lattice, lattice.maximumDistance));`}
      }
    }
${w?`  }
`:``}  }
  workgroupBarrier();
  // One global 64-bit add per nonzero accumulator and workgroup: exact, so order-independent.
  for (var word = localInvocationIndex; word < ACCUMULATOR_COUNT; word += ${W}u) {
    let amount = atomicLoad(&localReferences[word]);
    if (amount != 0u) {
      let globalWord = referenceAccumulatorsOffset + word * 2u;
      let previous = atomicAdd(&referenceAccumulators[globalWord], amount);
      if (previous > 0xffffffffu - amount) {
        atomicAdd(&referenceAccumulators[globalWord + 1u], 1u);
      }
    }
  }`}));let V=[{name:`accumulators`,view:L.accumulators,type:`u32`,access:`read`},{name:`referenceAccumulators`,view:R,type:`u32`,access:`read`},{name:`cellOffsets`,view:A.cellOffsets,type:`u32`,access:`read`},{name:`parameters`,view:E,type:`f32`,access:`read`}];for(let[e,t]of[[`g`,v.g],[`f`,v.f],[`j`,v.j],[`radii`,v.radii]])t&&V.push({name:e,view:t,type:`f32`,access:`read_write`});return j.push(n(e,{id:`${a}-finish`,operation:B,variant:`finish`,bindings:V,invocationCount:g,declarations:`${m}
${M}
const CELL_COUNT: u32 = ${p[0]*p[1]}u;
${w?``:`const REFERENCE_COUNT: f32 = ${k}.0;`}
const CHANNELS: u32 = ${U}u;

// Event counts stay below 2^24, so the low word of each 64-bit accumulator is exact.
fn readEvents(slot: u32, channel: u32) -> u32 {
  return accumulators[accumulatorsOffset + (slot * CHANNELS + channel) * 2u];
}

fn readReferences(slot: u32, channel: u32) -> u32 {
  return referenceAccumulators[referenceAccumulatorsOffset + (slot * CHANNELS + channel) * 2u];
}

// Full 64-bit sum as f32, for the fixed-point Hanisch weights.
fn readWeight(reference: bool, slot: u32, channel: u32) -> f32 {
  let word = (slot * CHANNELS + channel) * 2u;
  if (reference) {
    return f32(referenceAccumulators[referenceAccumulatorsOffset + word + 1u]) * 4294967296.0 +
      f32(referenceAccumulators[referenceAccumulatorsOffset + word]);
  }
  return f32(accumulators[accumulatorsOffset + word + 1u]) * 4294967296.0 +
    f32(accumulators[accumulatorsOffset + word]);
}

fn readObserved(reference: bool, slot: u32, channel: u32) -> f32 {
  return select(f32(readEvents(slot, channel)), f32(readReferences(slot, channel)), reference);
}

// Return CDF and survival together. Preserve exact empty/full probabilities even on devices
// whose floating-point division uses an approximate reciprocal. J needs the surviving mass,
// not a subtraction from an already rounded CDF.
fn getDistribution(observed: f32, remaining: f32, slot: u32) -> vec2f {
  let total = observed + remaining;
  if (!(total > 0.0)) { return vec2f(getQuietNaN(slot)); }
  if (observed == 0.0) { return vec2f(0.0, 1.0); }
  if (remaining == 0.0) { return vec2f(1.0, 0.0); }
  return vec2f(observed / total, remaining / total);
}

// Kaplan-Meier estimate of the distribution function at radius slot last, with hazards
// binned on the radius grid (events before censoring within a slot), as spatstat does.
fn getKaplanMeier(reference: bool, total: f32, last: u32) -> vec2f {
  var survival = 1.0;
  var atRisk = total;
  for (var slot = 0u; slot <= last; slot++) {
    let observed = readObserved(reference, slot, 4u);
    if (atRisk >= 1.0 && observed > 0.0) {
      survival = survival * getDistribution(observed, atRisk - observed, last).y;
    }
    atRisk = atRisk - observed - readObserved(reference, slot, 5u);
  }
  return vec2f(1.0 - survival, survival);
}

// Hanisch estimate: weighted observed fraction up to last over the total observed weight.
fn getHanisch(reference: bool, last: u32) -> vec2f {
  var observed = 0.0;
  var remaining = readWeight(reference, 0u, 7u);
  for (var slot = 0u; slot < RADIUS_COUNT; slot++) {
    let weight = readWeight(reference, slot, 6u);
    if (slot <= last) {
      observed = observed + weight;
    } else {
      remaining = remaining + weight;
    }
  }
  return getDistribution(observed, remaining, last);
}

fn getEventPrefix(channel: u32, last: u32) -> u32 {
  var sum = 0u;
  for (var slot = 0u; slot <= last; slot++) {
    sum += readEvents(slot, channel);
  }
  return sum;
}

fn getReferencePrefix(channel: u32, last: u32) -> u32 {
  var sum = 0u;
  for (var slot = 0u; slot <= last; slot++) {
    sum += readReferences(slot, channel);
  }
  return sum;
}`,body:`${w?`let REFERENCE_COUNT = f32(getReferencePrefix(3u, RADIUS_COUNT));
  `:``}let nan = getQuietNaN(index);
  let n = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
  let mode = u32(parameters[parametersOffset + 5u] + 0.5);
  let border = mode == 1u;
  let maximumDistance = parameters[parametersOffset + 4u];
  let valid = isFiniteValue(parameters[parametersOffset]) && isFiniteValue(maximumDistance) && maximumDistance > 0.0;
  var gDistribution = vec2f(nan);
  var fDistribution = vec2f(nan);
  if (valid && n >= 2.0) {
    if (border) {
      let denominator = n - f32(getEventPrefix(3u, index));
      if (denominator >= 1.0) {
        let observed = f32(getEventPrefix(1u, index) - getEventPrefix(2u, index));
        gDistribution = getDistribution(observed, denominator - observed, index);
      }
    } else {
      let observed = f32(getEventPrefix(0u, index));
      gDistribution = getDistribution(observed, n - observed, index);
    }
    if (mode == 2u) {
      gDistribution = getKaplanMeier(false, n, index);
    } else if (mode == 3u) {
      gDistribution = getHanisch(false, index);
    }
  }
  if (valid && n >= 1.0${w?` && REFERENCE_COUNT > 0.0`:``}) {
    if (border) {
      let denominator = REFERENCE_COUNT - f32(getReferencePrefix(3u, index));
      if (denominator >= 1.0) {
        let observed = f32(getReferencePrefix(1u, index) - getReferencePrefix(2u, index));
        fDistribution = getDistribution(observed, denominator - observed, index);
      }
    } else {
      let observed = f32(getReferencePrefix(0u, index));
      fDistribution = getDistribution(observed, REFERENCE_COUNT - observed, index);
    }
    if (mode == 2u) {
      fDistribution = getKaplanMeier(true, REFERENCE_COUNT, index);
    } else if (mode == 3u) {
      fDistribution = getHanisch(true, index);
    }
  }
  ${v.g?`g[gOffset + index] = gDistribution.x;`:``}
  ${v.f?`f[fOffset + index] = fDistribution.x;`:``}
  ${v.j?`j[jOffset + index] = nan;
  if (isFiniteValue(gDistribution.y) && isFiniteValue(fDistribution.y) && fDistribution.y > 0.0) {
    j[jOffset + index] = gDistribution.y / fDistribution.y;
  }`:``}
  ${v.radii?`radii[radiiOffset + index] = maximumDistance * f32(index + 1u) / f32(RADIUS_COUNT);`:``}`})),j}},K=500,q=N,J=O(K,6),Y=.3,X=[`none`,`border`,`kaplan-meier`,`hanisch`],Z=w({parameters:I,caption:`G (cyan), F (orange) and J (white) against distance; the faint rules are the random-pattern G = F curve and J = 1.`,createInputs:({random:e,world:t})=>({source:P(e,K),windowWidth:t.width*.5,world:t,nearest:{share:-1,distances:new Float32Array(K)}}),build(e,t,n){let r=e.allocate(`positions`,`float32x2`,K),i=e.allocate(`parameters`,`float32`,8),a=e.allocate(`g`,`float32`,n.radiusCount),o=e.allocate(`f`,`float32`,n.radiusCount),s=e.allocate(`j`,`float32`,n.radiusCount);e.graph.add(new G({positions:r.view,parameters:i.view,gridSize:[32,32],referenceGrid:[32,32],radiusCount:n.radiusCount,output:{g:a.view,f:o.view,j:s.view}}));let c=e.allocate(`highlight`,`float32x2`,300),l=e.allocate(`references`,`float32`,n.radiusCount);return{outputs:{positions:r,g:a,f:o,j:s,highlight:c,references:l,jReference:e.upload(`j-reference`,`float32x4`,k(q,t.world,[0,2],[1]))},update:e=>{let a=K/t.windowWidth;l.write(Float32Array.from({length:n.radiusCount},(t,r)=>{let i=e.maximumDistance*(r+1)/n.radiusCount;return 1-Math.exp(-a*Math.PI*i*i)})),r.write(F(t.source,t.windowWidth,1,e.clustering)),i.write(R({bounds:[0,0,t.windowWidth,1],maximumDistance:e.maximumDistance,edgeCorrection:X[e.edgeCorrection]}))}}},rebuildOn:[`radiusCount`],interaction:{kind:`reach`,hint:`hover a radius`,rest:[M(Y),.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=r.radiusCount,o=A(j(e.unitX),a),s=r.maximumDistance*(o+1)/a,c=F(t.source,t.windowWidth,1,r.clustering);if(t.nearest.share!==r.clustering){t.nearest.share=r.clustering;for(let e=0;e<K;e++){let n=1/0;for(let t=0;t<K;t++)t!==e&&(n=Math.min(n,Math.hypot(c[e*2]-c[t*2],c[e*2+1]-c[t*2+1])));t.nearest.distances[e]=n}}let l=T(c,J,s,n.highlight).glyphs,u=new Float32Array(600).fill(-10),d=0;for(let e=0;e<K&&d<300;e++)t.nearest.distances[e]>s||(u.set([c[e*2],c[e*2+1]],d*2),d++);n.highlight.write(u);let f=e=>{let t=i(e)?.[o];return t===void 0?`…`:t.toFixed(2)};return{spotlight:null,focus:d,glyphs:[E(q,t.world,o,a),...l],readout:`r ${s.toFixed(2)} · G ${f(n.g)} · F ${f(n.f)} · J ${f(n.j)}`}}},draw:({outputs:e,interaction:t})=>[{layer:`dots`,context:!0,positions:e.positions,color:[.75,.8,.9,.8],radius:2.2},{layer:`dots`,positions:e.highlight,count:D(t.focus),radius:3.4,color:[1,.75,.2,1]},{layer:`chart`,kind:`line`,context:!0,values:e.references,range:[0,1],rectangle:q,radius:1.4,color:[1,1,1,.5]},{layer:`lines`,context:!0,segments:e.jReference,count:1,color:[1,1,1,.4]},{layer:`chart`,kind:`line`,values:e.g,range:[0,1],rectangle:q,radius:2.6,color:[.3,.75,1,1]},{layer:`chart`,kind:`line`,values:e.f,range:[0,1],rectangle:q,radius:2.6,color:[1,.6,.2,1]},{layer:`chart`,kind:`line`,values:e.j,range:[0,2],rectangle:q,radius:1.4,color:[1,1,1,.8]}]});export{Z as default};