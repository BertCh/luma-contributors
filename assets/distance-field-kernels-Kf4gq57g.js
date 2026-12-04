import{t as e}from"./raster-sampling-utils-CWl-arZ5.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n,t as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as i}from"./iteration-gate-nodes-BSiTEyn-.js";import{t as a}from"./raster-fractional-tile-kernel-D4_JaGbn.js";import{l as o,s}from"./raster-band-utils-CSuUYOxG.js";var c=4294967295,l=32768;function u(e,t,n=new Float32Array(8)){o(`getGPUDistanceFieldParameterValues`,n,8);let[r,i,a,c,l,u]=t.affine;if(i!==0||c!==0)throw Error(`getGPUDistanceFieldParameterValues needs an axis-aligned grid`);let d=Math.fround(Math.abs(r)),f=Math.fround(Math.abs(l));if(!(Number.isFinite(d)&&d>0&&Number.isFinite(f)&&f>0))throw Error(`getGPUDistanceFieldParameterValues cell size must be finite and positive`);let p=t.pixelInterpretation===`point`?-.5:0,[m,h]=s(`Distance field`,e.localOrigin);return n.fill(0,0,8),n[0]=a+r*p-m,n[1]=u+l*p-h,n[2]=d,n[3]=f,n[4]=1/Math.fround(r),n[5]=1/Math.fround(l),n[6]=e.maximumDistance??1/0,n}var d=`GPUDistanceField`,f=`
fn multiplyWide(left: u32, right: u32) -> vec2<u32> {
  let leftLow = left & 0xffffu;
  let leftHigh = left >> 16u;
  let rightLow = right & 0xffffu;
  let rightHigh = right >> 16u;
  let lowLow = leftLow * rightLow;
  let lowHigh = leftLow * rightHigh;
  let highLow = leftHigh * rightLow;
  let middle = (lowLow >> 16u) + (lowHigh & 0xffffu) + (highLow & 0xffffu);
  let low = (lowLow & 0xffffu) | (middle << 16u);
  let high = leftHigh * rightHigh + (lowHigh >> 16u) + (highLow >> 16u) + (middle >> 16u);
  return vec2<u32>(low, high);
}

/** Whether (candidate + ulp / 2)^2 > mantissa * 2^exponent, for a positive normal candidate. */
fn isUpperMidpointAbove(candidate: f32, mantissa: u32, exponent: i32) -> bool {
  let bits = bitcast<u32>(candidate);
  let candidateExponent = i32((bits >> 23u) & 0xffu);
  let odd = (((bits & 0x7fffffu) | 0x800000u) << 1u) | 1u;
  // Midpoint^2 = odd^2 * 2^(2 * candidateExponent - 302); compare odd^2 with mantissa * 2^shift.
  let square = multiplyWide(odd, odd);
  let shift = exponent - 2 * candidateExponent + 302;
  if (shift < 0) { return true; }
  if (shift >= 64) { return false; }
  var scaled: vec2<u32>;
  if (shift == 0) {
    scaled = vec2<u32>(mantissa, 0u);
  } else if (shift < 32) {
    scaled = vec2<u32>(mantissa << u32(shift), mantissa >> u32(32 - shift));
  } else {
    let highShift = u32(shift - 32);
    if (highShift > 0u && (mantissa >> (32u - highShift)) != 0u) { return false; }
    scaled = vec2<u32>(0u, mantissa << highShift);
  }
  return square.y > scaled.y || (square.y == scaled.y && square.x > scaled.x);
}

fn getRoundedSquareRoot(mantissa: u32, exponent: i32) -> f32 {
  if (mantissa == 0u) { return 0.0; }
  var root = sqrt(f32(mantissa) * exp2(f32(exponent)));
  for (var step = 0u; step < 8u; step++) {
    if (!isUpperMidpointAbove(root, mantissa, exponent)) {
      root = bitcast<f32>(bitcast<u32>(root) + 1u);
    } else if (isUpperMidpointAbove(bitcast<f32>(bitcast<u32>(root) - 1u), mantissa, exponent)) {
      root = bitcast<f32>(bitcast<u32>(root) - 1u);
    } else {
      break;
    }
  }
  return root;
}`,p=64;function m(e,t){return`
const GRID_WIDTH: u32 = ${e.width}u;
const GRID_HEIGHT: u32 = ${e.height}u;
const NONE: u32 = ${c}u;

fn getAbsoluteDifference(left: u32, right: u32) -> u32 {
  return select(right - left, left - right, left > right);
}
${t?`
fn isIsotropic() -> bool {
  return settings[settingsOffset + 2u] == settings[settingsOffset + 3u];
}

fn getAnisotropicKey(dx: u32, dy: u32) -> f32 {
  let groundX = settings[settingsOffset + 2u] * f32(dx);
  let groundY = settings[settingsOffset + 3u] * f32(dy);
  return groundX * groundX + groundY * groundY;
}

fn isCloser(dxA: u32, dyA: u32, idA: u32, dxB: u32, dyB: u32, idB: u32) -> bool {
  if (isIsotropic()) {
    let keyA = dxA * dxA + dyA * dyA;
    let keyB = dxB * dxB + dyB * dyB;
    if (keyA != keyB) { return keyA < keyB; }
  } else {
    let keyA = getAnisotropicKey(dxA, dyA);
    let keyB = getAnisotropicKey(dxB, dyB);
    if (keyA != keyB) { return keyA < keyB; }
  }
  return idA < idB;
}`:``}`}function h(t,r){let{id:i,grid:a}=r,o=a.width*a.height,s=[{name:`cellSeeds`,view:r.cellSeeds,type:`u32`,access:`read_write`}];r.seedMask&&s.unshift({name:`seedMask`,view:r.seedMask,type:`u32`,access:`read`});let l=[n(t,{id:`${i}-seed-clear`,operation:d,variant:`seed-clear`,bindings:s,invocationCount:o,body:r.seedMask?`cellSeeds[cellSeedsOffset + index] = seedMask[seedMaskOffset + index] - 1u;`:`cellSeeds[cellSeedsOffset + index] = ${c}u;`})],u=r.seedPositions;if(u&&u.length>0){let o=[{name:`settings`,view:r.settings,type:`f32`,access:`read`},{name:`positions`,view:u,type:`f32`,access:`read`}];r.seedIds&&o.push({name:`seedIds`,view:r.seedIds,type:`u32`,access:`read`}),r.seedCount&&o.push({name:`seedCount`,view:r.seedCount,type:`u32`,access:`read`}),o.push({name:`cellSeedBits`,view:r.cellSeeds,type:`atomic<u32>`,access:`read_write`}),l.push(n(t,{id:`${i}-seed-scatter`,operation:d,variant:`seed-scatter`,bindings:o,invocationCount:u.length,declarations:`${m(a,!1)}\n${e}`,body:`${r.seedCount?`if (index >= seedCount[seedCountOffset]) { return; }`:``}
  let seedId = ${r.seedIds?`seedIds[seedIdsOffset + index]`:`index`};
  if (seedId == NONE) { return; }
  let column = getRasterCellIndex(positions[positionsOffset + index * 2u], settings[settingsOffset], select(-settings[settingsOffset + 2u], settings[settingsOffset + 2u], settings[settingsOffset + 4u] > 0.0), settings[settingsOffset + 4u]);
  let row = getRasterCellIndex(positions[positionsOffset + index * 2u + 1u], settings[settingsOffset + 1u], select(-settings[settingsOffset + 3u], settings[settingsOffset + 3u], settings[settingsOffset + 5u] > 0.0), settings[settingsOffset + 5u]);
  // Negated comparisons also reject NaN and infinite coordinates.
  if (!(column >= 0.0 && column < f32(GRID_WIDTH) && row >= 0.0 && row < f32(GRID_HEIGHT))) { return; }
  atomicMin(&cellSeedBits[cellSeedBitsOffset + u32(row) * GRID_WIDTH + u32(column)], seedId);`}))}return l}function g(e){let t=Math.ceil(e.height/32),n=Math.ceil(e.width/32);return{columnBandCount:t,rowBandCount:n,mergeRoundCount:n>1?Math.ceil(Math.log2(n)):0}}function _(e,t){let{grid:r,scratch:i}=t,{columnBandCount:a}=g(r),o=`${m(r,!1)}
const BAND_SIZE: u32 = 32u;
const COLUMN_BAND_COUNT: u32 = ${a}u;`,s=a*r.width;return[n(e,{id:`${t.id}-column-bands`,operation:d,variant:`exact-column-bands`,bindings:[{name:`cellSeeds`,view:t.cellSeeds,type:`u32`,access:`read`},{name:`bandSeeds`,view:i.bandSeeds,type:`u32`,access:`read_write`}],invocationCount:s,declarations:o,body:`let column = index % GRID_WIDTH;
  let rowStart = (index / GRID_WIDTH) * BAND_SIZE;
  let rowEnd = min(rowStart + BAND_SIZE, GRID_HEIGHT);
  var topRow = NONE;
  var topId = NONE;
  var bottomRow = NONE;
  var bottomId = NONE;
  for (var row = rowStart; row < rowEnd; row++) {
    let seedId = cellSeeds[cellSeedsOffset + row * GRID_WIDTH + column];
    if (seedId != NONE) {
      if (topRow == NONE) {
        topRow = row;
        topId = seedId;
      }
      bottomRow = row;
      bottomId = seedId;
    }
  }
  let base = bandSeedsOffset + 4u * index;
  bandSeeds[base] = topRow;
  bandSeeds[base + 1u] = topId;
  bandSeeds[base + 2u] = bottomRow;
  bandSeeds[base + 3u] = bottomId;`}),n(e,{id:`${t.id}-column-carry`,operation:d,variant:`exact-column-carry`,bindings:[{name:`bandSeeds`,view:i.bandSeeds,type:`u32`,access:`read`},{name:`bandCarries`,view:i.bandCarries,type:`u32`,access:`read_write`}],invocationCount:r.width,workgroupSize:p,declarations:o,body:`let column = index;
  var lastRow = NONE;
  var lastId = NONE;
  for (var band = 0u; band < COLUMN_BAND_COUNT; band++) {
    let base = 4u * (band * GRID_WIDTH + column);
    bandCarries[bandCarriesOffset + base] = lastRow;
    bandCarries[bandCarriesOffset + base + 1u] = lastId;
    let bottomRow = bandSeeds[bandSeedsOffset + base + 2u];
    if (bottomRow != NONE) {
      lastRow = bottomRow;
      lastId = bandSeeds[bandSeedsOffset + base + 3u];
    }
  }
  lastRow = NONE;
  lastId = NONE;
  for (var step = 0u; step < COLUMN_BAND_COUNT; step++) {
    let base = 4u * ((COLUMN_BAND_COUNT - 1u - step) * GRID_WIDTH + column);
    bandCarries[bandCarriesOffset + base + 2u] = lastRow;
    bandCarries[bandCarriesOffset + base + 3u] = lastId;
    let topRow = bandSeeds[bandSeedsOffset + base];
    if (topRow != NONE) {
      lastRow = topRow;
      lastId = bandSeeds[bandSeedsOffset + base + 1u];
    }
  }`}),n(e,{id:`${t.id}-column-fill`,operation:d,variant:`exact-column-fill`,bindings:[{name:`cellSeeds`,view:t.cellSeeds,type:`u32`,access:`read`},{name:`bandCarries`,view:i.bandCarries,type:`u32`,access:`read`},{name:`columnRows`,view:t.columnRows,type:`u32`,access:`read_write`},{name:`columnIds`,view:t.columnIds,type:`u32`,access:`read_write`}],invocationCount:s,declarations:o,body:`let column = index % GRID_WIDTH;
  let rowStart = (index / GRID_WIDTH) * BAND_SIZE;
  let rowEnd = min(rowStart + BAND_SIZE, GRID_HEIGHT);
  let base = bandCarriesOffset + 4u * index;
  var lastRow = bandCarries[base];
  var lastId = bandCarries[base + 1u];
  for (var row = rowStart; row < rowEnd; row++) {
    let cell = row * GRID_WIDTH + column;
    let seedId = cellSeeds[cellSeedsOffset + cell];
    if (seedId != NONE) {
      lastRow = row;
      lastId = seedId;
    }
    columnRows[columnRowsOffset + cell] = lastRow;
    columnIds[columnIdsOffset + cell] = lastId;
  }
  lastRow = bandCarries[base + 2u];
  lastId = bandCarries[base + 3u];
  for (var row = rowEnd; row > rowStart; row--) {
    let cell = (row - 1u) * GRID_WIDTH + column;
    let seedId = cellSeeds[cellSeedsOffset + cell];
    if (seedId != NONE) {
      lastRow = row - 1u;
      lastId = seedId;
    }
    if (lastRow == NONE) { continue; }
    let forwardRow = columnRows[columnRowsOffset + cell];
    var useBackward = forwardRow == NONE;
    if (!useBackward) {
      let forwardDistance = row - 1u - forwardRow;
      let backwardDistance = lastRow - (row - 1u);
      useBackward = backwardDistance < forwardDistance ||
        (backwardDistance == forwardDistance && lastId < columnIds[columnIdsOffset + cell]);
    }
    if (useBackward) {
      columnRows[columnRowsOffset + cell] = lastRow;
      columnIds[columnIdsOffset + cell] = lastId;
    }
  }`})]}var v=`
/** Whether the candidate in column q beats the candidate in column v at cell x of this row. */
fn beatsAt(q: u32, qDy: u32, qId: u32, v: u32, vDy: u32, vId: u32, x: u32) -> bool {
  return isCloser(getAbsoluteDifference(x, q), qDy, qId, getAbsoluteDifference(x, v), vDy, vId);
}

fn getEntrySlot(column: u32, row: u32) -> u32 {
  return column * GRID_HEIGHT + row;
}

/**
 * Felzenszwalb-Huttenlocher insertion of the candidate in column q into the envelope whose tail is
 * 'tail': pops every tail entry q beats at its start (marking it off the envelope) and returns
 * vec2(new tail, start of q), start GRID_WIDTH when q never wins. The start is the first cell
 * after the tail's start where q wins, found by binary search with isCloser, so ties break exactly
 * on the smallest seed ID.
 */
fn insertEntry(q: u32, row: u32, tailIn: u32) -> vec2<u32> {
  let rowBase = row * GRID_WIDTH;
  let qDy = getAbsoluteDifference(columnRows[columnRowsOffset + rowBase + q], row);
  let qId = columnIds[columnIdsOffset + rowBase + q];
  var tail = tailIn;
  loop {
    if (tail == NONE) { return vec2<u32>(NONE, 0u); }
    let tailSlot = getEntrySlot(tail, row);
    let vStart = entryStarts[entryStartsOffset + tailSlot];
    let vDy = getAbsoluteDifference(columnRows[columnRowsOffset + rowBase + tail], row);
    let vId = columnIds[columnIdsOffset + rowBase + tail];
    if (beatsAt(q, qDy, qId, tail, vDy, vId, vStart)) {
      entryStarts[entryStartsOffset + tailSlot] = NONE;
      tail = entryPrevious[entryPreviousOffset + tailSlot];
      continue;
    }
    // First cell in (vStart, GRID_WIDTH) where q wins, or GRID_WIDTH when q never wins.
    var low = vStart + 1u;
    var high = GRID_WIDTH;
    while (low < high) {
      let middle = (low + high) / 2u;
      if (beatsAt(q, qDy, qId, tail, vDy, vId, middle)) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    return vec2<u32>(tail, low);
  }
}`;function y(e,t){let{grid:o,scratch:s}=t,{rowBandCount:l,mergeRoundCount:u}=g(o),f=o.width*o.height,h=l*o.height,_=`${m(o,!0)}
const BAND_SIZE: u32 = 32u;
const ROW_BAND_COUNT: u32 = ${l}u;`,y=[{name:`settings`,view:t.settings,type:`f32`,access:`read`},{name:`columnRows`,view:t.columnRows,type:`u32`,access:`read`},{name:`columnIds`,view:t.columnIds,type:`u32`,access:`read`},{name:`entryNext`,view:s.entryNext,type:`u32`,access:`read_write`},{name:`entryPrevious`,view:s.entryPrevious,type:`u32`,access:`read_write`},{name:`entryStarts`,view:s.entryStarts,type:`u32`,access:`read_write`},{name:`blockEnds`,view:s.blockEnds,type:`u32`,access:`read_write`}],b=[n(e,{id:`${t.id}-row-bands`,operation:d,variant:`exact-row-bands`,bindings:y,invocationCount:h,declarations:`${_}\n${v}`,body:`let row = index % GRID_HEIGHT;
  let band = index / GRID_HEIGHT;
  let rowBase = row * GRID_WIDTH;
  let columnStart = band * BAND_SIZE;
  let columnEnd = min(columnStart + BAND_SIZE, GRID_WIDTH);
  var head = NONE;
  var tail = NONE;
  for (var q = columnStart; q < columnEnd; q++) {
    let slot = getEntrySlot(q, row);
    entryStarts[entryStartsOffset + slot] = NONE;
    if (columnRows[columnRowsOffset + rowBase + q] == NONE) { continue; }
    let inserted = insertEntry(q, row, tail);
    tail = inserted.x;
    if (inserted.y < GRID_WIDTH) {
      entryStarts[entryStartsOffset + slot] = inserted.y;
      entryPrevious[entryPreviousOffset + slot] = tail;
      entryNext[entryNextOffset + slot] = NONE;
      if (tail == NONE) {
        head = q;
      } else {
        entryNext[entryNextOffset + getEntrySlot(tail, row)] = q;
      }
      tail = q;
    }
  }
  blockEnds[blockEndsOffset + 2u * index] = head;
  blockEnds[blockEndsOffset + 2u * index + 1u] = tail;`})];if(u>0){let n=i(e,{id:`${t.id}-row-merge-rounds`,operation:d,groupSize:u});b.push(n.writeNode);for(let r=0;r<u;r++){let i=2**r,s=Math.floor((l+i-1)/(2*i))*o.height;b.push(a(e,{id:`${t.id}-row-merge-${r}`,operation:d,bindings:[...y,{name:`mergeRound`,view:n.getSlot(r),type:`u32`,access:`read`}],invocationCount:s,rowCount:`((ROW_BAND_COUNT + (1u << mergeRound[mergeRoundOffset]) - 1u) / (2u << mergeRound[mergeRoundOffset])) * GRID_HEIGHT`,declarations:`${_}\n${v}`,body:`let blockBands = 1u << mergeRound[mergeRoundOffset];
  let row = index % GRID_HEIGHT;
  let leftBand = (index / GRID_HEIGHT) * 2u * blockBands;
  let rightBand = leftBand + blockBands;
  if (rightBand >= ROW_BAND_COUNT) { return; }
  let leftEnds = blockEndsOffset + 2u * (leftBand * GRID_HEIGHT + row);
  let rightEnds = blockEndsOffset + 2u * (rightBand * GRID_HEIGHT + row);
  let leftHead = blockEnds[leftEnds];
  let rightTail = blockEnds[rightEnds + 1u];
  var tail = blockEnds[leftEnds + 1u];
  var current = blockEnds[rightEnds];
  var mergedHead = NONE;
  var reachedLocalState = false;
  loop {
    if (current == NONE) { break; }
    let slot = getEntrySlot(current, row);
    let localPrevious = entryPrevious[entryPreviousOffset + slot];
    let localStart = entryStarts[entryStartsOffset + slot];
    let localNext = entryNext[entryNextOffset + slot];
    let inserted = insertEntry(current, row, tail);
    tail = inserted.x;
    if (inserted.y >= GRID_WIDTH) {
      entryStarts[entryStartsOffset + slot] = NONE;
      current = localNext;
      continue;
    }
    entryStarts[entryStartsOffset + slot] = inserted.y;
    entryPrevious[entryPreviousOffset + slot] = tail;
    if (tail == NONE) {
      mergedHead = current;
    } else {
      entryNext[entryNextOffset + getEntrySlot(tail, row)] = current;
    }
    if (tail == localPrevious && inserted.y == localStart) {
      reachedLocalState = true;
      break;
    }
    tail = current;
    current = localNext;
  }
  // The left head survives unless the merge popped the whole left envelope.
  if (leftHead != NONE && entryStarts[entryStartsOffset + getEntrySlot(leftHead, row)] != NONE) {
    mergedHead = leftHead;
  }
  blockEnds[leftEnds] = mergedHead;
  blockEnds[leftEnds + 1u] = select(tail, rightTail, reachedLocalState);`}))}}let x=`const GRID_WIDTH: u32 = ${o.width}u;
const GRID_HEIGHT: u32 = ${o.height}u;
const NONE: u32 = ${c}u;
const BAND_SIZE: u32 = 32u;
const ROW_BAND_COUNT: u32 = ${l}u;`;return b.push(r(e,{id:`${t.id}-row-marker-clear`,operation:d,view:s.startMarkers,type:`u32`,value:`0u`}),n(e,{id:`${t.id}-row-start-markers`,operation:d,variant:`exact-row-start-markers`,bindings:[{name:`entryStarts`,view:s.entryStarts,type:`u32`,access:`read`},{name:`startMarkers`,view:s.startMarkers,type:`u32`,access:`read_write`}],invocationCount:f,declarations:x,body:`let start = entryStarts[entryStartsOffset + index];
  if (start == NONE) { return; }
  let column = index / GRID_HEIGHT;
  let row = index % GRID_HEIGHT;
  startMarkers[startMarkersOffset + row * GRID_WIDTH + start] = column + 1u;`}),n(e,{id:`${t.id}-row-marker-bands`,operation:d,variant:`exact-row-marker-bands`,bindings:[{name:`startMarkers`,view:s.startMarkers,type:`u32`,access:`read`},{name:`bandMarkers`,view:s.bandMarkers,type:`u32`,access:`read_write`}],invocationCount:h,declarations:x,body:`let row = index % GRID_HEIGHT;
  let columnStart = (index / GRID_HEIGHT) * BAND_SIZE;
  let columnEnd = min(columnStart + BAND_SIZE, GRID_WIDTH);
  var maximum = 0u;
  for (var x = columnStart; x < columnEnd; x++) {
    maximum = max(maximum, startMarkers[startMarkersOffset + row * GRID_WIDTH + x]);
  }
  bandMarkers[bandMarkersOffset + index] = maximum;`}),n(e,{id:`${t.id}-row-marker-carry`,operation:d,variant:`exact-row-marker-carry`,bindings:[{name:`bandMarkers`,view:s.bandMarkers,type:`u32`,access:`read_write`}],invocationCount:o.height,workgroupSize:p,declarations:x,body:`var running = 0u;
  for (var band = 0u; band < ROW_BAND_COUNT; band++) {
    let slot = bandMarkersOffset + band * GRID_HEIGHT + index;
    let bandMaximum = bandMarkers[slot];
    bandMarkers[slot] = running;
    running = max(running, bandMaximum);
  }`}),n(e,{id:`${t.id}-row-color`,operation:d,variant:`exact-row-color`,bindings:[{name:`columnRows`,view:t.columnRows,type:`u32`,access:`read`},{name:`columnIds`,view:t.columnIds,type:`u32`,access:`read`},{name:`startMarkers`,view:s.startMarkers,type:`u32`,access:`read`},{name:`bandMarkers`,view:s.bandMarkers,type:`u32`,access:`read`},{name:`nearestCells`,view:t.nearestCells,type:`u32`,access:`read_write`},{name:`nearestIds`,view:t.nearestIds,type:`u32`,access:`read_write`}],invocationCount:h,declarations:x,body:`let row = index % GRID_HEIGHT;
  let rowBase = row * GRID_WIDTH;
  let columnStart = (index / GRID_HEIGHT) * BAND_SIZE;
  let columnEnd = min(columnStart + BAND_SIZE, GRID_WIDTH);
  var running = bandMarkers[bandMarkersOffset + index];
  for (var x = columnStart; x < columnEnd; x++) {
    let cell = rowBase + x;
    running = max(running, startMarkers[startMarkersOffset + cell]);
    if (running == 0u) {
      nearestCells[nearestCellsOffset + cell] = NONE;
      nearestIds[nearestIdsOffset + cell] = NONE;
      continue;
    }
    let column = running - 1u;
    nearestCells[nearestCellsOffset + cell] = columnRows[columnRowsOffset + rowBase + column] * GRID_WIDTH + column;
    nearestIds[nearestIdsOffset + cell] = columnIds[columnIdsOffset + rowBase + column];
  }`})),b}function b(e,t){let n=[],r=1;for(;r<Math.max(e.width,e.height);)r*=2;for(let e=r/2;e>=1;e/=2)n.push(e);return t===2?n.push(2,1):t===1&&n.push(1),n}function x(e,r){let{id:i,grid:a,buffers:o}=r,s=a.width*a.height,l=[n(e,{id:`${i}-jump-flood-initialize`,operation:d,variant:`jump-flood-initialize`,bindings:[{name:`cellSeeds`,view:r.cellSeeds,type:`u32`,access:`read`},{name:`targetCells`,view:o[0].cells,type:`u32`,access:`read_write`},{name:`targetIds`,view:o[0].ids,type:`u32`,access:`read_write`}],invocationCount:s,body:`let seedId = cellSeeds[cellSeedsOffset + index];
  targetCells[targetCellsOffset + index] = select(${c}u, index, seedId != ${c}u);
  targetIds[targetIdsOffset + index] = seedId;`})],u=b(a,r.refinementIterationCount);if(u.length===0)return{nodes:l,result:o[0]};let f=t(e,`${i}-jump-flood-step-words`,`uint32`,u.length*64);l.push(n(e,{id:`${i}-jump-flood-steps`,operation:d,variant:`jump-flood-steps`,bindings:[{name:`stepWords`,view:f,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const STEPS = array<u32, ${u.length}>(${u.map(e=>`${e}u`).join(`, `)});`,body:`for (var stepIndex = 0u; stepIndex < ${u.length}u; stepIndex++) {
    stepWords[stepWordsOffset + stepIndex * 64u] = STEPS[stepIndex];
  }`}));let p=o[0];for(let[t]of u.entries()){let c=p===o[0]?o[1]:o[0];l.push(n(e,{id:`${i}-jump-flood-${t}`,operation:d,variant:`jump-flood-step`,bindings:[{name:`settings`,view:r.settings,type:`f32`,access:`read`},{name:`sourceCells`,view:p.cells,type:`u32`,access:`read`},{name:`sourceIds`,view:p.ids,type:`u32`,access:`read`},{name:`targetCells`,view:c.cells,type:`u32`,access:`read_write`},{name:`targetIds`,view:c.ids,type:`u32`,access:`read_write`},{name:`jumpStep`,view:e.createDataView(f.buffer,{format:`uint32`,length:1,byteOffset:f.byteOffset+t*64*4}),type:`u32`,access:`read`}],invocationCount:s,declarations:m(a,!0),body:`let step = i32(jumpStep[jumpStepOffset]);
  let x = index % GRID_WIDTH;
  let y = index / GRID_WIDTH;
  var bestCell = sourceCells[sourceCellsOffset + index];
  var bestId = sourceIds[sourceIdsOffset + index];
  for (var offsetY = -1; offsetY <= 1; offsetY++) {
    for (var offsetX = -1; offsetX <= 1; offsetX++) {
      let neighborX = i32(x) + offsetX * step;
      let neighborY = i32(y) + offsetY * step;
      if ((offsetX == 0 && offsetY == 0) || neighborX < 0 || neighborY < 0 ||
          neighborX >= i32(GRID_WIDTH) || neighborY >= i32(GRID_HEIGHT)) { continue; }
      let neighbor = u32(neighborY) * GRID_WIDTH + u32(neighborX);
      let candidateCell = sourceCells[sourceCellsOffset + neighbor];
      if (candidateCell == NONE) { continue; }
      let candidateId = sourceIds[sourceIdsOffset + neighbor];
      let candidateDx = getAbsoluteDifference(x, candidateCell % GRID_WIDTH);
      let candidateDy = getAbsoluteDifference(y, candidateCell / GRID_WIDTH);
      if (bestCell == NONE || isCloser(
        candidateDx, candidateDy, candidateId,
        getAbsoluteDifference(x, bestCell % GRID_WIDTH), getAbsoluteDifference(y, bestCell / GRID_WIDTH), bestId
      )) {
        bestCell = candidateCell;
        bestId = candidateId;
      }
    }
  }
  targetCells[targetCellsOffset + index] = bestCell;
  targetIds[targetIdsOffset + index] = bestId;`})),p=c}return{nodes:l,result:p}}function S(e,t){let{grid:r}=t,i=[{name:`settings`,view:t.settings,type:`f32`,access:`read`},{name:`nearestCells`,view:t.nearestCells,type:`u32`,access:`read`},{name:`nearestIds`,view:t.nearestIds,type:`u32`,access:`read`},{name:`distanceBits`,view:t.distances,type:`u32`,access:`read_write`}];return t.allocation&&i.push({name:`allocation`,view:t.allocation,type:`u32`,access:`read_write`}),t.nearestCellsOutput&&i.push({name:`nearestCellsOutput`,view:t.nearestCellsOutput,type:`u32`,access:`read_write`}),t.withinDistance&&i.push({name:`withinDistance`,view:t.withinDistance,type:`u32`,access:`read_write`}),n(e,{id:`${t.id}-finalize`,operation:d,variant:`finalize`,bindings:i,invocationCount:r.width*r.height,declarations:`${m(r,!0)}
${f}`,body:`var nearestCell = nearestCells[nearestCellsOffset + index];
  var seedId = nearestIds[nearestIdsOffset + index];
  var bits = 0x7f800000u;
  if (nearestCell != NONE) {
    let dx = getAbsoluteDifference(index % GRID_WIDTH, nearestCell % GRID_WIDTH);
    let dy = getAbsoluteDifference(index / GRID_WIDTH, nearestCell / GRID_WIDTH);
    var distance: f32;
    if (isIsotropic()) {
      // Exact integer key, so the only roundings are the square root and the scale.
      distance = settings[settingsOffset + 2u] * getRoundedSquareRoot(dx * dx + dy * dy, 0);
    } else {
      let key = getAnisotropicKey(dx, dy);
      let keyBits = bitcast<u32>(key);
      let keyExponent = (keyBits >> 23u) & 0xffu;
      if (keyExponent == 0u || keyExponent == 0xffu) {
        distance = sqrt(key);
      } else {
        distance = getRoundedSquareRoot((keyBits & 0x7fffffu) | 0x800000u, i32(keyExponent) - 150);
      }
    }
    if (distance > settings[settingsOffset + 6u]) {
      nearestCell = NONE;
      seedId = NONE;
    } else {
      bits = bitcast<u32>(distance);
    }
  }
  if (nearestCell == NONE) { seedId = NONE; }
  distanceBits[distanceBitsOffset + index] = bits;
  ${t.allocation?`allocation[allocationOffset + index] = seedId;`:``}
  ${t.nearestCellsOutput?`nearestCellsOutput[nearestCellsOutputOffset + index] = nearestCell;`:``}
  ${t.withinDistance?`withinDistance[withinDistanceOffset + index] = select(0u, 1u, nearestCell != NONE);`:``}`})}export{h as a,l as c,y as i,u as l,S as n,g as o,x as r,b as s,_ as t};