import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./gpu-sort-DJW-ayr2.js";import{O as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";var a=256,o=`
var<private> populationLimitWords: array<u32, 10>;
fn preparePopulationLimit(fraction: f32) {
  let bits = bitcast<u32>(fraction);
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = select(149u, 150u - exponent, exponent != 0u);
  // Base-256 multiplication keeps every intermediate below 65536, without overflowing
  // scalar arithmetic or depending on signed right-shift behavior in host shader interpreters.
  var product: array<u32, 44>;
  for (var byte = 0u; byte < 40u; byte++) {
    let inputByte = (totals[totalsOffset + 7u + byte / 4u] / (1u << ((byte % 4u) * 8u))) & 255u;
    var carry = 0u;
    for (var digit = 0u; digit < 3u; digit++) {
      let fractionByte = (significand / (1u << (digit * 8u))) & 255u;
      let combined = product[byte + digit] + inputByte * fractionByte + carry;
      product[byte + digit] = combined & 255u;
      carry = combined / 256u;
    }
    product[byte + 3u] = carry;
  }
  let firstByte = shift / 8u;
  let offset = shift % 8u;
  for (var word = 0u; word < 10u; word++) {
    var value = 0u;
    for (var digit = 0u; digit < 4u; digit++) {
      let source = firstByte + word * 4u + digit;
      var byteValue = 0u;
      if (source < 44u) { byteValue = product[source] / (1u << offset); }
      if (offset != 0u && source + 1u < 44u) { byteValue = byteValue | ((product[source + 1u] << (8u - offset)) & 255u); }
      value = value | (byteValue << (digit * 8u));
    }
    populationLimitWords[word] = value;
  }
}
fn isBoundaryPopulationEligible() -> bool {
  for (var reverse = 0u; reverse < 10u; reverse++) {
    let word = 9u - reverse;
    if (boundaryPopulationWords[word] != populationLimitWords[word]) {
      return boundaryPopulationWords[word] < populationLimitWords[word];
    }
  }
  return true;
}`,s=`
// Exact positive-f32 accumulation in units of 2^-149. Ten words cover a sum of
// up to 2^24 finite f32 inputs; round once, so traversal order cannot alter admission.
var<private> boundaryPopulationWords: array<u32, 10>;
fn resetBoundaryPopulation() {
  for (var word = 0u; word < 10u; word++) { boundaryPopulationWords[word] = 0u; }
}
fn addBoundaryPopulationWord(word: u32, value: u32) {
  var destination = word;
  var carry = value;
  while (destination < 10u && carry != 0u) {
    let previous = boundaryPopulationWords[destination];
    let next = previous + carry;
    boundaryPopulationWords[destination] = next;
    carry = select(0u, 1u, next < previous);
    destination++;
  }
}
fn addBoundaryPopulationBits(bits: u32) {
    let exponent = (bits >> 23u) & 255u;
    if ((bits & 0x80000000u) != 0u || exponent == 255u) { return; }
    let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
    let shift = select(0u, exponent - 1u, exponent != 0u);
    let word = shift / 32u;
    let offset = shift % 32u;
    addBoundaryPopulationWord(word, significand << offset);
    if (offset != 0u) { addBoundaryPopulationWord(word + 1u, significand >> (32u - offset)); }
}
fn readBoundaryPopulation() -> f32 {
  var highestWord = 9u;
  loop {
    if (boundaryPopulationWords[highestWord] != 0u) { break; }
    if (highestWord == 0u) { return 0.0; }
    highestWord--;
  }
  var highestBit = 31u;
  while ((boundaryPopulationWords[highestWord] >> highestBit) == 0u) { highestBit--; }
  let highest = highestWord * 32u + highestBit;
  if (highest < 23u) { return bitcast<f32>(boundaryPopulationWords[0]); }
  let shift = highest - 23u;
  let word = shift / 32u;
  let offset = shift % 32u;
  // offset is in [0,31], so this unsigned power-of-two divisor is never zero.
  var significand = boundaryPopulationWords[word] / (1u << offset);
  if (offset != 0u && word < 9u) { significand = significand | (boundaryPopulationWords[word + 1u] << (32u - offset)); }
  if (shift != 0u) {
    let roundWord = (shift - 1u) / 32u;
    let roundOffset = (shift - 1u) % 32u;
    let roundBit = (boundaryPopulationWords[roundWord] >> roundOffset) & 1u;
    var sticky = false;
    for (var lower = 0u; lower < roundWord; lower++) { sticky = sticky || boundaryPopulationWords[lower] != 0u; }
    if (roundOffset != 0u) { sticky = sticky || (boundaryPopulationWords[roundWord] & ((1u << roundOffset) - 1u)) != 0u; }
    if (roundBit != 0u && (sticky || (significand & 1u) != 0u)) { significand++; }
  }
  var exponent = highest - 22u;
  if (significand == 0x1000000u) { significand = significand >> 1u; exponent++; }
  if (exponent >= 255u) { var infinityBits = 0x7f800000u; return bitcast<f32>(infinityBits); }
  return bitcast<f32>((exponent << 23u) | (significand & 0x7fffffu));
}`;function c(e){return e?`fn getZonePopulation(zone: u32) -> ${e.integer?`u32`:`f32`} {
  var total = ${e.integer?`0u`:`0.0`};
  for (var bucket = 0u; bucket < ${e.buckets}u; bucket++) {
    total += population[populationOffset + zone * ${e.buckets}u + bucket];
  }
  return total;
}${e.integer?``:`
${s}
fn addZoneBoundaryPopulation(zone: u32) {
  for (var bucket = 0u; bucket < ${e.buckets}u; bucket++) {
    addBoundaryPopulationBits(bitcast<u32>(population[populationOffset + zone * ${e.buckets}u + bucket]));
  }
}`}`:``}function l(e,t){let{positions:n,neighbors:r,distances:o,sortKeys:s,sortZones:l,zones:u,listLength:d,separationWGSL:f}=t,p=t.boundaryPopulation;return i(e,{id:t.id,operation:t.operation,variant:`nearest`,bindings:[{name:`positions`,view:n,type:`f32`,access:`read`},{name:`neighbors`,view:r,type:`u32`,access:`read_write`},{name:`distances`,view:o,type:`u32`,access:`read_write`},{name:`sortKeys`,view:s,type:`u32`,access:`read_write`},{name:`sortZones`,view:l,type:`u32`,access:`read_write`},...p?[{name:`population`,view:p.view,type:p.integer?`u32`:`f32`,access:`read`}]:[]],invocationCount:u,declarations:`${f}
${c(p)}
const ZONES: u32 = ${u}u;
const LIST: u32 = ${d}u;
const RADIX_BINS: u32 = ${a}u;
// Separation keys are non-negative f32, so their bits order as u32 keys.
fn getZoneSeparationKey(zone: u32, centerX: f32, centerY: f32) -> u32 {
  let zoneX = positions[positionsOffset + zone * 2u];
  let zoneY = positions[positionsOffset + zone * 2u + 1u];
  return bitcast<u32>(getSeparationKey(vec2f(zoneX, zoneY), vec2f(centerX, centerY)));
}`,body:`var histogram: array<u32, RADIX_BINS>;
  let centerX = positions[positionsOffset + index * 2u];
  let centerY = positions[positionsOffset + index * 2u + 1u];
  let row = index * LIST;
  var threshold = 0xffffffffu;
  var equalCount = LIST;
  if (LIST < ZONES) {
    var prefix = 0u;
    var prefixMask = 0u;
    var rank = LIST - 1u;
    for (var level = 0u; level < 4u; level++) {
      let shift = 24u - 8u * level;
      for (var bin = 0u; bin < RADIX_BINS; bin++) {
        histogram[bin] = 0u;
      }
      for (var zone = 0u; zone < ZONES; zone++) {
        let key = getZoneSeparationKey(zone, centerX, centerY);
        if ((key & prefixMask) == prefix) {
          let bin = (key >> shift) & 255u;
          histogram[bin] = histogram[bin] + 1u;
        }
      }
      var digit = 0u;
      loop {
        if (digit == RADIX_BINS - 1u || rank < histogram[digit]) {
          break;
        }
        rank -= histogram[digit];
        digit++;
      }
      prefix = prefix | (digit << shift);
      prefixMask = prefixMask | (255u << shift);
    }
    threshold = prefix;
    equalCount = rank + 1u;
  }
  var filled = 0u;
  var equalTaken = 0u;
  ${p?`${p.integer?`var boundaryPopulation = 0u;`:`resetBoundaryPopulation();`}
  var boundaryCount = 0u;`:``}
  for (var zone = 0u; zone < ZONES; zone++) {
    ${p?``:`if (filled >= LIST) {
      break;
    }`}
    let key = getZoneSeparationKey(zone, centerX, centerY);
    ${p?`if (key <= threshold) { ${p.integer?`boundaryPopulation += getZonePopulation(zone);`:`addZoneBoundaryPopulation(zone);`} boundaryCount++; }
    if (filled >= LIST) { continue; }`:``}
    var take = key < threshold;
    if (!take && key == threshold && equalTaken < equalCount) {
      take = true;
      equalTaken++;
    }
    if (take) {
      distances[distancesOffset + row + filled] = key;
      neighbors[neighborsOffset + row + filled] = zone;
      filled++;
    }
  }
  ${p?`distances[distancesOffset + ZONES * LIST + index] = ${p.integer?`boundaryPopulation`:`bitcast<u32>(readBoundaryPopulation())`};
  distances[distancesOffset + ZONES * (LIST + 1u) + index] = boundaryCount;
  ${p.exact&&!p.integer?`for (var word = 0u; word < 10u; word++) {
    distances[distancesOffset + ZONES * (LIST + 2u) + index * 10u + word] = boundaryPopulationWords[word];
  }`:``}`:``}
  for (var shift = 0u; shift < 32u; shift += 16u) {
    // Digit shift: the table rows to the sort scratch.
    for (var bin = 0u; bin < RADIX_BINS; bin++) {
      histogram[bin] = 0u;
    }
    for (var slot = 0u; slot < LIST; slot++) {
      let bin = (distances[distancesOffset + row + slot] >> shift) & 255u;
      histogram[bin] = histogram[bin] + 1u;
    }
    var running = 0u;
    for (var bin = 0u; bin < RADIX_BINS; bin++) {
      let count = histogram[bin];
      histogram[bin] = running;
      running += count;
    }
    for (var slot = 0u; slot < LIST; slot++) {
      let key = distances[distancesOffset + row + slot];
      let bin = (key >> shift) & 255u;
      let destination = histogram[bin];
      histogram[bin] = destination + 1u;
      sortKeys[sortKeysOffset + row + destination] = key;
      sortZones[sortZonesOffset + row + destination] = neighbors[neighborsOffset + row + slot];
    }
    // Digit shift + 8: the sort scratch back to the table rows.
    let nextShift = shift + 8u;
    for (var bin = 0u; bin < RADIX_BINS; bin++) {
      histogram[bin] = 0u;
    }
    for (var slot = 0u; slot < LIST; slot++) {
      let bin = (sortKeys[sortKeysOffset + row + slot] >> nextShift) & 255u;
      histogram[bin] = histogram[bin] + 1u;
    }
    running = 0u;
    for (var bin = 0u; bin < RADIX_BINS; bin++) {
      let count = histogram[bin];
      histogram[bin] = running;
      running += count;
    }
    for (var slot = 0u; slot < LIST; slot++) {
      let key = sortKeys[sortKeysOffset + row + slot];
      let bin = (key >> nextShift) & 255u;
      let destination = histogram[bin];
      histogram[bin] = destination + 1u;
      distances[distancesOffset + row + destination] = key;
      neighbors[neighborsOffset + row + destination] = sortZones[sortZonesOffset + row + slot];
    }
  }`})}var u=2048;function d(t,n,i,a=`auto`){e(t,[`auto`,`indexed`,`full-scan`].includes(a),`nearestZoneSearch must be auto, indexed or full-scan`);let o=a===`auto`?i<n&&i<=65?`indexed`:`full-scan`:a;return o===`indexed`&&r(t,`nearestZoneSearch indexed listLength`,i,65),{nearestZoneSearch:o,estimatedFullScanSeparationCount:n*n*(i<n?5:1),estimatedIndexedCandidateSeparationCount:n*n,estimatedIndexedAxisSeparationCount:2*n*(n+1),estimatedIndexedSeparationCount:n*n+2*n*(n+1),indexedRadixSortCount:2}}function f(e){return e<2?e*4:Math.max(e,16*Math.ceil(e/256))*4}function p(e,r){let{id:a,operation:o,positions:s,neighbors:u,distances:d,zones:f,listLength:p,separationWGSL:m,geographic:h}=r,g=r.boundaryPopulation,_=(n,r=f)=>t(e,`${a}-${n}`,`uint32`,r);if(r.nearestZoneSearch===`full-scan`)return[l(e,{...r,sortKeys:_(`sort-keys`,f*p),sortZones:_(`sort-zones`,f*p)})];let v=_(`keys-x`),y=_(`keys-y`),b=_(`rows`),x=_(`sorted-keys-x`),S=_(`sorted-keys-y`),C=_(`sorted-rows-x`),w=_(`sorted-rows-y`),T=`// Float-flip orders finite coordinates numerically; the two zeros share one key.
fn getPositionKey(value: f32) -> u32 {
  var bits = bitcast<u32>(value);
  if (value == 0.0) { bits = 0u; }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn getPositionValue(key: u32) -> f32 {
  return bitcast<f32>(select(key ^ 0x80000000u, ~key, (key & 0x80000000u) == 0u));
}`;return[i(e,{id:`${a}-index-keys`,operation:o,variant:`nearest-index-keys`,invocationCount:f,bindings:[{name:`positions`,view:s,type:`f32`,access:`read`},{name:`keysX`,view:v,type:`u32`,access:`read_write`},{name:`keysY`,view:y,type:`u32`,access:`read_write`},{name:`rows`,view:b,type:`u32`,access:`read_write`}],declarations:T,body:`keysX[keysXOffset + index] = getPositionKey(positions[positionsOffset + index * 2u]);
  keysY[keysYOffset + index] = getPositionKey(positions[positionsOffset + index * 2u + 1u]);
  rows[rowsOffset + index] = index;`}),...new n({id:`${a}-index-x`,keys:v,values:b,outputKeys:x,outputValues:C,algorithm:`radix`}).getCommandNodes(e),...new n({id:`${a}-index-y`,keys:y,values:b,outputKeys:S,outputValues:w,algorithm:`radix`}).getCommandNodes(e),i(e,{id:a,operation:o,variant:`nearest-indexed`,invocationCount:f,bindings:[{name:`positions`,view:s,type:`f32`,access:`read`},{name:`sortedKeysX`,view:x,type:`u32`,access:`read`},{name:`sortedKeysY`,view:S,type:`u32`,access:`read`},{name:`sortedRowsX`,view:C,type:`u32`,access:`read`},{name:`sortedRowsY`,view:w,type:`u32`,access:`read`},{name:`neighbors`,view:u,type:`u32`,access:`read_write`},{name:`distances`,view:d,type:`u32`,access:`read_write`},...g?[{name:`population`,view:g.view,type:g.integer?`u32`:`f32`,access:`read`}]:[]],declarations:`${m}
${T}
${c(g)}
const ZONES: u32 = ${f}u;
const LIST: u32 = ${p}u;
const GEOGRAPHIC: bool = ${h};
fn getSortedKey(rank: u32, axis: u32) -> u32 {
  if (axis == 0u) { return sortedKeysX[sortedKeysXOffset + rank]; }
  return sortedKeysY[sortedKeysYOffset + rank];
}
fn getSortedRow(rank: u32, axis: u32) -> u32 {
  if (axis == 0u) { return sortedRowsX[sortedRowsXOffset + rank]; }
  return sortedRowsY[sortedRowsYOffset + rank];
}
fn getZoneSeparationKey(zone: u32, centerX: f32, centerY: f32) -> u32 {
  let zoneX = positions[positionsOffset + zone * 2u];
  let zoneY = positions[positionsOffset + zone * 2u + 1u];
  return bitcast<u32>(getSeparationKey(vec2f(zoneX, zoneY), vec2f(centerX, centerY)));
}
// A same-longitude haversine drops a nonnegative term, so latitude is a lower bound even
// across the antimeridian and at a pole. Planar projection similarly drops one squared term.
fn getAxisBound(rank: u32, axis: u32, center: vec2f, canPrune: bool) -> u32 {
  if (!canPrune) { return 0u; }
  let coordinate = getPositionValue(getSortedKey(rank, axis));
  var projection = vec2f(coordinate, center.y);
  if (axis == 1u) { projection = vec2f(center.x, coordinate); }
  let bound = getSeparationKey(projection, center);
  // Retain a conservative margin for the GPU's trigonometric rounding near geographic bounds.
  return bitcast<u32>(select(bound, bound * 0.99, GEOGRAPHIC));
}`,body:`let row = index * LIST;
  let centerX = positions[positionsOffset + index * 2u];
  let centerY = positions[positionsOffset + index * 2u + 1u];
  let minimumY = getPositionValue(sortedKeysY[sortedKeysYOffset]);
  let maximumY = getPositionValue(sortedKeysY[sortedKeysYOffset + ZONES - 1u]);
  var axis = 1u;
  if (!GEOGRAPHIC) {
    let minimumX = getPositionValue(sortedKeysX[sortedKeysXOffset]);
    let maximumX = getPositionValue(sortedKeysX[sortedKeysXOffset + ZONES - 1u]);
    axis = select(1u, 0u, maximumX - minimumX >= maximumY - minimumY);
  }
  // Preserve the exhaustive result for out-of-range finite latitudes too: its trigonometric
  // expression need not have a nonnegative longitude term there, so disable pruning.
  let canPrune = !GEOGRAPHIC || (minimumY >= -90.0 && maximumY <= 90.0);
  let center = vec2f(centerX, centerY);
  let centerKey = getPositionKey(select(centerX, centerY, axis == 1u));
  var lower = 0u;
  var upper = ZONES;
  while (lower < upper) {
    let middle = lower + (upper - lower) / 2u;
    if (getSortedKey(middle, axis) < centerKey) { lower = middle + 1u; }
    else { upper = middle; }
  }
  var left = lower;
  var right = lower;
  var filled = 0u;
  var selectedKeys: array<u32, LIST>;
  var selectedRows: array<u32, LIST>;
  ${g?`${g.integer?`var discardedPopulation = 0u;`:`resetBoundaryPopulation();`}
  var discardedCount = 0u;`:``}
  loop {
    if (left == 0u && right == ZONES) { break; }
    var leftBound = 0xffffffffu;
    var rightBound = 0xffffffffu;
    if (left > 0u) { leftBound = getAxisBound(left - 1u, axis, center, canPrune); }
    if (right < ZONES) { rightBound = getAxisBound(right, axis, center, canPrune); }
    if (filled == LIST) {
      let worst = selectedKeys[LIST - 1u];
      // Strict comparison retains every separation-key tie, including lower row IDs.
      if (leftBound > worst) { left = 0u; }
      if (rightBound > worst) { right = ZONES; }
    }
    if (left == 0u && right == ZONES) { break; }
    var rank = right;
    if (left > 0u && (right == ZONES || leftBound <= rightBound)) {
      left--;
      rank = left;
    } else { right++; }
    let zone = getSortedRow(rank, axis);
    let key = getZoneSeparationKey(zone, centerX, centerY);
    var destination = min(filled, LIST - 1u);
    ${g?`let wasFull = filled == LIST;
    let previousWorstKey = selectedKeys[LIST - 1u];
    let previousWorstRow = selectedRows[LIST - 1u];
    if (wasFull && key == previousWorstKey && zone >= previousWorstRow) {
      ${g.integer?`discardedPopulation += getZonePopulation(zone);`:`addZoneBoundaryPopulation(zone);`}
      discardedCount++;
      continue;
    }`:``}
    if (filled == LIST && (key > selectedKeys[destination] ||
        (key == selectedKeys[destination] && zone >= selectedRows[destination]))) { continue; }
    while (destination > 0u) {
      let previous = destination - 1u;
      if (selectedKeys[previous] < key || (selectedKeys[previous] == key && selectedRows[previous] < zone)) { break; }
      selectedKeys[destination] = selectedKeys[previous];
      selectedRows[destination] = selectedRows[previous];
      destination--;
    }
    selectedKeys[destination] = key;
    selectedRows[destination] = zone;
    filled = min(filled + 1u, LIST);
    ${g?`if (wasFull) {
      if (selectedKeys[LIST - 1u] < previousWorstKey) {
        ${g.integer?`discardedPopulation = 0u;`:`resetBoundaryPopulation();`}
        discardedCount = 0u;
      } else {
        ${g.integer?`discardedPopulation += getZonePopulation(previousWorstRow);`:`addZoneBoundaryPopulation(previousWorstRow);`}
        discardedCount++;
      }
    }`:``}
  }
  ${g?`${g.integer?`var boundaryPopulation = discardedPopulation;`:``}
  for (var slot = 0u; slot < LIST; slot++) { ${g.integer?`boundaryPopulation += getZonePopulation(selectedRows[slot]);`:`addZoneBoundaryPopulation(selectedRows[slot]);`} }
  distances[distancesOffset + ZONES * LIST + index] = ${g.integer?`boundaryPopulation`:`bitcast<u32>(readBoundaryPopulation())`};
  distances[distancesOffset + ZONES * (LIST + 1u) + index] = LIST + discardedCount;
  ${g.exact&&!g.integer?`for (var word = 0u; word < 10u; word++) {
    distances[distancesOffset + ZONES * (LIST + 2u) + index * 10u + word] = boundaryPopulationWords[word];
  }`:``}`:``}
  for (var slot = 0u; slot < LIST; slot++) {
    neighbors[neighborsOffset + row + slot] = selectedRows[slot];
    distances[distancesOffset + row + slot] = selectedKeys[slot];
  }`})]}export{s as a,d as i,p as n,o,f as r,u as t};