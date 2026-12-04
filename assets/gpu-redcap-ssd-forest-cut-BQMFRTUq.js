import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{i}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as a,N as o,_ as s,j as c,v as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as d,t as f}from"./list-ranking-DN2Ze7TC.js";import{t as p}from"./spatial-statistics-bindings-Du05cp3H.js";import{t as m}from"./gpu-compaction-By9Qv3eQ.js";import{t as h}from"./gpu-reduction-3lRYdrui.js";import{t as g}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as ee,i as te,p as v,r as y}from"./wgsl-common-BKrfDSni.js";var b=`GPURedcapSSDRegions`;function x(e){let{regionCount:t,minimumRegionSize:n=1}=e;return s(b,`regionCount`,t,1,16),s(b,`minimumRegionSize`,n,1,16),Uint32Array.of(t,n)}var S=`GPURedcapSSDForestCut`,C=2**20,w=2**20,T=2;function E(e){let{regionCount:t,minimumRegionSize:n=1}=e;return s(S,`regionCount`,t,1,C),s(S,`minimumRegionSize`,n,1,C),Uint32Array.of(t,n)}var ne=`
const MISSING: u32 = 0xffffffffu;
const INPUT_INCOMPLETE: u32 = 0u;
const FOREST_COUNT: u32 = 1u;
const FLOOR_VIOLATION: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
const MAXIMUM_MAGNITUDE: u32 = 4u;
const UNRESOLVED_COUNT: u32 = 5u;
const UPSTREAM_UNRESOLVED: u32 = 6u;
const FLOOR_REGION_UPPER_BOUND: u32 = 7u;
const SECOND_CUT: u32 = 3u;
`,re=`
  let row = rowOrder[rowOrderOffset + index];
  let parentPosition = parentPositions[parentPositionsOffset + index];
  let past = subtreeEnds[subtreeEndsOffset + index];
  let floorSize = parameters[parametersOffset + 1u];
  var malformed = row >= ROWS || parentPosition > index || past <= index || past > ROWS;
  if (row < ROWS) {
    malformed = (atomicExchange(&seen[seenOffset + row], index) != MISSING) || malformed;
  }
  if (!malformed) {
    // Every non-leaf starts its first child immediately after itself.
    if (past > index + 1u && parentPositions[parentPositionsOffset + index + 1u] != index) {
      malformed = true;
    }
    if (parentPosition == index) {
      // Roots tile the complete preorder without overlap or gaps.
      if (past < ROWS && parentPositions[parentPositionsOffset + past] != past) {
        malformed = true;
      }
      atomicAdd(&state[stateOffset + FOREST_COUNT], 1u);
      let componentSize = past - index;
      if (componentSize < floorSize) {
        atomicOr(&state[stateOffset + FLOOR_VIOLATION], 1u);
      } else if (PLAN_PAIRS && floorSize > 1u) {
        atomicAdd(&state[stateOffset + FLOOR_REGION_UPPER_BOUND], componentSize / floorSize);
      }
    } else {
      let parentPast = subtreeEnds[subtreeEndsOffset + parentPosition];
      if (past > parentPast ||
          (past < parentPast && past < ROWS &&
            parentPositions[parentPositionsOffset + past] != parentPosition)) {
        malformed = true;
      }
    }
  }
  if (malformed) { atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u); }
  // Use a safe self pointer even when a successive replay supplies malformed input.
  roots[rootsOffset + index] = select(parentPosition, index, malformed);
`,ie=`
  var row = index;
  var originRow = index;
  if (atomicLoad(&state[stateOffset + INPUT_INCOMPLETE]) == 0u) {
    row = rowOrder[rowOrderOffset + index];
    originRow = rowOrder[rowOrderOffset + roots[rootsOffset + index]];
  }
  var invalid = 0u;
  var magnitude = 0u;
  for (var column = 0u; column < COLUMNS; column++) {
    let value = values[valuesOffset + row * COLUMNS + column];
    if (!isFiniteValue(value)) {
      invalid++;
    } else {
      let origin = bitcast<u32>(values[valuesOffset + originRow * COLUMNS + column]);
      let word = bitcast<u32>(value);
      // Constant columns do not dictate the scale of unrelated columns. Ignore both signed zeros.
      if (word != origin && ((word | origin) & 0x7fffffffu) != 0u) {
        magnitude = max(magnitude, max(word & 0x7fffffffu, origin & 0x7fffffffu));
      }
    }
  }
  if (invalid != 0u) { atomicAdd(&state[stateOffset + INVALID_COUNT], invalid); }
  if (magnitude != 0u) { atomicMax(&state[stateOffset + MAXIMUM_MAGNITUDE], magnitude); }
`,ae=`
fn getScaleShift(magnitude: u32) -> i32 {
  if (magnitude == 0u) { return 0; }
  return clamp(i32(magnitude >> 23u) - 127, -126, 126);
}
`,oe=`
${ae}
fn scaleAttribute(word: u32, shift: i32) -> f32 {
  let biasedExponent = (word >> 23u) & 255u;
  let exponent = i32(max(biasedExponent, 1u)) - 127;
  let fraction = f32(word & 0x007fffffu) * 0.00000011920928955078125;
  // Decode subnormal attributes from their bits before arithmetic can flush them.
  let significand = fraction + select(0.0, 1.0, biasedExponent != 0u);
  let magnitude = ldexp(significand, exponent - shift);
  return select(magnitude, -magnitude, (word & 0x80000000u) != 0u);
}

fn getScaledDifference(word: u32, origin: u32, shift: i32) -> f32 {
  if (word == origin || ((word | origin) & 0x7fffffffu) == 0u) { return 0.0; }
  let pairShift = getScaleShift(max(word & 0x7fffffffu, origin & 0x7fffffffu));
  return ldexp(scaleAttribute(word, pairShift) - scaleAttribute(origin, pairShift), pairShift - shift);
}
`,se=`
  let writable = atomicLoad(&state[stateOffset + INPUT_INCOMPLETE]) == 0u &&
    atomicLoad(&state[stateOffset + INVALID_COUNT]) == 0u;
  let shift = getScaleShift(atomicLoad(&state[stateOffset + MAXIMUM_MAGNITUDE]));
  let row = rowOrder[rowOrderOffset + index];
  let originRow = rowOrder[rowOrderOffset + roots[rootsOffset + index]];
  var unresolved = 0u;
  for (var column = 0u; column < COLUMNS; column++) {
    var difference = 0.0;
    if (writable) {
      let word = bitcast<u32>(values[valuesOffset + row * COLUMNS + column]);
      let origin = bitcast<u32>(values[valuesOffset + originRow * COLUMNS + column]);
      if (word != origin && ((word | origin) & 0x7fffffffu) != 0u) {
        difference = getScaledDifference(word, origin, shift);
        // Refuse observed nonzero deviations below 2^-60 before forming squared terms.
        if ((bitcast<u32>(difference) & 0x7fffffffu) < 0x21800000u) { unresolved++; }
      }
    }
    attributes[attributesOffset + index * COLUMNS + column] = difference;
  }
  if (unresolved != 0u) { atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], unresolved); }
`,D=`
struct Moments {
  count: u32,
  mean: f32,
  squaredDeviations: f32,
}

fn mergeMoments(first: Moments, second: Moments) -> Moments {
  if (first.count == 0u) { return second; }
  if (second.count == 0u) { return first; }
  let count = first.count + second.count;
  let fraction = f32(second.count) / f32(count);
  let difference = second.mean - first.mean;
  let increase = (difference * difference) * (f32(first.count) * fraction);
  return Moments(count, first.mean + difference * fraction,
    first.squaredDeviations + second.squaredDeviations + increase);
}

fn getTileMoments(tile: u32, column: u32, count: u32) -> Moments {
  let word = tilesOffset + 2u * (tile * COLUMNS + column);
  return Moments(count, tiles[word], tiles[word + 1u]);
}
`,ce=`
fn storeTileMoments(tile: u32, column: u32, moments: Moments) {
  let word = tilesOffset + 2u * (tile * COLUMNS + column);
  tiles[word] = moments.mean;
  tiles[word + 1u] = moments.squaredDeviations;
}
`,O=`
${D}
fn getRowMoments(position: u32, column: u32) -> Moments {
  return Moments(1u, attributes[attributesOffset + position * COLUMNS + column], 0.0);
}

fn getRangeMoments(first: u32, past: u32, column: u32) -> Moments {
  var left = Moments(0u, 0.0, 0.0);
  let firstFull = min(past, ((first + TILE_ROWS - 1u) / TILE_ROWS) * TILE_ROWS);
  for (var fringe = 0u; fringe < TILE_ROWS; fringe++) {
    let position = first + fringe;
    if (position >= firstFull) { break; }
    left = mergeMoments(left, getRowMoments(position, column));
  }
  if (firstFull == past) { return left; }

  let lastFull = (past / TILE_ROWS) * TILE_ROWS;
  var firstTile = TILE_COUNT + firstFull / TILE_ROWS;
  var pastTile = TILE_COUNT + lastFull / TILE_ROWS;
  var tileRows = TILE_ROWS;
  var right = Moments(0u, 0.0, 0.0);
  for (var level = 0u; level <= TILE_LEVELS; level++) {
    if (firstTile >= pastTile) { break; }
    if ((firstTile & 1u) != 0u) {
      left = mergeMoments(left, getTileMoments(firstTile, column, tileRows));
      firstTile++;
    }
    if ((pastTile & 1u) != 0u) {
      pastTile--;
      right = mergeMoments(getTileMoments(pastTile, column, tileRows), right);
    }
    firstTile >>= 1u;
    pastTile >>= 1u;
    tileRows *= 2u;
  }
  var result = mergeMoments(left, right);
  for (var fringe = 0u; fringe < TILE_ROWS; fringe++) {
    let position = lastFull + fringe;
    if (position >= past) { break; }
    result = mergeMoments(result, getRowMoments(position, column));
  }
  return result;
}
`,k=`
struct CutMoments {
  subtree: Moments,
  remainder: Moments,
}

fn getCutMoments(root: u32, componentPast: u32, cut: u32, cutPast: u32, column: u32) -> CutMoments {
  return CutMoments(getRangeMoments(cut, cutPast, column),
    mergeMoments(getRangeMoments(root, cut, column),
      getRangeMoments(cutPast, componentPast, column)));
}
`,A=`
fn isForestInputUsable() -> bool {
  let count = state[stateOffset + FOREST_COUNT];
  let requested = parameters[parametersOffset];
  let floorSize = parameters[parametersOffset + 1u];
  return state[stateOffset + INPUT_INCOMPLETE] == 0u &&
    state[stateOffset + INVALID_COUNT] == 0u && state[stateOffset + UNRESOLVED_COUNT] == 0u &&
    state[stateOffset + UPSTREAM_UNRESOLVED] == 0u &&
    state[stateOffset + FLOOR_VIOLATION] == 0u && requested >= count &&
    requested <= ROWS && floorSize >= 1u && floorSize <= ROWS;
}

fn isForestUsable() -> bool {
  let count = state[stateOffset + FOREST_COUNT];
  return isForestInputUsable() && parameters[parametersOffset] <= count + 1u;
}
`,j=`
const PAIR_OVERFLOW: u32 = 1u;
const PAIR_EDGE_COUNT: u32 = 2u;
const PAIR_REGION_FLOOR: u32 = 3u;
`,le=`
  let componentCount = state[stateOffset + FOREST_COUNT];
  let floorSize = parameters[parametersOffset + 1u];
  plan[planOffset] = 0u;
  plan[planOffset + PAIR_OVERFLOW] = 0u;
  plan[planOffset + PAIR_EDGE_COUNT] = 0u;
  plan[planOffset + PAIR_REGION_FLOOR] = floorSize;
  if (!isForestInputUsable() || parameters[parametersOffset] != componentCount + 2u) { return; }
  if (floorSize > 1u && parameters[parametersOffset] > state[stateOffset + FLOOR_REGION_UPPER_BOUND]) {
    return;
  }

  let edgeCount = ROWS - componentCount;
  // A valid two-cut request necessarily has at least two edges. Check the budget before
  // multiplying: the full forest could have far more pairs than a u32 can represent.
  if (edgeCount > (2u * PAIR_CAPACITY) / (edgeCount - 1u)) {
    plan[planOffset + PAIR_OVERFLOW] = 1u;
    return;
  }
  plan[planOffset] = (edgeCount * (edgeCount - 1u)) / 2u;
`,ue=`
fn getPairPrefix(first: u32, edgeCount: u32) -> u32 {
  // Sum of the partner counts for edges with ordinals less than first.
  return (first * (2u * edgeCount - first - 1u)) / 2u;
}

fn getPairOrdinals(pairIndex: u32) -> vec2<u32> {
  let edgeCount = plan[planOffset + PAIR_EDGE_COUNT];
  var first = 0u;
  var upper = edgeCount - 1u;
  for (var step = 0u; step < PAIR_SEARCH_STEPS; step++) {
    if (first + 1u >= upper) { break; }
    let middle = (first + upper) / 2u;
    if (getPairPrefix(middle, edgeCount) <= pairIndex) {
      first = middle;
    } else {
      upper = middle;
    }
  }
  let second = first + 1u + pairIndex - getPairPrefix(first, edgeCount);
  return vec2<u32>(first, second);
}
`,de=`
struct PairMoments {
  firstRegion: Moments,
  secondRegion: Moments,
  remainder: Moments,
}

// Both cuts lie in the same original component. The later subtree is either
// wholly inside the first or wholly after it in preorder.
fn getPairMoments(
  root: u32, componentPast: u32, first: u32, firstPast: u32, second: u32, secondPast: u32,
  column: u32
) -> PairMoments {
  let secondRegion = getRangeMoments(second, secondPast, column);
  let before = getRangeMoments(root, first, column);
  if (second < firstPast) {
    return PairMoments(
      mergeMoments(getRangeMoments(first, second, column),
        getRangeMoments(secondPast, firstPast, column)),
      secondRegion,
      mergeMoments(before, getRangeMoments(firstPast, componentPast, column))
    );
  }
  return PairMoments(
    getRangeMoments(first, firstPast, column),
    secondRegion,
    mergeMoments(mergeMoments(before, getRangeMoments(firstPast, second, column)),
      getRangeMoments(secondPast, componentPast, column))
  );
}
`,fe=`
fn addPairGain(gain: vec2<f32>, contribution: f32) -> vec2<f32> {
  let sum = gain.x + contribution;
  return vec2<f32>(sum, gain.y + getAdditionRoundingError(gain.x, contribution, sum));
}

fn getBetweenRegionNumerator(first: Moments, second: Moments) -> f32 {
  let gap = first.mean - second.mean;
  let magnitude = bitcast<u32>(gap) & 0x7fffffffu;
  if (magnitude != 0u && magnitude < 0x20000000u) { return -1.0; }
  return (gap * gap) * (f32(first.count) * f32(second.count));
}
`,pe=`
  candidates[candidatesOffset + index] = 0u;
  candidates[candidatesOffset + PAIR_CAPACITY + index] = 0u;
  if (index >= plan[planOffset]) { return; }
  let ordinals = getPairOrdinals(index);
  let first = edges[edgesOffset + ordinals.x];
  let second = edges[edgesOffset + ordinals.y];
  let firstPast = subtreeEnds[subtreeEndsOffset + first];
  let secondPast = subtreeEnds[subtreeEndsOffset + second];
  let firstRoot = roots[rootsOffset + first];
  let secondRoot = roots[rootsOffset + second];
  let firstComponentPast = subtreeEnds[subtreeEndsOffset + firstRoot];
  let secondComponentPast = subtreeEnds[subtreeEndsOffset + secondRoot];
  let firstComponentCount = firstComponentPast - firstRoot;
  let secondComponentCount = secondComponentPast - secondRoot;
  let secondCount = secondPast - second;
  var firstCount = firstPast - first;
  var remainderCount = firstComponentCount - firstCount;
  let sameComponent = firstRoot == secondRoot;
  let floorSize = plan[planOffset + PAIR_REGION_FLOOR];
  if (sameComponent) {
    if (second < firstPast) {
      firstCount -= secondCount;
    } else {
      remainderCount -= secondCount;
    }
  } else if (secondComponentCount - secondCount < floorSize) {
    return;
  }
  if (firstCount < floorSize || secondCount < floorSize || remainderCount < floorSize) { return; }

  var gain = vec2<f32>(0.0);
  for (var column = 0u; column < COLUMNS; column++) {
    // Between-region SSD equals sum_{i < j} count_i * count_j * (mean_i - mean_j)^2
    // divided by the original component count. Each original component has its own denominator.
    if (sameComponent) {
      let regions = getPairMoments(firstRoot, firstComponentPast, first, firstPast,
        second, secondPast, column);
      let betweenCuts = getBetweenRegionNumerator(regions.firstRegion, regions.secondRegion);
      let firstToRemainder = getBetweenRegionNumerator(regions.firstRegion, regions.remainder);
      let secondToRemainder = getBetweenRegionNumerator(regions.secondRegion, regions.remainder);
      if (min(betweenCuts, min(firstToRemainder, secondToRemainder)) < 0.0) {
        atomicAdd(&gainDiagnostics[gainDiagnosticsOffset], 1u);
        return;
      }
      gain = addPairGain(gain, betweenCuts / f32(firstComponentCount));
      gain = addPairGain(gain, firstToRemainder / f32(firstComponentCount));
      gain = addPairGain(gain, secondToRemainder / f32(firstComponentCount));
    } else {
      let firstSplit = getCutMoments(firstRoot, firstComponentPast, first, firstPast, column);
      let secondSplit = getCutMoments(secondRoot, secondComponentPast, second, secondPast, column);
      let firstGain = getBetweenRegionNumerator(firstSplit.subtree, firstSplit.remainder);
      let secondGain = getBetweenRegionNumerator(secondSplit.subtree, secondSplit.remainder);
      if (min(firstGain, secondGain) < 0.0) {
        atomicAdd(&gainDiagnostics[gainDiagnosticsOffset], 1u);
        return;
      }
      gain = addPairGain(gain, firstGain / f32(firstComponentCount));
      gain = addPairGain(gain, secondGain / f32(secondComponentCount));
    }
  }
  let leading = gain.x + gain.y;
  let trailing = getAdditionRoundingError(gain.x, gain.y, leading);
  candidates[candidatesOffset + index] = bitcast<u32>(leading) + 1u;
  candidates[candidatesOffset + PAIR_CAPACITY + index] =
    getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(trailing));
`;function M(e,t,n=`u32`,r=`read`){return{name:e,view:t,type:n,access:r}}var N=`
fn getRegionPosition(position: u32) -> u32 {
  // The later cut takes precedence when the selected subtrees are nested.
  let second = selection[selectionOffset + SECOND_CUT];
  if (second != MISSING && position >= second && position < subtreeEnds[subtreeEndsOffset + second]) {
    return second;
  }
  let cut = selection[selectionOffset + 1u];
  if (cut != MISSING && position >= cut && position < subtreeEnds[subtreeEndsOffset + cut]) {
    return cut;
  }
  return roots[rootsOffset + position];
}
`;function P(e,n,r,i,a,o,s){let{forest:c,output:l}=r,u=2**o,d=s>0||!!l.status?.candidateOverflow,p=[],b=(r,i,a)=>t(e,`${n}-${r}`,i,a),x=b(`seen-rows`,`uint32`,i),C=[b(`roots-first`,`uint32`,i),b(`roots-second`,`uint32`,i)],w=b(`ordered-attributes`,`float32`,i*a),T=b(`tile-moments`,`float32`,4*u*a),E=b(`forest-state`,`uint32`,8),P=b(`unresolved-gains`,`uint32`,1),F=b(`cut-selection`,`uint32`,4),I=b(`candidate-keys`,`uint32`,i),L=b(`best-gain`,`uint32`,1),R=b(`best-position`,`uint32`,1),z=b(`region-minima`,`uint32`,i),B=l.objective?b(`objective-magnitude`,`uint32`,1):void 0,V=M(`rowOrder`,c.rowOrder),H=M(`subtreeEnds`,c.subtreeEnds),U=M(`parameters`,r.parameters),W=M(`values`,r.values,`f32`),G=M(`state`,E),me=M(`state`,E,`atomic<u32>`,`read_write`),K=M(`selection`,F),q=M(`attributes`,w,`f32`),J=M(`tiles`,T,`f32`),he=M(`tiles`,T,`f32`,`read_write`),ge=M(`candidates`,I,`u32`,`read_write`),_e=`
const ROWS: u32 = ${i}u;
const COLUMNS: u32 = ${a}u;
const TILE_ROWS: u32 = 16u;
const TILE_COUNT: u32 = ${u}u;
const TILE_LEVELS: u32 = ${o}u;
${ne}`,Y=(t,r)=>{p.push(_(e,{...r,id:`${n}-${t}`,operation:S,variant:r.variant??t,declarations:`${_e}\n${r.declarations??``}`}))},X=c.status,ve=[[`certificate`,X?.complete,`==`],[`overflow`,X?.overflow,`!=`],[`candidateLoss`,X?.candidateOverflow,`!=`],[`inputLoss`,X?.inputIncomplete,`!=`]],ye=ve.flatMap(([e,t])=>t?[M(e,t)]:[]),be=ve.flatMap(([e,t,n])=>t?[`${e}[${e}Offset] ${n} 0u`]:[]).join(` || `)||`false`;Y(`initialize`,{invocationCount:Math.max(i,8),bindings:[...ye,M(`state`,E,`u32`,`read_write`),M(`gainDiagnostics`,P,`u32`,`read_write`),M(`seen`,x,`u32`,`read_write`),M(`minima`,z,`u32`,`read_write`)],body:`
  if (index < ROWS) {
    seen[seenOffset + index] = MISSING;
    minima[minimaOffset + index] = MISSING;
  }
  if (index < 8u) {
    state[stateOffset + index] = select(0u, 1u, index == INPUT_INCOMPLETE && (${be}));
  }
  if (index == 0u) { gainDiagnostics[gainDiagnosticsOffset] = 0u; }`}),X?.unresolvedCount&&Y(`import-unresolved`,{invocationCount:1,bindings:[M(`upstream`,X.unresolvedCount),M(`state`,E,`u32`,`read_write`)],body:`state[stateOffset + UPSTREAM_UNRESOLVED] = upstream[upstreamOffset];`}),Y(`validate-forest`,{invocationCount:i,bindings:[V,H,U,me,M(`parentPositions`,c.parentPositions),M(`seen`,x,`atomic<u32>`,`read_write`),M(`roots`,C[0],`u32`,`read_write`)],declarations:`const PLAN_PAIRS: bool = ${d};`,body:re});let xe=f(e,{id:`${n}-resolve-roots`,operation:S,variant:`resolve-roots`,length:i,pointers:C,values:[]});p.push(...xe.nodes);let Z=M(`roots`,C[xe.finalIndex]);Y(`attribute-extent`,{invocationCount:i,bindings:[W,me,V,Z],declarations:v,body:ie}),Y(`normalize`,{invocationCount:i,bindings:[W,me,V,Z,M(`attributes`,w,`f32`,`read_write`)],declarations:oe,body:se});let Se=e=>{Y(`${e}leaf-tiles`,{invocationCount:u*a,bindings:[q,he],declarations:D+ce,body:`
  let tile = index / COLUMNS;
  let column = index % COLUMNS;
  var moments = Moments(0u, 0.0, 0.0);
  for (var within = 0u; within < TILE_ROWS; within++) {
    let position = tile * TILE_ROWS + within;
    if (position >= ROWS) { break; }
    let value = attributes[attributesOffset + position * COLUMNS + column];
    moments = mergeMoments(moments, Moments(1u, value, 0.0));
  }
  storeTileMoments(tile + TILE_COUNT, column, moments);`});for(let t=o-1;t>=0;t--){let n=2**t;Y(`${e}merge-tiles-${t}`,{variant:`merge-tiles`,invocationCount:n*a,bindings:[he],declarations:`override LEVEL_START: u32;
override BLOCK_ROWS: u32;
${D}${ce}`,constants:{LEVEL_START:n,BLOCK_ROWS:16*u/n},body:`
  let column = index % COLUMNS;
  let block = index / COLUMNS;
  let first = block * BLOCK_ROWS;
  let split = min(ROWS, first + BLOCK_ROWS / 2u);
  let past = min(ROWS, first + BLOCK_ROWS);
  let heapIndex = LEVEL_START + block;
  let firstStats = getTileMoments(2u * heapIndex, column, split - min(ROWS, first));
  let secondStats = getTileMoments(2u * heapIndex + 1u, column, past - split);
  storeTileMoments(heapIndex, column, mergeMoments(firstStats, secondStats));`})}};Se(``),Y(`score-cuts`,{invocationCount:i,bindings:[G,U,Z,H,q,J,ge,M(`gainDiagnostics`,P,`atomic<u32>`,`read_write`)],declarations:A+O+k,body:`
  candidates[candidatesOffset + index] = 0u;
  if (!isForestUsable() || parameters[parametersOffset] == state[stateOffset + FOREST_COUNT]) {
    return;
  }
  let root = roots[rootsOffset + index];
  if (root == index) { return; }
  let componentPast = subtreeEnds[subtreeEndsOffset + root];
  let cutPast = subtreeEnds[subtreeEndsOffset + index];
  let subtreeCount = cutPast - index;
  let componentCount = componentPast - root;
  let remainderCount = componentCount - subtreeCount;
  let floorSize = parameters[parametersOffset + 1u];
  if (subtreeCount < floorSize || remainderCount < floorSize) { return; }
  var squaredDifference = 0.0;
  for (var column = 0u; column < COLUMNS; column++) {
    let sides = getCutMoments(root, componentPast, index, cutPast, column);
    let delta = sides.subtree.mean - sides.remainder.mean;
    let deltaMagnitude = bitcast<u32>(delta) & 0x7fffffffu;
    // Below 2^-63 the squared gap can flush or underflow before the size weight is applied.
    if (deltaMagnitude != 0u && deltaMagnitude < 0x20000000u) {
      atomicAdd(&gainDiagnostics[gainDiagnosticsOffset], 1u);
      return;
    }
    squaredDifference += delta * delta;
  }
  let weight = (f32(subtreeCount) * f32(remainderCount)) / f32(componentCount);
  // Nonnegative finite float bits sort numerically. Key zero is reserved for ineligible cuts.
  candidates[candidatesOffset + index] = bitcast<u32>(squaredDifference * weight) + 1u;`}),p.push(...new h({id:`${n}-maximum-gain`,operation:`max`,input:I,output:L}).getCommandNodes(e)),Y(`tie-break`,{invocationCount:i,bindings:[ge,M(`gain`,L)],body:`
  let key = candidates[candidatesOffset + index];
  candidates[candidatesOffset + index] =
    select(MISSING, index, key != 0u && key == gain[gainOffset]);`}),p.push(...new h({id:`${n}-minimum-position`,operation:`min`,input:I,output:R}).getCommandNodes(e)),Y(`select-cut`,{invocationCount:1,bindings:[G,U,M(`winner`,R),M(`gainDiagnostics`,P),M(`selection`,F,`u32`,`read_write`),...B?[M(`magnitude`,B,`u32`,`read_write`)]:[]],declarations:A,body:`
  let requested = parameters[parametersOffset];
  let needsCut = requested != state[stateOffset + FOREST_COUNT];
  let cut = select(MISSING, winner[winnerOffset], needsCut);
  let valid = isForestUsable() && gainDiagnostics[gainDiagnosticsOffset] == 0u &&
    (!needsCut || cut != MISSING);
  selection[selectionOffset] = select(0u, 1u, valid);
  selection[selectionOffset + 1u] = select(MISSING, cut, valid);
  selection[selectionOffset + 2u] = select(0u, requested, valid);
  selection[selectionOffset + SECOND_CUT] = MISSING;
  ${B?`magnitude[magnitudeOffset] = 0u;`:``}`});let Q=d?b(`internal-pair-plan`,`uint32`,4):void 0;if(Q&&Y(`plan-pairs`,{invocationCount:1,bindings:[G,U,M(`plan`,Q,`u32`,`read_write`)],declarations:`const PAIR_CAPACITY: u32 = ${s}u;
${j}${A}`,body:le}),Q&&s>0){let t=b(`internal-pair-edge-flags`,`uint32`,i),r=b(`internal-pair-preorder-positions`,`uint32`,i),a=b(`internal-pair-edge-positions`,`uint32`,i),o=e.createDataView(Q.buffer,{format:`uint32`,byteOffset:8,length:1}),l=b(`internal-pair-keys`,`uint32`,2*s),u=e.createDataView(l.buffer,{format:`uint32`,length:s}),d=e.createDataView(l.buffer,{format:`uint32`,byteOffset:4*s,length:s}),f=b(`internal-pair-best-trailing-gain`,`uint32`,1),_=b(`internal-pair-best-key`,`uint32`,1),v=M(`plan`,Q),y=M(`edges`,a),x=M(`candidates`,l,`u32`,`read_write`),S=`const PAIR_CAPACITY: u32 = ${s}u;\n`,C=`
const PAIR_SEARCH_STEPS: u32 = ${Math.ceil(Math.log2(i))}u;
${j}${ue}`;Y(`flag-pair-edges`,{invocationCount:i,bindings:[v,M(`parents`,c.parentPositions),M(`flags`,t,`u32`,`read_write`),M(`positions`,r,`u32`,`read_write`)],body:`positions[positionsOffset + index] = index;
  flags[flagsOffset + index] =
    select(0u, 1u, plan[planOffset] != 0u && parents[parentsOffset + index] != index);`}),p.push(...new m({id:`${n}-internal-pair-edge-compaction`,input:r,flags:t,output:a,count:o}).getCommandNodes(e)),Y(`score-pairs`,{invocationCount:s,bindings:[v,y,Z,H,q,J,x,M(`gainDiagnostics`,P,`atomic<u32>`,`read_write`)],declarations:S+C+O+k+de+g+te+ee+fe,body:pe}),p.push(...new h({id:`${n}-internal-pair-maximum-gain`,operation:`max`,input:u,output:L}).getCommandNodes(e)),Y(`retain-best-pair-gains`,{invocationCount:s,bindings:[x,M(`gain`,L)],declarations:S,body:`if (candidates[candidatesOffset + index] != gain[gainOffset]) {
    candidates[candidatesOffset + PAIR_CAPACITY + index] = 0u;
  }`}),p.push(...new h({id:`${n}-internal-pair-maximum-trailing-gain`,operation:`max`,input:d,output:f}).getCommandNodes(e)),Y(`tie-break-pairs`,{invocationCount:s,bindings:[x,M(`gain`,f),v],declarations:S+C,body:`let key = candidates[candidatesOffset + PAIR_CAPACITY + index];
  if (key == 0u || key != gain[gainOffset]) {
    candidates[candidatesOffset + index] = MISSING;
    return;
  }
  let ordinals = getPairOrdinals(index);
  // Pack the lexicographic rank in base edgeCount. The accepted pair budget bounds edgeCount^2.
  candidates[candidatesOffset + index] = ordinals.x * plan[planOffset + PAIR_EDGE_COUNT] + ordinals.y;`}),p.push(...new h({id:`${n}-internal-pair-minimum-key`,operation:`min`,input:u,output:_}).getCommandNodes(e)),Y(`select-pair`,{invocationCount:1,bindings:[v,y,U,M(`winner`,_),M(`gainDiagnostics`,P),M(`selection`,F,`u32`,`read_write`)],declarations:j,body:`let key = winner[winnerOffset];
  let edgeCount = plan[planOffset + PAIR_EDGE_COUNT];
  if (edgeCount == 0u || key == MISSING || gainDiagnostics[gainDiagnosticsOffset] != 0u) { return; }
  selection[selectionOffset] = 1u;
  selection[selectionOffset + 1u] = edges[edgesOffset + key / edgeCount];
  selection[selectionOffset + 2u] = parameters[parametersOffset];
  selection[selectionOffset + SECOND_CUT] = edges[edgesOffset + key % edgeCount];`})}let $=[K,Z,V,H];Y(`region-minima`,{invocationCount:i,bindings:[...$,M(`minima`,z,`atomic<u32>`,`read_write`)],declarations:N,body:`
  if (selection[selectionOffset] != 0u) {
    atomicMin(&minima[minimaOffset + getRegionPosition(index)], rowOrder[rowOrderOffset + index]);
  }`}),Y(`publish-labels`,{invocationCount:i,bindings:[...$,M(`minima`,z),M(`labels`,l.labels,`u32`,`read_write`)],declarations:N,body:`
  if (selection[selectionOffset] == 0u) {
    labels[labelsOffset + index] = MISSING;
    return;
  }
  labels[labelsOffset + rowOrder[rowOrderOffset + index]] =
    minima[minimaOffset + getRegionPosition(index)];`});let Ce=[[`region-count`,l.regionCount,K,`selection[selectionOffset + 2u]`],[`complete`,l.status?.complete,K,`selection[selectionOffset]`],[`input-incomplete`,l.status?.inputIncomplete,G,`state[stateOffset + INPUT_INCOMPLETE]`],[`invalid-count`,l.status?.invalidCount,G,`state[stateOffset + INVALID_COUNT]`]];for(let[e,t,n,r]of Ce)t&&Y(`publish-${e}`,{invocationCount:1,bindings:[n,M(`result`,t,`u32`,`read_write`)],body:`result[resultOffset] = ${r};`});if(l.status?.candidateOverflow&&Q&&Y(`publish-candidate-overflow`,{invocationCount:1,bindings:[M(`plan`,Q),M(`result`,l.status.candidateOverflow,`u32`,`read_write`)],declarations:j,body:`result[resultOffset] = plan[planOffset + PAIR_OVERFLOW];`}),l.status?.unresolvedCount&&Y(`publish-unresolved-count`,{invocationCount:1,bindings:[G,M(`gainDiagnostics`,P),M(`result`,l.status.unresolvedCount,`u32`,`read_write`)],body:`let inherited = state[stateOffset + UPSTREAM_UNRESOLVED];
  let localCount = state[stateOffset + UNRESOLVED_COUNT] + gainDiagnostics[gainDiagnosticsOffset];
  result[resultOffset] = inherited + min(0xffffffffu - inherited, localCount);`}),l.objective&&B){let t=b(`component-objectives`,`float32`,i),r=b(`total-objective`,`float32`,1);Y(`final-region-extent`,{invocationCount:i,bindings:[...$,W,M(`magnitude`,B,`atomic<u32>`,`read_write`)],declarations:N,body:`
  if (selection[selectionOffset] == 0u) { return; }
  let row = rowOrder[rowOrderOffset + index];
  let originRow = rowOrder[rowOrderOffset + getRegionPosition(index)];
  var maximum = 0u;
  for (var column = 0u; column < COLUMNS; column++) {
    let word = bitcast<u32>(values[valuesOffset + row * COLUMNS + column]);
    let origin = bitcast<u32>(values[valuesOffset + originRow * COLUMNS + column]);
    if (word != origin) {
      maximum = max(maximum, max(word & 0x7fffffffu, origin & 0x7fffffffu));
    }
  }
  if (maximum != 0u) { atomicMax(&magnitude[magnitudeOffset], maximum); }`}),Y(`center-final-regions`,{invocationCount:i,bindings:[...$,M(`magnitude`,B),W,M(`attributes`,w,`f32`,`read_write`)],declarations:N+oe,body:`
  let valid = selection[selectionOffset] != 0u;
  var row = 0u;
  var originRow = 0u;
  if (valid) {
    row = rowOrder[rowOrderOffset + index];
    originRow = rowOrder[rowOrderOffset + getRegionPosition(index)];
  }
  let shift = getScaleShift(magnitude[magnitudeOffset]);
  for (var column = 0u; column < COLUMNS; column++) {
    var difference = 0.0;
    if (valid) {
      let word = bitcast<u32>(values[valuesOffset + row * COLUMNS + column]);
      let origin = bitcast<u32>(values[valuesOffset + originRow * COLUMNS + column]);
      difference = getScaledDifference(word, origin, shift);
    }
    attributes[attributesOffset + index * COLUMNS + column] = difference;
  }`}),Se(`final-`),Y(`component-objectives`,{invocationCount:i,bindings:[K,H,Z,q,J,M(`objectives`,t,`f32`,`read_write`)],declarations:O+k+de,body:`
  var total = 0.0;
  if (selection[selectionOffset] != 0u && roots[rootsOffset + index] == index) {
    let componentPast = subtreeEnds[subtreeEndsOffset + index];
    let cut = selection[selectionOffset + 1u];
    let second = selection[selectionOffset + SECOND_CUT];
    let firstInComponent = cut > index && cut < componentPast;
    let secondInComponent = second > index && second < componentPast;
    for (var column = 0u; column < COLUMNS; column++) {
      if (firstInComponent && secondInComponent) {
        let regions = getPairMoments(index, componentPast, cut, subtreeEnds[subtreeEndsOffset + cut],
          second, subtreeEnds[subtreeEndsOffset + second], column);
        total += regions.firstRegion.squaredDeviations + regions.secondRegion.squaredDeviations +
          regions.remainder.squaredDeviations;
      } else if (firstInComponent || secondInComponent) {
        let position = select(second, cut, firstInComponent);
        let split = getCutMoments(index, componentPast, position, subtreeEnds[subtreeEndsOffset + position], column);
        total += split.subtree.squaredDeviations + split.remainder.squaredDeviations;
      } else {
        total += getRangeMoments(index, componentPast, column).squaredDeviations;
      }
    }
  }
  objectives[objectivesOffset + index] = total;`}),p.push(...new h({id:`${n}-sum-objectives`,operation:`sum`,input:t,output:r}).getCommandNodes(e)),Y(`publish-objective`,{invocationCount:1,bindings:[M(`magnitude`,B),K,M(`total`,r,`f32`),M(`result`,l.objective,`f32`,`read_write`)],declarations:y+ae,body:`
  if (selection[selectionOffset] == 0u) {
    result[resultOffset] = getNaN();
    return;
  }
  let shift = getScaleShift(magnitude[magnitudeOffset]);
  let scale = bitcast<f32>(u32(127 + shift) << 23u);
  result[resultOffset] = (total[totalOffset] * scale) * scale;`})}return p}var F=256,I=10,L=[`complete`,`candidateOverflow`,`inputIncomplete`,`invalidCount`,`unresolvedCount`],R=[`complete`,`overflow`,`candidateOverflow`,`inputIncomplete`,`unresolvedCount`],z=class{id;props;estimatedCommandNodeCount;rowCount;tileLevels;pairCapacity;constructor(t){let a=n(t,[`id`,`forest`,`values`,`columnCount`,`maximumPairCount`,`parameters`,`output`]),f=a.id??`GPURedcapSSDForestCut`;e(f,!!(a.forest&&typeof a.forest==`object`),`forest must be a port map`),e(f,!!(a.output&&typeof a.output==`object`),`output must be a port map`);let p=n(a.forest,[`rowOrder`,`parentPositions`,`subtreeEnds`,`status`]),m=n(a.output,[`labels`,`regionCount`,`objective`,`status`]),h=Object.freeze({...a,forest:Object.freeze({...p,status:p.status?r(f,p.status,R,`forest.status`):void 0}),output:Object.freeze({...m,status:m.status?r(f,m.status,L):void 0})});this.id=f,this.props=h;let g={id:f,contributor:S};c(h.forest.rowOrder,[`uint32`],g,`forest.rowOrder`);let _=h.forest.rowOrder.length,ee=h.columnCount??1;s(f,`forest.rowOrder length`,_,1,C),s(f,`columnCount`,ee,1,32);let te=h.maximumPairCount===void 0?0:h.maximumPairCount;s(f,`maximumPairCount`,te,0,w);let v=_-1;this.pairCapacity=Math.min(te,v*Math.max(0,v-1)/2),this.rowCount=_,this.tileLevels=Math.ceil(Math.log2(Math.ceil(_/16)));for(let[e,t,n,r]of[[`forest.parentPositions`,h.forest.parentPositions,`uint32`,_],[`forest.subtreeEnds`,h.forest.subtreeEnds,`uint32`,_],[`values`,h.values,`float32`,_*ee],[`parameters`,h.parameters,`uint32`,T],[`output.labels`,h.output.labels,`uint32`,_]])c(t,[n],g,e),o(f,e,t,r);let y=this.getOutputViews(),b=this.getInputViews();for(let[e,t]of Object.entries({...b,...y}))t&&e!==`output.labels`&&e!==`values`&&e!==`parameters`&&e!==`forest.rowOrder`&&e!==`forest.parentPositions`&&e!==`forest.subtreeEnds`&&(c(t,[e===`output.objective`?`float32`:`uint32`],g,e),o(f,e,t,1));i(f,y,{separateDispatches:!0}),u(f,y,b);let x=1+Math.max(1,Math.ceil(Math.log2(_)/Math.log2(F))),E=1+Math.max(1,Math.ceil(Math.log2(Math.max(1,this.pairCapacity))/Math.log2(F))),ne=Object.values(y).filter(Boolean).length-1;this.estimatedCommandNodeCount=I+d(_)+this.tileLevels+ne+Number(!!h.forest.status?.unresolvedCount)+2*x+Number(this.pairCapacity>0||!!h.output.status?.candidateOverflow)+(this.pairCapacity>0?17+3*E:0)+(h.output.objective?4+this.tileLevels+x:0),l(f,this.estimatedCommandNodeCount)}getInputViews(){let{forest:e,parameters:t,values:n}=this.props;return{"forest.rowOrder":e.rowOrder,"forest.parentPositions":e.parentPositions,"forest.subtreeEnds":e.subtreeEnds,"forest.status.complete":e.status?.complete,"forest.status.overflow":e.status?.overflow,"forest.status.candidateOverflow":e.status?.candidateOverflow,"forest.status.inputIncomplete":e.status?.inputIncomplete,"forest.status.unresolvedCount":e.status?.unresolvedCount,parameters:t,values:n}}getOutputViews(){let{output:e}=this.props;return{"output.labels":e.labels,"output.regionCount":e.regionCount,"output.objective":e.objective,"output.status.complete":e.status?.complete,"output.status.candidateOverflow":e.status?.candidateOverflow,"output.status.inputIncomplete":e.status?.inputIncomplete,"output.status.invalidCount":e.status?.invalidCount,"output.status.unresolvedCount":e.status?.unresolvedCount}}getCommandNodes(e){let{id:t,props:n,rowCount:r,tileLevels:i,pairCapacity:o}=this,s=n.columnCount??1;return p(e,t,n,{"row scratch":4*r,"normalized attributes":4*r*s,"tile moments":16*2**i*s,...o>0?{"pair candidate keys":8*o}:{}}),a(t,e,[...Object.values(this.getInputViews()),...Object.values(this.getOutputViews())]),P(e,t,n,r,s,i,o)}};export{b as a,E as i,C as n,x as o,T as r,z as t};