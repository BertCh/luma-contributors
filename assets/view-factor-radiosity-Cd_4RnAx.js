import{l as e}from"./raster-grid-004g_EJ0.js";import{D as t,M as n,N as r,O as i,P as a,_ as o,j as s,v as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as u,t as d}from"./philox-random-CF1QEW4n.js";import{d as f,n as p,t as m}from"./construction-snapshot-DoJVhTks.js";import{i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as g}from"./raster-storage-preflight-7PdhsIKy.js";import{t as _}from"./gpu-adaptive-spmv-CxIjffgn.js";import{t as v}from"./gpu-reduction-3lRYdrui.js";import{r as y}from"./analysis-validation-error-CvcPbFHS.js";import{d as b,o as x,s as S,t as C,u as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as T,r as E}from"./wgsl-common-BKrfDSni.js";import{t as D}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{n as O}from"./uint64-wgsl-j3I60ZlC.js";import{b as k}from"./spatial-context-DmS4L1rK.js";import{t as A}from"./gpu-scan-DYqXBYCv.js";import{t as j}from"./gpu-sort-DJW-ayr2.js";import{t as M}from"./binary-search-wgsl-KqEjkes6.js";import{t as N}from"./raster-band-CkYV6eRc.js";import{t as P}from"./gpu-raster-grid-Czdi1kaA.js";import{A as F,C as I,M as L,N as R,S as ee,V as z,h as te,w as B}from"./pointer-overlay-BrluZLp7.js";import{n as ne}from"./define-run-CmSjKmXo.js";import{t as V}from"./kernel-C81WZCjN.js";import{t as H}from"./bands-B1XJ904f.js";import{Xs as U}from"./entry-preview-BpX85BBF.js";var W=`gpu-view-factor-hits`,re=`gpu-radiosity-solve`,ie=65534,ae=8192,G=4194304,oe=4096,se=8*G,ce=1e-12,le=0xe8d4a51000,ue=0xe8d4a51000,de=d.viewFactorRays.id;function fe(e,t={}){let n=t.seed??0;o(W,`seed`,n,0,4294967295);let[r,i]=ge(W,e),[a,s]=pe(W,t),c=new Uint32Array(Float32Array.of(0,r,i,a,s).buffer);return c[0]=n,c}function pe(e,t){let n=Math.fround(t.scale??1),r=Math.fround(t.noDataValue??NaN);return y(e,Number.isFinite(n)&&Math.abs(n)>=2**-126,`elevation.scale must be a normal, finite, nonzero float32`),y(e,Number.isFinite(Math.fround(t.offset??0)),`elevation.offset must be finite in float32`),y(e,Number.isFinite(r)||Number.isNaN(r),`elevation.noDataValue must be finite in float32 or NaN`),[n,r]}var me=`
fn cellSizes() -> vec2f {
  return vec2f(bitcast<f32>(parameters[parametersOffset + 1u]),
    bitcast<f32>(parameters[parametersOffset + 2u]));
}

fn elevationScale() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 3u]);
}

fn rawNoDataBits() -> u32 {
  return parameters[parametersOffset + 4u];
}
`;function he(e=1e-5){let t=Math.fround(e);return y(re,Number.isFinite(t)&&e>=0,`tolerance must be nonnegative and finite in float32`),Float32Array.of(t)}function ge(t,n){let{georeference:r}=e(t,{grid:n,localOrigin:[n.affine[2],n.affine[5]]});y(t,n.affine[1]===0&&n.affine[3]===0,`grid.affine must be axis-aligned in uniform native units`);let i=Math.fround(r.cellSize[0]),a=Math.fround(r.cellSize[1]);return y(t,[i,a].every(e=>e>=Math.fround(1e-12)&&e<=999999995904),`grid.affine cell sizes must lie in [${ce}, ${le}] in float32`),[i,a]}var _e=`
override WIDTH: u32;
override HEIGHT: u32;
override ELEMENTS_PER_CELL: u32;
${T}

struct Facet {
  cell: vec2i,
  face: u32,
  normalSign: i32,
  bottomRaw: u32,
  rise: f32,
}

fn cellIndex(cell: vec2i) -> u32 {
  return u32(cell.y) * WIDTH + u32(cell.x);
}

fn insideGrid(cell: vec2i) -> bool {
  return all(cell >= vec2i(0)) && cell.x < i32(WIDTH) && cell.y < i32(HEIGHT);
}

fn heightWordAt(cell: vec2i) -> u32 {
  return elevations[elevationsOffset + cellIndex(cell)];
}

fn isFiniteHeight(word: u32) -> bool {
  return (word & 0x7fffffffu) < 0x7f800000u;
}

// Scales a small raw float32 word by 2^126 without subnormal arithmetic operands.
fn normalizeSmallHeight(word: u32) -> f32 {
  let exponent = (word >> 23u) & 0xffu;
  let significand = (word & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let magnitude = ldexp(f32(significand), i32(max(exponent, 1u)) - 24);
  return select(magnitude, -magnitude, (word & 0x80000000u) != 0u);
}

fn heightDifference(firstWord: u32, secondWord: u32, scale: f32) -> f32 {
  if (firstWord == secondWord) { return 0.0; }
  // Below 2^-102, adjacent raw floats can be separated by a subnormal distance.
  // With |scale| >= 1, normalize the subtraction and use the remaining normal scale.
  if ((max(firstWord & 0x7fffffffu, secondWord & 0x7fffffffu) < 0x0c800000u) &&
      abs(scale) >= 1.0) {
    let difference = normalizeSmallHeight(firstWord) - normalizeSmallHeight(secondWord);
    return difference * ldexp(scale, -126);
  }
  let first = bitcast<f32>(firstWord);
  let second = bitcast<f32>(secondWord);
  let difference = first - second;
  if (isFiniteFloat(difference)) { return difference * scale; }
  // A raw subtraction can overflow across zero. The preparation pass has
  // already bounded both products, which cannot cancel across zero.
  return first * scale - second * scale;
}

fn getFacet(element: u32, scale: f32) -> Facet {
  let sourceCell = element / ELEMENTS_PER_CELL;
  let face = element % ELEMENTS_PER_CELL;
  let cell = vec2i(i32(sourceCell % WIDTH), i32(sourceCell / WIDTH));
  let firstHeight = heightWordAt(cell);
  var facet = Facet(cell, face, 0, firstHeight, 0.0);
  if (!isFiniteHeight(firstHeight)) { return facet; }
  if (face == 0u) {
    facet.normalSign = 1;
    return facet;
  }
  let neighbor = cell + select(vec2i(0, 1), vec2i(1, 0), face == 1u);
  if (!insideGrid(neighbor)) { return facet; }
  let secondHeight = heightWordAt(neighbor);
  if (!isFiniteHeight(secondHeight)) { return facet; }
  let difference = heightDifference(firstHeight, secondHeight, scale);
  if (difference == 0.0) { return facet; }

  // The starting DDA cell is the lower column. The emitting face is on its near edge.
  facet.normalSign = select(-1, 1, difference > 0.0);
  facet.cell = select(cell, neighbor, facet.normalSign > 0);
  facet.bottomRaw = select(firstHeight, secondHeight, difference > 0.0);
  facet.rise = abs(difference);
  return facet;
}
`,ve=`
override ELEMENT_COUNT: u32;
override SAMPLES_PER_ELEMENT: u32;
const OUTCOME_COUNT: u32 = 4u;

fn sortKey(element: u32, outcome: u32) -> u32 {
  return element * (ELEMENT_COUNT + OUTCOME_COUNT) + outcome;
}
`,ye=`
${_e}
${ve}
${u}
override MAXIMUM_RAY_CELLS: u32;
const RAY_PURPOSE: u32 = ${de}u;
// Under the cell-size and sampling bounds, at least one axis crosses the full
// 4096-cell traversal budget in less than 1e20 distance units.
const NO_AXIS_CROSSING_DISTANCE: f32 = 1e30;

fn boundaryDistance(fraction: f32, velocity: f32) -> f32 {
  if (abs(velocity) < 1.0 / NO_AXIS_CROSSING_DISTANCE) { return NO_AXIS_CROSSING_DISTANCE; }
  return select(-fraction, 1.0 - fraction, velocity > 0.0) / velocity;
}

fn traceFacetRay(facet: Facet, sampleIndex: u32, element: u32, scale: f32) -> u32 {
  let sky = ELEMENT_COUNT;
  let belowHorizon = ELEMENT_COUNT + 1u;
  let unresolved = ELEMENT_COUNT + 2u;
  let inactiveSlot = ELEMENT_COUNT + 3u;
  if (facet.normalSign == 0) { return inactiveSlot; }

  let seed = parameters[parametersOffset];
  let random = philox4x32(vec4u(element, sampleIndex, 0u, 0u), vec2u(seed, RAY_PURPOSE));
  let position = vec2f(philoxOpenUnitFloat(random.x), philoxOpenUnitFloat(random.y));
  let diskRadiusSquared = philoxOpenUnitFloat(random.z);
  let azimuth = 6.283185307179586 * philoxOpenUnitFloat(random.w);
  let diskRadius = sqrt(diskRadiusSquared);
  let tangent = diskRadius * vec2f(cos(azimuth), sin(azimuth));
  let normal = sqrt(1.0 - diskRadiusSquared) * f32(facet.normalSign);

  var origin = position;
  var rise = 0.0;
  var direction = vec3f(tangent, normal);
  if (facet.face == 1u) {
    origin = vec2f(select(0.0, 1.0, facet.normalSign < 0), position.x);
    rise = position.y * facet.rise;
    direction = vec3f(normal, tangent.x, tangent.y);
  } else if (facet.face == 2u) {
    origin = vec2f(position.x, select(0.0, 1.0, facet.normalSign < 0));
    rise = position.y * facet.rise;
    direction = vec3f(tangent.x, normal, tangent.y);
  }

  let velocity = direction.xy / cellSizes();
  let step = select(vec2i(-1), vec2i(1), velocity > vec2f(0.0));
  var nextBoundary = vec2f(boundaryDistance(origin.x, velocity.x),
    boundaryDistance(origin.y, velocity.y));
  let boundarySpacing = vec2f(boundaryDistance(0.5, velocity.x),
    boundaryDistance(0.5, velocity.y)) * 2.0;
  var cell = facet.cell;
  var cellHeight = facet.bottomRaw;

  // contract-allow: single-invocation ray DDA bounded by GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS
  for (var visited = 0u; visited < MAXIMUM_RAY_CELLS; visited++) {
    let advanceColumn = nextBoundary.x <= nextBoundary.y;
    let distance = min(nextBoundary.x, nextBoundary.y);
    let boundaryHeight = rise + direction.z * distance;
    // Compare relative heights so a common vertical datum offset cancels exactly.
    // A descending ray can strike the upward-facing top before crossing the next edge.
    if (direction.z < 0.0 && boundaryHeight <= heightDifference(cellHeight, facet.bottomRaw, scale)) {
      return cellIndex(cell) * ELEMENTS_PER_CELL;
    }
    let nextCell = cell + select(vec2i(0, step.y), vec2i(step.x, 0), advanceColumn);
    if (!insideGrid(nextCell)) { return select(sky, belowHorizon, direction.z < 0.0); }

    let nextHeight = heightWordAt(nextCell);
    if (!isFiniteHeight(nextHeight)) { return unresolved; }
    if (heightDifference(nextHeight, cellHeight, scale) > 0.0 &&
        boundaryHeight <= heightDifference(nextHeight, facet.bottomRaw, scale)) {
      if (ELEMENTS_PER_CELL == 1u) { return unresolved; }
      let edgeOwner = min(cellIndex(cell), cellIndex(nextCell));
      return edgeOwner * ELEMENTS_PER_CELL + select(2u, 1u, advanceColumn);
    }
    cell = nextCell;
    cellHeight = nextHeight;
    if (advanceColumn) {
      nextBoundary.x += boundarySpacing.x;
    } else {
      nextBoundary.y += boundarySpacing.y;
    }
  }
  return unresolved;
}
`,be=`
  if (index == ELEMENT_COUNT) {
    requiredRows[requiredRowsOffset + index] = 0u;
    return;
  }
  let base = index * SAMPLES_PER_ELEMENT;
  let first = base;
  let skyStart = lowerBoundSortedKeys(first, base + SAMPLES_PER_ELEMENT, sortKey(index, ELEMENT_COUNT));
  let skyEnd = lowerBoundSortedKeys(skyStart, base + SAMPLES_PER_ELEMENT, sortKey(index, ELEMENT_COUNT + 1u));
  let belowHorizonEnd = lowerBoundSortedKeys(skyEnd, base + SAMPLES_PER_ELEMENT, sortKey(index, ELEMENT_COUNT + 2u));
  let unresolvedEnd = lowerBoundSortedKeys(belowHorizonEnd, base + SAMPLES_PER_ELEMENT, sortKey(index, ELEMENT_COUNT + 3u));
  var count = 0u;
  var previous = 0xffffffffu;
  // contract-allow: single-invocation sorted sample fold bounded by GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT
  for (var cursor = first; cursor < skyStart; cursor++) {
    let key = sortedKeys[sortedKeysOffset + cursor];
    count += u32(key != previous);
    previous = key;
  }
  requiredRows[requiredRowsOffset + index] = count;
  unresolvedRows[unresolvedRowsOffset + index] = unresolvedEnd - belowHorizonEnd;
  let inactiveSlot = unresolvedEnd == base;
  skyFraction[skyFractionOffset + index] = select(f32(skyEnd - skyStart) / f32(SAMPLES_PER_ELEMENT),
    getNaN(), inactiveSlot);
  belowHorizonEscapeFraction[belowHorizonEscapeFractionOffset + index] =
    select(f32(belowHorizonEnd - skyEnd) / f32(SAMPLES_PER_ELEMENT), getNaN(), inactiveSlot);
  escapedSamples[escapedSamplesOffset + index] =
    select(belowHorizonEnd - skyStart, 0xffffffffu, inactiveSlot);
`;function xe(e){return`
  let firstRequired = requiredOffsets[requiredOffsetsOffset + index];
  let lastRequired = requiredOffsets[requiredOffsetsOffset + index + 1u];
  let first = min(firstRequired, CAPACITY);
  let last = min(lastRequired, CAPACITY);
  let escaped = escapedSamples[escapedSamplesOffset + index];
  let usableFacet = escaped != 0xffffffffu;
  validity[validityOffset + index] = u32(usableFacet && lastRequired - firstRequired == last - first &&
    unresolvedRows[unresolvedRowsOffset + index] == 0u);
  if (!usableFacet) {
    rowSum[rowSumOffset + index] = getNaN();
    return;
  }
  var keptSamples = escaped;
  ${e?`
  var cursor = index * SAMPLES_PER_ELEMENT;
  let end = cursor + SAMPLES_PER_ELEMENT;
  let rowKey = sortKey(index, 0u);
  // contract-allow: single-invocation CSR row publication bounded by GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT
  for (var slot = first; slot < last; slot++) {
    let key = sortedKeys[sortedKeysOffset + cursor];
    let after = upperBoundSortedKeys(cursor, end, key);
    let hitSamples = after - cursor;
    targets[targetsOffset + slot] = key - rowKey;
    weights[weightsOffset + slot] = f32(hitSamples) / f32(SAMPLES_PER_ELEMENT);
    keptSamples += hitSamples;
    cursor = after;
  }
  `:``}
  rowSum[rowSumOffset + index] = f32(keptSamples) / f32(SAMPLES_PER_ELEMENT);
  `}var Se=M(`targets`),Ce=`
  let first = offsets[offsetsOffset + index];
  let last = offsets[offsetsOffset + index + 1u];
  let sourceArea = area[areaOffset + index];
  var maximumError = 0.0;
  // contract-allow: single-invocation reciprocity fold bounded by GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT
  for (var slot = first; slot < last; slot++) {
    let targetElement = targets[targetsOffset + slot];
    let reverseStart = offsets[offsetsOffset + targetElement];
    let reverseEnd = offsets[offsetsOffset + targetElement + 1u];
    let reverseSlot = lowerBoundTargets(reverseStart, reverseEnd, index);
    var reverse = 0.0;
    if (reverseSlot < reverseEnd && targets[targetsOffset + reverseSlot] == index) {
      reverse = weights[weightsOffset + reverseSlot];
    }
    let difference = abs(sourceArea * weights[weightsOffset + slot] - area[areaOffset + targetElement] * reverse);
    maximumError = max(maximumError, difference);
  }
  reciprocityError[reciprocityErrorOffset + index] = maximumError;
`,K=`GPUViewFactorHits`;function we(e,t,n,r){let{width:a,height:o,elementCount:s,elementsPerCell:c,samplesPerElement:l,capacity:u,maximumRayCells:d,elevation:p,parameters:m,output:h}=n,{status:g}=h,_=a*o,y=s*l,x=f(e,`${t}-elevations`,`uint32`,_),C=f(e,`${t}-invalid-rows`,`uint32`,_),D=f(e,`${t}-ray-keys`,`uint32`,y),O=f(e,`${t}-ray-payload`,`uint32`,y),k=f(e,`${t}-sorted-keys`,`uint32`,y),N=f(e,`${t}-sorted-payload`,`uint32`,y),P=f(e,`${t}-required-rows`,`uint32`,s+1),F=f(e,`${t}-required-offsets`,`uint32`,s+1),I=f(e,`${t}-unresolved-rows`,`uint32`,s),L=f(e,`${t}-escaped-samples`,`uint32`,s),R={WIDTH:a,HEIGHT:o,ELEMENTS_PER_CELL:c},ee={ELEMENT_COUNT:s,SAMPLES_PER_ELEMENT:l},z=new j({id:`${t}-sort-rays`,keys:D,values:O,outputKeys:k,outputValues:N,algorithm:`radix`,keyBits:Math.ceil(Math.log2(s*(s+4)))}).getCommandNodes(e),te=new A({id:`${t}-scan-rows`,input:P,output:F}).getCommandNodes(e),B=new v({id:`${t}-sum-invalid`,input:C,output:g.invalidCount,operation:`sum`}).getCommandNodes(e),ne=new v({id:`${t}-sum-unresolved`,input:I,output:g.unresolvedCount,operation:`sum`}).getCommandNodes(e);i(t,`sort, scan and reduction command node count`,z.length+te.length+B.length+ne.length,r);let V=u>0,H=M(`sortedKeys`),U={count:`min(required, CAPACITY)`,requiredCount:`required`,overflow:`u32(overflowed)`,complete:`u32(!overflowed && invalidCount[invalidCountOffset] == 0u && unresolvedCount[unresolvedCountOffset] == 0u)`,approximation:`1u`},W=Object.keys(U);return[S(e,{id:`${t}-prepare-dsm`,operation:K,invocationCount:_,bindings:[{...b(`raw`,p.storage.values),type:`u32`},b(`parameters`,m),b(`elevations`,x,`read_write`),b(`invalidRows`,C,`read_write`),...p.validity?[b(`inputValidity`,p.validity)]:[]],declarations:`${T}${me}
const MINIMUM_CELL_SIZE: f32 = ${w(ce)};
const MAXIMUM_CELL_SIZE: f32 = ${w(le)};
const MAXIMUM_ELEVATION: f32 = ${w(ue)};`,body:`
  let rawBits = raw[rawOffset + index];
  let rawMagnitude = rawBits & 0x7fffffffu;
  let sizes = cellSizes();
  let scale = elevationScale();
  let scaleBits = bitcast<u32>(scale) & 0x7fffffffu;
  let noDataBits = rawNoDataBits();
  let noDataMagnitude = noDataBits & 0x7fffffffu;
  var valid = isFiniteFloat(sizes.x) && isFiniteFloat(sizes.y) &&
    all(sizes >= vec2f(MINIMUM_CELL_SIZE)) && all(sizes <= vec2f(MAXIMUM_CELL_SIZE)) &&
    scaleBits >= 0x00800000u && scaleBits < 0x7f800000u && noDataMagnitude != 0x7f800000u &&
    rawMagnitude < 0x7f800000u
    ${p.validity?`&& inputValidity[inputValidityOffset + index] != 0u`:``};
  if (valid && noDataMagnitude < 0x7f800000u) {
    // Compare the stored words so a subnormal sentinel cannot match zero on an FTZ adapter.
    valid = rawBits != noDataBits && (noDataMagnitude != 0u || rawMagnitude != 0u);
  }
  if (valid) {
    let scaledHeight = bitcast<f32>(rawBits) * scale;
    valid = isFiniteFloat(scaledHeight) && abs(scaledHeight) <= MAXIMUM_ELEVATION;
  }
  // Store raw heights. Applying the scale before subtraction could erase a real wall.
  elevations[elevationsOffset + index] = select(0x7fc00000u, rawBits, valid);
  invalidRows[invalidRowsOffset + index] = u32(!valid);`}),...B,S(e,{id:`${t}-element-area`,operation:K,invocationCount:s,bindings:[b(`parameters`,m),b(`elevations`,x),b(`area`,h.area,`read_write`)],declarations:`${me}${_e}`,constants:R,body:`
  let facet = getFacet(index, elevationScale());
  if (facet.normalSign == 0) {
    area[areaOffset + index] = 0.0;
    return;
  }
  let sizes = cellSizes();
  let columnSize = sizes.x;
  let rowSize = sizes.y;
  var facetArea = columnSize * rowSize;
  if (facet.face != 0u) {
    facetArea = facet.rise * select(columnSize, rowSize, facet.face == 1u);
  }
  area[areaOffset + index] = facetArea;`}),S(e,{id:`${t}-trace-rays`,operation:K,invocationCount:y,bindings:[b(`elevations`,x),b(`parameters`,m),b(`keys`,D,`read_write`),b(`payload`,O,`read_write`)],declarations:`${me}${ye}`,constants:{...R,...ee,MAXIMUM_RAY_CELLS:d},body:`
  let element = index / SAMPLES_PER_ELEMENT;
  let scale = elevationScale();
  let outcome = traceFacetRay(getFacet(element, scale), index % SAMPLES_PER_ELEMENT, element, scale);
  keys[keysOffset + index] = sortKey(element, outcome);
  payload[payloadOffset + index] = index;`}),...z,S(e,{id:`${t}-count-hits`,operation:K,invocationCount:s+1,bindings:[b(`sortedKeys`,k),b(`requiredRows`,P,`read_write`),b(`unresolvedRows`,I,`read_write`),b(`escapedSamples`,L,`read_write`),b(`skyFraction`,h.skyFraction,`read_write`),b(`belowHorizonEscapeFraction`,h.belowHorizonEscapeFraction,`read_write`)],declarations:`${ve}${E}\n${H}`,constants:ee,body:be}),...te,...ne,S(e,{id:`${t}-publish-offsets`,operation:K,invocationCount:s+1,bindings:[b(`requiredOffsets`,F),b(`offsets`,h.offsets,`read_write`)],declarations:`override CAPACITY: u32;`,constants:{CAPACITY:u},body:`offsets[offsetsOffset + index] = min(requiredOffsets[requiredOffsetsOffset + index], CAPACITY);`}),S(e,{id:`${t}-publish-hits`,operation:K,invocationCount:s,bindings:[b(`requiredOffsets`,F),b(`escapedSamples`,L),b(`unresolvedRows`,I),b(`rowSum`,h.rowSum,`read_write`),b(`validity`,h.validity,`read_write`),...V?[b(`sortedKeys`,k),b(`targets`,h.targets,`read_write`),b(`weights`,h.weights,`read_write`)]:[]],declarations:`override CAPACITY: u32;
${E}
${ve}
${V?H:``}`,constants:{CAPACITY:u,SAMPLES_PER_ELEMENT:l,...V?{ELEMENT_COUNT:s}:{}},body:xe(V)}),S(e,{id:`${t}-reciprocity`,operation:K,invocationCount:s,bindings:[b(`reciprocityError`,h.reciprocityError,`read_write`),...V?[b(`offsets`,h.offsets),b(`area`,h.area),b(`targets`,h.targets),b(`weights`,h.weights)]:[]],declarations:V?Se:``,body:V?Ce:`reciprocityError[reciprocityErrorOffset + index] = 0.0;`}),S(e,{id:`${t}-publish-status`,operation:K,invocationCount:1,bindings:[b(`requiredOffsets`,F),b(`invalidCount`,g.invalidCount),b(`unresolvedCount`,g.unresolvedCount),...W.map(e=>b(e,g[e],`read_write`))],declarations:`override ELEMENT_COUNT: u32; override CAPACITY: u32;`,constants:{ELEMENT_COUNT:s,CAPACITY:u},body:`
  let required = requiredOffsets[requiredOffsetsOffset + ELEMENT_COUNT];
  let overflowed = required > CAPACITY;
  ${W.map(e=>`${e}[${e}Offset] = ${U[e]};`).join(`
  `)}`})]}function q(e,t,n,i,a){s(n,[i],{id:e,contributor:e},t),a!==void 0&&r(e,t,n,a)}function Te(e,t,r){y(e,t!=null,`output.status must be supplied`),n(e,t,r,e=>`output.status.${String(e)} is unsupported`);let i=m(t,r);for(let t of r){let n=i[t];y(e,n!=null,`output.status.${t} must be one packed uint32 row`),q(e,`output.status.${t}`,n,`uint32`,1)}return i}var Ee=[`count`,`requiredCount`,`overflow`,`unresolvedCount`,`invalidCount`,`complete`,`approximation`],De=128,Oe=class{id;elementCount;estimatedCommandNodeCount=136;plan;constructor(e){let t=p(e,[`id`,`grid`,`spatialContext`,`cellSizeMode`,`elevation`,`parameters`,`samplesPerElement`,`includeWalls`,`maximumRayCells`,`maximumVisibilityBytes`,`output`]),n=t.id??`gpu-view-factor-hits`;this.id=n,k(n,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),y(n,t.cellSizeMode===void 0||t.cellSizeMode===`uniform`,`cellSizeMode must be 'uniform'`),y(n,t.grid!=null,`grid must be supplied`);let r=p(t.grid,[`width`,`height`,`affine`,`pixelInterpretation`]);y(n,Array.isArray(r.affine)&&r.affine.length===6,`grid.affine must contain six finite values`);let{affine:s}=r,u={...r,affine:[s[0],s[1],s[2],s[3],s[4],s[5]]};ge(n,u);let{width:d,height:f}=u,m=t.includeWalls===void 0||t.includeWalls;y(n,typeof m==`boolean`,`includeWalls must be boolean`);let g=m?3:1,_=d*f*g;this.elementCount=_,i(n,`elementCount`,_,ie,`GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT`);let{samplesPerElement:v,parameters:b}=t;o(n,`samplesPerElement`,v,1,ae,`GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT`),i(n,`elementCount * samplesPerElement`,_*v,G,`GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT`);let x=t.maximumRayCells??Math.min(d+f,4096);o(n,`maximumRayCells`,x,1,oe,`GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS`),o(n,`maximumVisibilityBytes`,t.maximumVisibilityBytes,0,se,`GPU_VIEW_FACTOR_MAXIMUM_VISIBILITY_BYTES`),y(n,t.elevation!=null,`elevation must be a packed float32 buffer band`);let S=p(t.elevation,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);y(n,S.format===`float32`&&S.storage?.kind===`buffer`,`elevation must be a packed float32 buffer band`);let C={...S,storage:p(S.storage,[`kind`,`values`])};q(n,`elevation.storage.values`,C.storage.values,`float32`,d*f),C.validity!==void 0&&q(n,`elevation.validity`,C.validity,`uint32`,d*f),pe(n,C),q(n,`parameters`,b,`uint32`,5),y(n,t.output!=null,`output must be supplied`);let w=p(t.output,[`offsets`,`targets`,`weights`,`area`,`skyFraction`,`belowHorizonEscapeFraction`,`rowSum`,`reciprocityError`,`validity`,`status`]),T=Te(n,w.status,Ee),E={...w,status:T};q(n,`output.offsets`,E.offsets,`uint32`,_+1),q(n,`output.targets`,E.targets,`uint32`),i(n,`output.targets capacity`,E.targets.length,G,`GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT`),q(n,`output.weights`,E.weights,`float32`,E.targets.length),q(n,`output.validity`,E.validity,`uint32`,_);for(let e of[`area`,`skyFraction`,`belowHorizonEscapeFraction`,`rowSum`,`reciprocityError`])q(n,`output.${e}`,E[e],`float32`,_);let D=Math.min(E.targets.length,Math.floor(t.maximumVisibilityBytes/8)),{status:O,...A}=E,j={...A,...O};h(n,j,{strictAlignedBindings:!0}),l(n,j,{"elevation.storage.values":C.storage.values,"elevation.validity":C.validity,parameters:b}),D>0&&a(n,{"output.reciprocityError":E.reciprocityError},{"output.offsets":E.offsets,"output.area":E.area,"output.targets":E.targets,"output.weights":E.weights}),a(n,{"output.status.count":T.count,"output.status.requiredCount":T.requiredCount,"output.status.overflow":T.overflow,"output.status.complete":T.complete,"output.status.approximation":T.approximation},{"output.status.invalidCount":T.invalidCount,"output.status.unresolvedCount":T.unresolvedCount}),c(n,this.estimatedCommandNodeCount),this.plan={width:d,height:f,elementCount:_,elementsPerCell:g,samplesPerElement:v,maximumRayCells:x,capacity:D,elevation:C,parameters:b,output:E}}getCommandNodes(e){let{elevation:n,parameters:r,output:i,elementCount:a,samplesPerElement:o}=this.plan,{status:s,...c}=i,l=[n.storage.values,n.validity,r,...Object.values(c),...Object.values(s)];return t(this.id,e,l),g(e,this.id,l.filter(e=>e?.length!==0),{"ray sort column":4*a*o,"CSR count and offset column":4*(a+1)}),we(e,this.id,this.plan,De)}},J=`
const RUNNING: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const CONVERGED: u32 = 2u;
const LIMIT_REACHED: u32 = 3u;
const RESIDUAL_BITS: u32 = 4u;
const INPUT_INCOMPLETE: u32 = 5u;
const USABLE: u32 = 6u;
const NONFINITE_RESIDUAL: u32 = 0x7f800000u;
`,ke=2**30,Ae=`
${T}
${O}
override ELEMENT_COUNT: u32;
override CAPACITY: u32;
const MAXIMUM_ROW_HITS: u32 = ${ae}u;
const MAXIMUM_ROW_SUM: f32 = 1.0005;
const MAXIMUM_ROW_SUM_UNITS: u32 = ${Math.floor(1.0005*ke)}u;

// Round each nonnegative term up to units of 2^-30. Inspect tiny values by bits so the
// upper bound also covers subnormal inputs on devices that flush float32 arithmetic.
fn upperRowSumUnits(value: f32) -> u32 {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  if (magnitude < 0x30800000u) { return u32(magnitude != 0u); }
  return u32(ceil(value * ${ke}.0));
}
`;function je(e){return`
  if (certificate[certificateOffset] != 1u) {
    invalidRows[invalidRowsOffset + index] = 0u;
    return;
  }
  let first = offsets[offsetsOffset + index];
  let last = offsets[offsetsOffset + index + 1u];
  let usableElement = hitValidity[hitValidityOffset + index] != 0u;
  let source = materials[materialsOffset + 2u * index];
  let albedo = materials[materialsOffset + 2u * index + 1u];

  var valid = (index != 0u || first == 0u) && first <= last && last <= CAPACITY &&
    last - first <= MAXIMUM_ROW_HITS;
  if (!usableElement) {
    valid = valid && first == last;
  } else {
    valid = valid && isFiniteFloat(source) && bitcast<u32>(source) <= 0x80000000u &&
      isFiniteFloat(albedo) && bitcast<u32>(albedo) <= 0x80000000u && albedo < 1.0;
  }
  ${e?`
  if (valid && usableElement) {
    var upperSum = 0u;
    var previous = 0u;
    // contract-allow: single-invocation validation bounded by GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT
    for (var slot = first; slot < last; slot++) {
      let targetElement = targets[targetsOffset + slot];
      let weight = weights[weightsOffset + slot];
      let weightBits = bitcast<u32>(weight);
      let negativeWeight = weightBits > 0x80000000u;
      if (targetElement >= ELEMENT_COUNT || (slot > first && targetElement <= previous) ||
          !isFiniteFloat(weight) || negativeWeight || weight > MAXIMUM_ROW_SUM) {
        valid = false;
        break;
      }
      if (hitValidity[hitValidityOffset + targetElement] == 0u) {
        valid = false;
        break;
      }
      previous = targetElement;
      upperSum += upperRowSumUnits(weight);
      if (upperSum > MAXIMUM_ROW_SUM_UNITS) {
        valid = false;
        break;
      }
    }
    // All admitted integer products are below 2^61, so the high word tests the 2^60 bound exactly.
    valid = valid && multiplyUint32Wide(upperRowSumUnits(albedo), upperSum).x < 0x10000000u;
  }`:``}
  invalidRows[invalidRowsOffset + index] = u32(!valid);
  materials[materialsOffset + 2u * index] = select(-1.0, source, valid && usableElement);
  materials[materialsOffset + 2u * index + 1u] = select(0.0, albedo, valid && usableElement);
  `}var Me=`
${J}
${T}
${D}
`;function Ne(e){return`
  let source = materials[materialsOffset + 2u * index];
  if (source < 0.0) {
    candidate[candidateOffset + index] = 0.0;
    residualRows[residualRowsOffset + index] = 0u;
    return;
  }

  var reflected = 0.0;
  ${e?`
  let albedo = materials[materialsOffset + 2u * index + 1u];
  if (albedo != 0.0) {
    reflected = albedo * incoming[incomingOffset + index];
  }`:``}
  let next = source + reflected;
  candidate[candidateOffset + index] = next;
  if (!isFiniteFloat(next)) {
    residualRows[residualRowsOffset + index] = NONFINITE_RESIDUAL;
    return;
  }
  // E, reflected exchange and the current iterate are nonnegative. Cancel the
  // larger positive term against the iterate first so an arbitrarily smaller
  // normal term survives. Equal magnitudes can return the remainder directly.
  let current = estimate[estimateOffset + index];
  let sourceBits = bitcast<u32>(source) & 0x7fffffffu;
  let reflectedBits = bitcast<u32>(reflected) & 0x7fffffffu;
  let largerBits = max(sourceBits, reflectedBits);
  let smallerBits = min(sourceBits, reflectedBits);
  if (largerBits == (bitcast<u32>(current) & 0x7fffffffu)) {
    residualRows[residualRowsOffset + index] = smallerBits;
    return;
  }
  let largerTerm = bitcast<f32>(largerBits);
  let smallerTerm = bitcast<f32>(smallerBits);
  let difference = largerTerm - current;
  let differenceRoundingError = getAdditionRoundingError(largerTerm, -current, difference);
  let residual = abs((difference + smallerTerm) + differenceRoundingError);
  residualRows[residualRowsOffset + index] = select(NONFINITE_RESIDUAL, bitcast<u32>(residual),
    isFiniteFloat(residual));
  `}var Y=`GPURadiositySolve`,X=256,Pe=4096;function Fe(e){return Math.ceil(e/Pe)}function Ie(e){let t=[];for(let n=e;t.push([n,X]),!(n<=X);n=Math.ceil(n/X));return t.push([1,X]),t}function Le(e,t,n,r){let{hits:i,emission:a,reflectance:o,parameters:s,maximumIterations:c,output:l}=n,{status:u}=l,d=i.targets.length,p=d>0,m=f(e,`${t}-materials`,`float32x2`,r),h=f(e,`${t}-invalid-rows`,`uint32`,r),g=f(e,`${t}-first-estimate`,`float32`,r),w=f(e,`${t}-second-estimate`,`float32`,r),D=f(e,`${t}-residual-rows`,`uint32`,r),O=f(e,`${t}-maximum-residual`,`uint32`,1),k=f(e,`${t}-control`,`uint32`,7),A=p?f(e,`${t}-incoming`,`float32`,r):void 0,j=A?[g,w].map((e,n)=>new _({id:`${t}-spmv-${n}`,rowOffsets:i.offsets,columnIndices:i.targets,values:i.weights,columns:r,vector:e,output:A,strategy:`workgroup-row`})):[],M=j.map(t=>t.getCommandNodes(e)),N=j.map((n,i)=>{let{workgroupSize:a,strategy:o}=n.explain(e),s=M[i];return y(t,o===`workgroup-row`&&s.length>=1&&s.length<=Fe(r),`radiosity SpMV must fit the packed workgroup-row command budget`),s.map(n=>{let r=n.workload?.maximumWorkgroupCount??0;return y(t,n.type===`compute`&&!n.condition&&!n.dependsOn?.length&&n.workload?.commandCount===1&&r>=1&&r<=e.device.limits.maxComputeWorkgroupsPerDimension,`radiosity SpMV nodes must provide one ungated one-dimensional compute dispatch`),[r*a,a]})}),P=N[0]??[];y(t,N.every(e=>e.length===P.length&&e.every(([e,t],n)=>e===P[n][0]&&t===P[n][1])),`radiosity SpMV dispatch layout must match for both Jacobi buffers`);let F=Ie(r),I=x(e,{id:`${t}-iteration-dispatch`,operation:Y,shapes:[[r],...F,...P]}),L=new v({id:`${t}-reduce-residual`,input:D,output:O,operation:`max`}).getCommandNodes(e),R=new v({id:`${t}-reduce-invalid`,input:h,output:u.invalidCount,operation:`sum`}).getCommandNodes(e);y(t,L.length===F.length&&R.length<=F.length&&L.every(e=>e.type===`compute`),`convergence reduction must match the documented 256-row hierarchy and scalar finalizer`);let ee=p?[b(`targets`,i.targets),b(`weights`,i.weights)]:[],z=[S(e,{id:`${t}-pack-materials`,operation:Y,invocationCount:r,bindings:[b(`emission`,a),b(`reflectance`,o),b(`materials`,m,`read_write`)],body:`
  materials[materialsOffset + 2u * index] = emission[emissionOffset + index];
  materials[materialsOffset + 2u * index + 1u] = reflectance[reflectanceOffset + index];`}),S(e,{id:`${t}-prepare-rows`,operation:Y,invocationCount:r,bindings:[b(`offsets`,i.offsets),...ee,b(`hitValidity`,i.validity),b(`certificate`,i.status.complete),b(`materials`,m,`read_write`),b(`invalidRows`,h,`read_write`)],declarations:Ae,constants:{CAPACITY:d,...p?{ELEMENT_COUNT:r}:{}},body:je(p)}),...R,C(e,{id:`${t}-zero-estimate`,operation:Y,view:g,type:`f32`,value:`0.0`}),S(e,{id:`${t}-initialize`,operation:Y,invocationCount:1,bindings:[b(`certificate`,i.status.complete),b(`parameters`,s),b(`invalidCount`,u.invalidCount),b(`control`,k,`read_write`),I.binding],declarations:`${J}\n${T}`,body:`
  let inputIncomplete = certificate[certificateOffset] != 1u;
  let tolerance = parameters[parametersOffset];
  let usable = !inputIncomplete && invalidCount[invalidCountOffset] == 0u &&
    isFiniteFloat(tolerance) && bitcast<u32>(tolerance) <= 0x80000000u;
  control[controlOffset + RUNNING] = u32(usable);
  control[controlOffset + ITERATION_COUNT] = 0u;
  control[controlOffset + CONVERGED] = 0u;
  control[controlOffset + LIMIT_REACHED] = 0u;
  control[controlOffset + RESIDUAL_BITS] = NONFINITE_RESIDUAL;
  control[controlOffset + INPUT_INCOMPLETE] = u32(inputIncomplete);
  control[controlOffset + USABLE] = u32(usable);
  if (usable) { ${I.armWGSL} } else { ${I.disarmWGSL} }`})];for(let n=0;n<=c;n++){let i=n%2,a=i===0,o=`${t}-iteration-${n}`;for(let[e,t]of(M[i]??[]).entries()){if(t.type!==`compute`)continue;let{condition:n,extraResources:r}=I.getGate(1+F.length+e);z.push({...t,id:`${o}-${t.id}`,condition:n,resources:[...t.resources??[],...r]})}z.push(S(e,{id:o,operation:Y,invocationCount:r,bindings:[b(`materials`,m),b(`estimate`,a?g:w),b(`candidate`,a?w:g,`read_write`),b(`residualRows`,D,`read_write`),...A?[b(`incoming`,A)]:[]],declarations:Me,body:Ne(p),...I.getGate(0)}));for(let[e,t]of L.entries()){if(t.type!==`compute`)continue;let{condition:r,extraResources:i}=I.getGate(e+1);z.push({...t,id:`${t.id}-${n}`,condition:r,resources:[...t.resources??[],...i]})}z.push(S(e,{id:`${o}-finish`,operation:Y,invocationCount:1,bindings:[b(`control`,k,`read_write`),b(`maximumResidual`,O),b(`parameters`,s),I.binding],declarations:`${J}\noverride HAS_BUDGET: u32;`,constants:{HAS_BUDGET:Number(n<c)},body:`
  if (control[controlOffset + RUNNING] == 0u) { return; }
  let residualBits = maximumResidual[maximumResidualOffset];
  let toleranceBits = bitcast<u32>(parameters[parametersOffset]) & 0x7fffffffu;
  control[controlOffset + RESIDUAL_BITS] = residualBits;
  if (residualBits == NONFINITE_RESIDUAL) {
    control[controlOffset + USABLE] = 0u;
  } else if (residualBits <= toleranceBits) {
    control[controlOffset + CONVERGED] = 1u;
  } else if (HAS_BUDGET != 0u) {
    control[controlOffset + ITERATION_COUNT] += 1u;
    return;
  } else {
    control[controlOffset + LIMIT_REACHED] = 1u;
  }
  control[controlOffset + RUNNING] = 0u;
  ${I.disarmWGSL}`}))}return z.push(S(e,{id:`${t}-publish-rows`,operation:Y,invocationCount:r,bindings:[b(`control`,k),b(`materials`,m),b(`firstEstimate`,g),b(`secondEstimate`,w),b(`radiosity`,l.radiosity,`read_write`),b(`validity`,l.validity,`read_write`)],declarations:`${J}${E}`,body:`
  let valid = control[controlOffset + USABLE] != 0u && materials[materialsOffset + 2u * index] >= 0.0;
  var result = getNaN();
  if (valid) {
    if ((control[controlOffset + ITERATION_COUNT] & 1u) == 0u) {
      result = firstEstimate[firstEstimateOffset + index];
    } else {
      result = secondEstimate[secondEstimateOffset + index];
    }
  }
  radiosity[radiosityOffset + index] = result;
  validity[validityOffset + index] = u32(valid);`}),S(e,{id:`${t}-publish-status`,operation:Y,invocationCount:1,bindings:[b(`control`,k),b(`residual`,l.residual,`read_write`),b(`iterationCount`,u.iterationCount,`read_write`),b(`converged`,u.converged,`read_write`),b(`iterationLimitReached`,u.iterationLimitReached,`read_write`),b(`complete`,u.complete,`read_write`),b(`approximation`,u.approximation,`read_write`),b(`inputIncomplete`,u.inputIncomplete,`read_write`)],declarations:`${J}${E}`,body:`
  let usable = control[controlOffset + USABLE] != 0u;
  var residualValue = getNaN();
  if (usable) {
    residualValue = bitcast<f32>(control[controlOffset + RESIDUAL_BITS]);
  }
  residual[residualOffset] = residualValue;
  iterationCount[iterationCountOffset] = control[controlOffset + ITERATION_COUNT];
  converged[convergedOffset] = control[controlOffset + CONVERGED];
  complete[completeOffset] = control[controlOffset + CONVERGED];
  iterationLimitReached[iterationLimitReachedOffset] = control[controlOffset + LIMIT_REACHED];
  approximation[approximationOffset] = control[controlOffset + LIMIT_REACHED];
  inputIncomplete[inputIncompleteOffset] = control[controlOffset + INPUT_INCOMPLETE];`})),z}var Re=[`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`complete`,`approximation`,`inputIncomplete`],ze=class{id;elementCount;estimatedCommandNodeCount;plan;constructor(e){let t=p(e,[`id`,`hits`,`emission`,`reflectance`,`parameters`,`maximumIterations`,`output`]),n=t.id??`gpu-radiosity-solve`;this.id=n;let r=t.maximumIterations??64;o(n,`maximumIterations`,r,0,128,`GPU_RADIOSITY_MAXIMUM_ITERATIONS`),y(n,t.hits!=null,`hits must supply packed CSR views and status.complete`);let a=p(t.hits,[`offsets`,`targets`,`weights`,`validity`,`status`]);y(n,a.status!=null,`hits.status.complete must be supplied`);let s={...a,status:p(a.status,[`complete`])},{emission:u,reflectance:d,parameters:f}=t;q(n,`hits.offsets`,s.offsets,`uint32`);let m=s.offsets.length-1;this.elementCount=m,o(n,`hits.offsets elementCount`,m,1,ie,`GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT`),q(n,`hits.targets`,s.targets,`uint32`),i(n,`hits.targets capacity`,s.targets.length,G,`GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT`),q(n,`hits.weights`,s.weights,`float32`,s.targets.length),q(n,`hits.validity`,s.validity,`uint32`,m),q(n,`hits.status.complete`,s.status.complete,`uint32`,1),q(n,`emission`,u,`float32`,m),q(n,`reflectance`,d,`float32`,m),q(n,`parameters`,f,`float32`,1),y(n,t.output!=null,`output must be supplied`);let g=p(t.output,[`radiosity`,`validity`,`residual`,`status`]),_=Te(n,g.status,Re),v={...g,status:_};q(n,`output.radiosity`,v.radiosity,`float32`,m),q(n,`output.validity`,v.validity,`uint32`,m),q(n,`output.residual`,v.residual,`float32`,1);let{status:b,...x}=v,{status:S,...C}=s,w={...x,...b};h(n,w,{strictAlignedBindings:!0}),l(n,w,{...Object.fromEntries(Object.entries(C).map(([e,t])=>[`hits.${e}`,t])),"hits.status.complete":S.complete,emission:u,reflectance:d,parameters:f});let T=Ie(m).length,E=s.targets.length>0?Fe(m):0;this.estimatedCommandNodeCount=6+T+(r+1)*(2+T+E),c(n,this.estimatedCommandNodeCount),this.plan={hits:s,emission:u,reflectance:d,parameters:f,maximumIterations:r,output:v}}getCommandNodes(e){let{hits:n,emission:r,reflectance:i,parameters:a,output:o}=this.plan,{status:s,...c}=n,{status:l,...u}=o,d=[...Object.values(c),s.complete,r,i,a,...Object.values(u),...Object.values(l)];return t(this.id,e,d),g(e,this.id,d.filter(e=>e.length!==0),{"material rows":8*this.elementCount,"residual rows":4*this.elementCount}),Le(e,this.id,this.plan,this.elementCount)}},Z=15,Q=9,$=3,Be=48,Ve=4;function He(e){let t=[0,0,e,1],n=Float32Array.from({length:135},(e,t)=>{let n=t%Z,r=Math.floor(t/Z);return n<6||n>=(r<Ve?10:9)?5:0}),r=Float32Array.from({length:2*n.length},(e,n)=>{let r=Math.floor(n/2);return z(Z,Q,t,r%Z,Math.floor(r/Z))[n%2]});return{grid:P({width:Z,height:Q,cellSize:[e*Q/Z,1],origin:[0,Q],rowDirection:`south`}),elevations:n,centers:r,index:R(r),emitter:66}}async function Ue(e,{grid:t,elevations:n},r){let i=n.length*$,a=i*Be,o=[],s=()=>{for(let e of o)e.destroy()};try{let c=t=>{let n=I(e,t);return o.push(n),n},l=c(i+1),u=c(a),d=c(a),p=c(i),m=c(1),h=e=>({offsets:F(e,`hit-offsets`,l,`uint32`,i+1),targets:F(e,`hit-targets`,u,`uint32`,a),weights:F(e,`hit-weights`,d,`float32`,a),validity:F(e,`hit-validity`,p,`uint32`,i),status:{complete:F(e,`hit-complete`,m,`uint32`,1)}}),g=B(e,n);o.push(g);let _=fe(t,{seed:r}),v=B(e,_);try{let r=e=>({id:`elevation`,format:`float32`,length:n.length,buffer:g,view:F(e,`elevation`,g,`float32`,n.length),write:e=>g.write(e)}),o=await te.create(e,`radiosity-visibility`,e=>{let n=h(e),o=t=>f(e,t,`float32`,i),s=t=>f(e,t,`uint32`,1);e.add(new Oe({grid:t,elevation:N(r(e).view,t),parameters:F(e,`hit-parameters`,v,`uint32`,_.length),samplesPerElement:Be,maximumVisibilityBytes:8*a,output:{...n,area:o(`area`),skyFraction:o(`sky-fraction`),belowHorizonEscapeFraction:o(`below-horizon-escape-fraction`),rowSum:o(`row-sum`),reciprocityError:o(`reciprocity-error`),status:{...n.status,count:s(`hit-count`),requiredCount:s(`hit-required-count`),overflow:s(`hit-overflow`),invalidCount:s(`hit-invalid-count`),unresolvedCount:s(`hit-unresolved-count`),approximation:s(`hit-approximation`)}}}))});try{o.run()}finally{o.destroy()}return{importElevation:r,importHits:h,destroy:s}}finally{v.destroy()}}catch(e){throw s(),e}}function We(e,t){return ne({parameters:U,rebuildOn:[`maximumIterations`],buildCache:5,createInputs:()=>e,build(e,n,{maximumIterations:r}){let i=n.elevations.length,a=i*$,o=t.importElevation(e.graph),s=t=>e.allocate(t,`uint32`,1).view,c=e.allocate(`emission`,`float32`,a),l=e.allocate(`reflectance`,`float32`,a),u=e.allocate(`radiosity`,`float32`,a),d=e.upload(`solve-parameters`,`float32`,he(1e-4));e.graph.add(new ze({hits:t.importHits(e.graph),emission:c.view,reflectance:l.view,maximumIterations:r,parameters:d.view,output:{radiosity:u.view,validity:e.allocate(`solve-validity`,`uint32`,a).view,residual:e.allocate(`residual`,`float32`,1).view,status:{invalidCount:s(`solve-invalid-count`),iterationCount:s(`iteration-count`),converged:s(`converged`),iterationLimitReached:s(`iteration-limit-reached`),complete:s(`solve-complete`),approximation:s(`solve-approximation`),inputIncomplete:s(`input-incomplete`)}}}));let f=e.allocate(`top-radiosity`,`float32`,i);V(e,{id:`draw-top-radiosity`,invocationCount:i,bindings:[{name:`radiosity`,buffer:u,access:`read`},{name:`tops`,buffer:f,access:`read_write`}],body:`tops[topsOffset + index] = radiosity[radiosityOffset + ${$}u * index];`});let p=new Float32Array(a),m=new Float32Array(a);return{outputs:{elevation:o,tops:f},update({reflectance:e}){let t=n.emitter%Z,r=Math.floor(n.emitter/Z);for(let e=0;e<i;e++){let n=(e%Z-t)**2+(Math.floor(e/Z)-r)**2,i=e*$;p.fill(Math.exp(-n/1.5),i,i+$)}c.write(p),l.write(m.fill(e))}}},interaction:{kind:`place`,hint:`move the emitter`,rest:[6.5/Z,4.5/Q],resolve(e,{inputs:t,outputs:n,peek:r}){let i=L(t.index,e.x,e.y,t.emitter),a=i!==t.emitter;t.emitter=i;let o=r(n.tops)?.[i];return{rerun:a,glyphs:[{shape:`crosshair`,at:[t.centers[2*i],t.centers[2*i+1]]}],readout:o!==void 0&&Number.isFinite(o)?`radiosity ${o.toFixed(2)}`:`emitter`}}},draw:({outputs:e})=>[H({columns:Z,rows:Q},e.elevation,{context:!0,range:[0,5]}),H({columns:Z,rows:Q},e.tops,{range:[0,.75],smoothing:!0})]})}async function Ge(e){ee(e.device);let t=He(e.width/e.height);e.reportStartupStage?.(`build`);let n=await Ue(e.device,t,e.seed);try{let r=await We(t,n)(e);return{...r,destroy(){try{r.destroy()}finally{n.destroy()}}}}catch(e){throw n.destroy(),e}}var Ke=Object.assign(Ge,{parameters:U});export{Ke as default};