import{C as e,s as t,w as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r}from"./analysis-validation-error-CvcPbFHS.js";import{t as i}from"./gpu-raster-DyQ7IG51.js";import{b as a}from"./spatial-context-DmS4L1rK.js";import{d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{O as l,l as u,v as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as m}from"./gpu-raster-fill-nodata-CH4FKzFL.js";import{c as h,r as g}from"./raster-band-utils-CSuUYOxG.js";import{a as _,o as v,r as y,s as b}from"./raster-expansion-utils-Cvwnu3CN.js";import{r as x}from"./raster-storage-preflight-7PdhsIKy.js";import{t as S}from"./compensated-sum-wgsl-BN0GHFR_.js";import{n as C}from"./raster-grid-metadata-DO6MhI3g.js";import{o as w,p as T}from"./wgsl-common-BKrfDSni.js";import{n as E,r as D,t as O}from"./variogram-model-DN5u-RtI.js";import{t as k}from"./gpu-bvh-Wy3tTKzy.js";import{t as A}from"./raster-band-CkYV6eRc.js";import{t as j}from"./gpu-raster-grid-Czdi1kaA.js";import{n as M}from"./define-run-CmSjKmXo.js";import{M as N,N as P,V as F}from"./pointer-overlay-BrluZLp7.js";import{Zl as I}from"./entry-preview-BpX85BBF.js";import{t as L}from"./bands-B1XJ904f.js";import{i as R}from"./gestures-1xRYRQUE.js";var z=Object.freeze({unfilled:0,observed:1,nearest:2,inverseDistance:3,gdalFourQuadrant:4}),B=2**-126,V=34028234663852886e22,H=1e-6;function U(e,t,i){let[a,o,,s,c]=t.affine,l=i**2,u=Math.min(t.width-1,i),d=0;for(let e=0;e<=u;e++){let n=Math.min(t.height-1,Math.floor(Math.sqrt(l-e**2)));d=Math.max(d,Math.hypot(e*a+n*o,e*s+n*c),Math.hypot(e*a-n*o,e*s-n*c))}r(e,d<=V,`grid.affine search extent must fit in a finite float32 over the pixel search disk`);let f=new Float32Array(10),p=[],m=[];for(let[t,i]of[[a,o],[s,c]].entries()){let a=Math.max(...i.map(Math.abs)),o=Math.min(1023,Math.floor(Math.log2(a))),s=2**o;for(let[a,o]of i.entries()){let i=o/s,c=t*4+a*2;n(i,f,c),r(e,Number.isFinite(f[c])&&(o===0||Math.abs(f[c])>=B),`grid.affine linear coefficients must remain finite and normal after per-axis scaling`),p.push(i),m.push(i-f[c]-f[c+1])}f[8+t]=o}let[h,g,_,v]=p,[y,b,x,S]=m,C=h*v-g*_,w=f[8]-f[9],T=b*h-y*g,E=x*v-S*_,D=Math.hypot((y*v-b*_)/C,T===0?0:T/C*2**w,E===0?0:E/C*2**-w,(S*h-x*g)/C);if(r(e,D<=H,`grid.affine relative displacement error after double-single packing must be at most ${H}`),t.width>1||t.height>1){let n=Math.max(f[8],f[9]),i=2**(f[8]-n),l=2**(f[9]-n),u=t.width===1?Math.hypot(o,c):t.height===1?Math.hypot(a,s):Math.abs(C)/Math.hypot(h*i,g*i,_*l,v*l)*2**Math.min(f[8],f[9]);r(e,u*(1-D)>=B,`grid.affine minimum displacement bound must be at least the smallest normal float32`)}return f}var W=`
${S}
struct WeightedSpread {
  anchor: f32,
  exponent: i32,
  weight: vec2<f32>,
  mean: vec2<f32>,
  centeredMoment: vec2<f32>
}

fn includeDonor(previous: WeightedSpread, value: f32, weight: f32) -> WeightedSpread {
  // Center on an actual donor. Scaling both values by an exact power of two preserves
  // adjacent float32 samples and also avoids overflow when their signs differ.
  let valueExponent = frexp(max(abs(value), 1.17549435e-38)).exp - 1;
  if (previous.weight.x == 0.0) {
    return WeightedSpread(value, valueExponent, vec2<f32>(weight, 0.0), vec2<f32>(0.0), vec2<f32>(0.0));
  }
  let exponent = max(previous.exponent, valueExponent);
  let scaleShift = previous.exponent - exponent;
  let residual = ldexp(value, -exponent) - ldexp(previous.anchor, -exponent);
  let previousMean = ldexp(previous.mean, vec2<i32>(scaleShift));
  let totalWeight = addCompensatedValue(previous.weight, weight);
  let difference = getCompensated(addCompensatedValue(-previousMean, residual));
  let blend = weight / getCompensated(totalWeight);
  // Merge a singleton with the previous population. The update depends on the old mean,
  // so rounding the new mean onto the new donor cannot erase the second moment.
  let centeredMoment = addCompensatedValue(
    ldexp(previous.centeredMoment, vec2<i32>(2 * scaleShift)),
    (getCompensated(previous.weight) * blend) * (difference * difference));
  return WeightedSpread(previous.anchor, exponent, totalWeight,
    addCompensatedValue(previousMean, blend * difference), centeredMoment);
}

fn getStandardDeviation(spread: WeightedSpread) -> f32 {
  let deviation = sqrt(max(0.0, getCompensated(spread.centeredMoment) / getCompensated(spread.weight)));
  return ldexp(min(deviation, 1.9999998807907104), spread.exponent);
}
`,G=`
struct QuadrantDonor {
  index: u32,
  squaredDistance: i32,
  horizontalDistance: i32
}

fn chooseQuadrantDonor(current: QuadrantDonor, candidate: QuadrantDonor) -> QuadrantDonor {
  // Fill visits columns in increasing horizontal distance, retaining the first distance tie.
  if (candidate.squaredDistance < current.squaredDistance ||
      (candidate.squaredDistance == current.squaredDistance &&
       candidate.horizontalDistance < current.horizontalDistance)) {
    return candidate;
  }
  return current;
}
`;function K(e,n,{grid:r,method:i,maximumDistance:a,output:o}){let s=i===`nearest`,c=i===`gdal-four-quadrant`,l=c?z.gdalFourQuadrant:s?z.nearest:z.inverseDistance;return t(e,{id:`${n}-diagnostics`,operation:`GPURasterFillProvenance`,invocationCount:r.width*r.height,bindings:[{name:`surfaceValues`,view:o.values,type:`f32`,access:`read`},{name:`surfaceValidity`,view:o.validity,type:`u32`,access:`read`},{name:`fillMask`,view:o.filled,type:`u32`,access:`read`},{name:`provenance`,view:o.provenance,type:`u32`,access:`read_write`},{name:`sampleCount`,view:o.sampleCount,type:`u32`,access:`read_write`},{name:`standardDeviation`,view:o.standardDeviation,type:`f32`,access:`read_write`}],declarations:`
const GRID_WIDTH: i32 = ${r.width}i;
const GRID_HEIGHT: i32 = ${r.height}i;
const SEARCH_RADIUS: i32 = ${a}i;
const SQUARED_SEARCH_RADIUS: i32 = ${a**2}i;
${w}
${s?``:W}
${c?G:``}
`,body:`
if (surfaceValidity[surfaceValidityOffset + index] == 0u) {
  provenance[provenanceOffset + index] = ${z.unfilled}u;
  sampleCount[sampleCountOffset + index] = 0u;
  standardDeviation[standardDeviationOffset + index] = getQuietNaN(index);
  return;
}
if (fillMask[fillMaskOffset + index] == 0u) {
  provenance[provenanceOffset + index] = ${z.observed}u;
  sampleCount[sampleCountOffset + index] = 0u;
  standardDeviation[standardDeviationOffset + index] = 0.0;
  return;
}

${s?``:`
let column = i32(index % u32(GRID_WIDTH));
let row = i32(index / u32(GRID_WIDTH));
var contributionCount = 0u;
var spread: WeightedSpread;
${c?`
let noDonor = QuadrantDonor(0xffffffffu, SQUARED_SEARCH_RADIUS + 1, 0);
var quadrantDonors = array<QuadrantDonor, 4>(noDonor, noDonor, noDonor, noDonor);
`:``}

for (var rowOffset = -SEARCH_RADIUS; rowOffset <= SEARCH_RADIUS; rowOffset++) {
  let donorRow = row + rowOffset;
  if (donorRow < 0 || donorRow >= GRID_HEIGHT) { continue; }
  for (var columnOffset = -SEARCH_RADIUS; columnOffset <= SEARCH_RADIUS; columnOffset++) {
    let donorColumn = column + columnOffset;
    let squaredDistance = columnOffset * columnOffset + rowOffset * rowOffset;
    if (squaredDistance == 0 || squaredDistance > SQUARED_SEARCH_RADIUS ||
        donorColumn < 0 || donorColumn >= GRID_WIDTH) { continue; }
    let donorIndex = u32(donorRow) * u32(GRID_WIDTH) + u32(donorColumn);
    // The fill preserves canonical observations. Its estimates never participate as donors.
    if (surfaceValidity[surfaceValidityOffset + donorIndex] == 0u ||
        fillMask[fillMaskOffset + donorIndex] != 0u) { continue; }

    ${c?`
    let rowSide = select(0u, 1u, rowOffset > 0);
    let candidate = QuadrantDonor(donorIndex, squaredDistance, abs(columnOffset));
    if (columnOffset <= 0) {
      quadrantDonors[rowSide] = chooseQuadrantDonor(quadrantDonors[rowSide], candidate);
    }
    // At the right edge the fill clamps positive search steps to the center column,
    // so a donor there can win both the left and right quadrant of the same row side.
    if (columnOffset > 0 || (columnOffset == 0 && column == GRID_WIDTH - 1)) {
      let rightQuadrant = rowSide + 2u;
      quadrantDonors[rightQuadrant] = chooseQuadrantDonor(quadrantDonors[rightQuadrant], candidate);
    }
    `:`
    spread = includeDonor(spread, surfaceValues[surfaceValuesOffset + donorIndex], 1.0 / sqrt(f32(squaredDistance)));
    contributionCount++;
    `}
  }
}

${c?`
for (var quadrant = 0u; quadrant < 4u; quadrant++) {
  let donor = quadrantDonors[quadrant];
  if (donor.index == 0xffffffffu) { continue; }
  spread = includeDonor(spread, surfaceValues[surfaceValuesOffset + donor.index], inverseSqrt(f32(donor.squaredDistance)));
  // Repeated quadrant winners carry both weights, but count as one distinct observation.
  if (quadrant < 2u || quadrantDonors[quadrant - 2u].index != donor.index) {
    contributionCount++;
  }
}
`:``}
`}
provenance[provenanceOffset + index] = ${l}u;
sampleCount[sampleCountOffset + index] = ${s?`1u`:`contributionCount`};
standardDeviation[standardDeviationOffset + index] = ${s?`0.0`:`getStandardDeviation(spread)`};
`})}var q=`
fn getPartialSemivariance(modelCode: u32, distance: f32, range: f32, sill: f32) -> f32 {
  if (sill == 0.0) { return 0.0; }
  let distanceParts = frexp(distance);
  let rangeParts = frexp(range);
  let ratioMantissa = distanceParts.fract / rangeParts.fract;
  let ratioExponent = distanceParts.exp - rangeParts.exp;

  // At a ratio below 2^-27 the leading term has float32 relative accuracy. Multiply
  // its significand by the sill's before applying the exponent, so a tiny shape can
  // still give a representable result. Other lags use the shared model evaluator.
  if (ratioExponent < -27) {
    let sillParts = frexp(sill);
    if (modelCode <= 1u) {
      let coefficient = select(1.5, 3.0, modelCode == 1u);
      return ldexp(sillParts.fract * coefficient * ratioMantissa, sillParts.exp + ratioExponent);
    }
    var coefficient = 3.0;
    if (modelCode == 3u) { coefficient = ${O**2/2}; }
    if (modelCode == 4u) { coefficient = ${E**2/6}; }
    return ldexp(sillParts.fract * coefficient * ratioMantissa * ratioMantissa,
      sillParts.exp + 2 * ratioExponent);
  }
  // Cap the lag ratio before evaluating the shared Matérn polynomials.
  let scaledDistance = min(ldexp(ratioMantissa, min(ratioExponent, 6)), 32.0);
  return sill * getVariogramModelShape(modelCode, scaledDistance);
}
`;function J(e,n,r,i,a,o){return t(e,{id:`${n}-semivariance`,operation:`GPURasterFillProvenance`,invocationCount:r,bindings:[{name:`variogram`,view:i,type:`f32`,access:`read`},{name:`nearestObservedDistance`,view:a,type:`f32`,access:`read`},{name:`semivariance`,view:o,type:`f32`,access:`read_write`}],declarations:`${w}\n${T}\n${D}\n${q}`,body:`
let distance = nearestObservedDistance[nearestObservedDistanceOffset + index];
let modelCode = variogram[variogramOffset];
let nugget = variogram[variogramOffset + 1u];
let sill = variogram[variogramOffset + 2u];
let range = variogram[variogramOffset + 3u];
var result = getQuietNaN(index);
if (!isFiniteValue(distance)) {
  semivariance[semivarianceOffset + index] = result;
  return;
}
if (distance == 0.0) {
  result = 0.0;
} else if (isFiniteValue(modelCode) && modelCode >= 0.0 && modelCode <= 4.0 &&
    modelCode == floor(modelCode) && nugget >= 0.0 && sill >= 0.0 &&
    isFiniteValue(nugget + sill) && range >= 1.17549435e-38 && isFiniteValue(range)) {
  result = nugget + getPartialSemivariance(u32(modelCode), distance, range, sill);
}
semivariance[semivarianceOffset + index] = result;
`})}var Y=8,X=2**20;function Z(e,{width:t,height:n}){let r=Math.ceil(Math.log2(Math.ceil(t/Y))),i=Math.ceil(Math.log2(Math.ceil(n/Y))),a=2**(r+i);return l(e,`grid padded distance tile count`,a,X),{columnBits:r,rowBits:i,leafCapacity:a,nodeCount:2*a-1,levelCount:r+i+1}}var Q=`
const MAXIMUM_WORLD_DISTANCE: f32 = ${V};

struct RasterWorldAxis {
  column: vec2<f32>,
  row: vec2<f32>,
  exponent: i32,
}

fn readWorldAxis(coordinate: u32) -> RasterWorldAxis {
  let base = affineOffset + 4u * coordinate;
  return RasterWorldAxis(
    vec2<f32>(affine[base], affine[base + 1u]),
    vec2<f32>(affine[base + 2u], affine[base + 3u]),
    i32(affine[affineOffset + 8u + coordinate]));
}

fn getAxisDisplacement(delta: vec2<f32>, axis: RasterWorldAxis) -> f32 {
  let column = vec2<f32>(delta.x, 0.0);
  let row = vec2<f32>(delta.y, 0.0);
  let columnProduct = mul_fp64(column, axis.column);
  let rowProduct = mul_fp64(row, axis.row);
  let displacement = sum_fp64(columnProduct, rowProduct).x;
  let productMagnitude = max(abs(columnProduct.x), abs(rowProduct.x));
  if (productMagnitude == 0.0 || abs(displacement) > productMagnitude * 0.000000059604644775390625) {
    return displacement;
  }
  // Cancel the high products before combining them with the low products. Rounding each
  // combined product to two words can discard the entire residual of a near-parallel shear.
  let high = sum_fp64(mul_fp64(column, vec2<f32>(axis.column.x, 0.0)),
    mul_fp64(row, vec2<f32>(axis.row.x, 0.0)));
  let low = sum_fp64(mul_fp64(column, vec2<f32>(axis.column.y, 0.0)),
    mul_fp64(row, vec2<f32>(axis.row.y, 0.0)));
  return sum_fp64(high, low).x;
}

fn getAxisBoxBound(lower: vec2<f32>, upper: vec2<f32>, axis: RasterWorldAxis) -> f32 {
  let columnBounds = axis.column.x * vec2<f32>(lower.x, upper.x);
  let rowBounds = axis.row.x * vec2<f32>(lower.y, upper.y);
  let minimum = min(columnBounds.x, columnBounds.y) + min(rowBounds.x, rowBounds.y);
  let maximum = max(columnBounds.x, columnBounds.y) + max(rowBounds.x, rowBounds.y);
  // Round the box outward. The error covers the omitted low coefficients and float32
  // operations in the projection. Near cancellation it can only reduce pruning.
  let magnitude = max(abs(columnBounds.x), abs(columnBounds.y)) +
    max(abs(rowBounds.x), abs(rowBounds.y));
  return max(0.0, max(minimum, -maximum) - magnitude * 0.000001);
}

fn getWorldLength(displacement: vec2<f32>, exponent: vec2<i32>) -> f32 {
  let parts = frexp(abs(displacement));
  let powers = select(vec2<i32>(-4096), parts.exp + exponent, parts.fract != vec2<f32>(0.0));
  let scale = max(powers.x, powers.y);
  if (scale == -4096) { return 0.0; }
  // A filled cell has at least one representable distance in the interpolation disk.
  // Farther candidates and bounds can exceed float32 and saturate here.
  if (scale > 128) { return MAXIMUM_WORLD_DISTANCE; }
  let magnitude = length(ldexp(parts.fract, max(powers - vec2<i32>(scale), vec2<i32>(-126))));
  if (scale == 128 && magnitude >= 0.9999999403953552) { return MAXIMUM_WORLD_DISTANCE; }
  return ldexp(magnitude, scale);
}

fn getNodeMinimum(node: u32) -> vec2<f32> {
  let offset = nodeMinimaOffset + 2u * node;
  return vec2<f32>(nodeMinima[offset], nodeMinima[offset + 1u]);
}

fn getNodeMaximum(node: u32) -> vec2<f32> {
  let offset = nodeMaximaOffset + 2u * node;
  return vec2<f32>(nodeMaxima[offset], nodeMaxima[offset + 1u]);
}

fn getNodeWorldBound(node: u32, query: vec2<f32>, worldX: RasterWorldAxis, worldY: RasterWorldAxis) -> f32 {
  let minimum = getNodeMinimum(node);
  let maximum = getNodeMaximum(node);
  if (any(minimum > maximum)) { return -1.0; }
  let lower = minimum - query;
  let upper = maximum - query;
  let displacement = vec2<f32>(getAxisBoxBound(lower, upper, worldX), getAxisBoxBound(lower, upper, worldY));
  return getWorldLength(displacement, vec2<i32>(worldX.exponent, worldY.exponent)) * 0.999998;
}

fn isObserved(cell: u32) -> bool {
  return surfaceValidity[surfaceValidityOffset + cell] != 0u &&
    fillMask[fillMaskOffset + cell] == 0u;
}
`;function $(n,r,i,a,s,c){let{columnBits:l,rowBits:u,leafCapacity:d,nodeCount:f,levelCount:p}=s,m=o(n,`${r}-tile-minima`,`float32x2`,d),h=o(n,`${r}-tile-maxima`,`float32x2`,d),g=new k({id:`${r}-observations`,minima:m,maxima:h,leafCapacity:d,nodeMinima:o(n,`${r}-node-minima`,`float32x2`,f),nodeMaxima:o(n,`${r}-node-maxima`,`float32x2`,f),nodeChildren:o(n,`${r}-children`,`uint32x2`,f),leafIds:o(n,`${r}-leaf-ids`,`uint32`,d),count:o(n,`${r}-tree-count`,`uint32`,1),overflow:o(n,`${r}-tree-overflow`,`uint32`,1)}),_=Math.min(l,u),v=[{name:`surfaceValidity`,view:a.validity,type:`u32`,access:`read`},{name:`fillMask`,view:a.filled,type:`u32`,access:`read`}];return[t(n,{id:`${r}-observation-tiles`,operation:`GPURasterFillProvenance`,invocationCount:d,bindings:[...v,{name:`tileMinima`,view:m,type:`f32`,access:`read_write`},{name:`tileMaxima`,view:h,type:`f32`,access:`read_write`}],body:`
var columnTile = 0u;
var rowTile = 0u;
for (var bit = 0u; bit < ${_}u; bit++) {
  columnTile |= ((index >> (2u * bit)) & 1u) << bit;
  rowTile |= ((index >> (2u * bit + 1u)) & 1u) << bit;
}
${l===u?``:`${l>u?`columnTile`:`rowTile`} |= (index >> ${2*_}u) << ${_}u;`}
let tileOrigin = vec2<u32>(columnTile, rowTile) * ${Y}u;
var minimum = vec2<u32>(0xffffffffu);
var maximum = vec2<u32>(0u);
for (var rowOffset = 0u; rowOffset < ${Y}u; rowOffset++) {
  let row = tileOrigin.y + rowOffset;
  if (row >= ${i.height}u) { break; }
  for (var columnOffset = 0u; columnOffset < ${Y}u; columnOffset++) {
    let column = tileOrigin.x + columnOffset;
    if (column >= ${i.width}u) { break; }
    let cell = row * ${i.width}u + column;
    if (surfaceValidity[surfaceValidityOffset + cell] != 0u && fillMask[fillMaskOffset + cell] == 0u) {
      let pixel = vec2<u32>(column, row);
      minimum = min(minimum, pixel);
      maximum = max(maximum, pixel);
    }
  }
}
tileMinima[tileMinimaOffset + 2u * index] = f32(minimum.x);
tileMinima[tileMinimaOffset + 2u * index + 1u] = f32(minimum.y);
tileMaxima[tileMaximaOffset + 2u * index] = f32(maximum.x);
tileMaxima[tileMaximaOffset + 2u * index + 1u] = f32(maximum.y);
`}),...g.getCommandNodes(n),t(n,{id:`${r}-world-distance`,operation:`GPURasterFillProvenance`,invocationCount:i.width*i.height,bindings:[...v,{name:`nodeMinima`,view:g.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:g.nodeMaxima,type:`f32`,access:`read`},{name:`affine`,view:c,type:`f32`,access:`read`},{name:`distances`,view:a.nearestObservedDistance,type:`f32`,access:`read_write`}],modules:[e],declarations:`${w}\n${Q}`,body:`
if (surfaceValidity[surfaceValidityOffset + index] == 0u) {
  distances[distancesOffset + index] = getQuietNaN(index);
  return;
}
if (fillMask[fillMaskOffset + index] == 0u) {
  distances[distancesOffset + index] = 0.0;
  return;
}
let query = vec2<f32>(f32(index % ${i.width}u), f32(index / ${i.width}u));
let worldX = readWorldAxis(0u);
let worldY = readWorldAxis(1u);
let exponent = vec2<i32>(worldX.exponent, worldY.exponent);
var best = MAXIMUM_WORLD_DISTANCE;
var stackNodes: array<u32, ${p}>;
var stackBounds: array<f32, ${p}>;
stackNodes[0] = 0u;
stackBounds[0] = 0.0;
var depth = 1u;
loop {
  if (depth == 0u) { break; }
  depth--;
  let node = stackNodes[depth];
  if (stackBounds[depth] > best) { continue; }
  if (node < ${d-1}u) {
    let left = 2u * node + 1u;
    let right = left + 1u;
    let leftBound = getNodeWorldBound(left, query, worldX, worldY);
    let rightBound = getNodeWorldBound(right, query, worldX, worldY);
    // Visit the nearer bound first to shrink the search region before popping its sibling.
    let leftFirst = leftBound <= rightBound;
    let farNode = select(left, right, leftFirst);
    let farBound = select(leftBound, rightBound, leftFirst);
    let nearNode = select(right, left, leftFirst);
    let nearBound = select(rightBound, leftBound, leftFirst);
    if (farBound >= 0.0 && farBound <= best) {
      stackNodes[depth] = farNode;
      stackBounds[depth] = farBound;
      depth++;
    }
    if (nearBound >= 0.0 && nearBound <= best) {
      stackNodes[depth] = nearNode;
      stackBounds[depth] = nearBound;
      depth++;
    }
    continue;
  }
  let minimum = vec2<u32>(getNodeMinimum(node));
  let maximum = vec2<u32>(getNodeMaximum(node));
  // Every leaf fits one tile. Walk only its occupied pixel bounding rectangle.
  for (var rowOffset = 0u; rowOffset < ${Y}u; rowOffset++) {
    let row = minimum.y + rowOffset;
    if (row > maximum.y) { break; }
    for (var columnOffset = 0u; columnOffset < ${Y}u; columnOffset++) {
      let column = minimum.x + columnOffset;
      if (column > maximum.x) { break; }
      if (isObserved(row * ${i.width}u + column)) {
        let delta = vec2<f32>(f32(column), f32(row)) - query;
        let displacement = vec2<f32>(getAxisDisplacement(delta, worldX), getAxisDisplacement(delta, worldY));
        best = min(best, getWorldLength(displacement, exponent));
      }
    }
  }
}
distances[distancesOffset + index] = best;
`})]}var ee=8,te=9,ne=class{id;props;fill;estimatedCommandNodeCount;affine;distanceLayout;constructor(e){let t=s(e,[`id`,`grid`,`input`,`method`,`maximumDistance`,`spatialContext`,`cellSizeMode`,`affineParameters`,`variogramParameters`,`output`]),n=t.id??`raster-fill-provenance`;this.id=n;let o=a(n,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),l=t.cellSizeMode??`uniform`;r(n,l===`uniform`,`cellSizeMode must be uniform`),r(n,t.output!==null&&typeof t.output==`object`,`output must be an object of caller-owned graph views`);let p=s(t.output,[`values`,`validity`,`filled`,`status`,`provenance`,`nearestObservedDistance`,`sampleCount`,`standardDeviation`,`semivariance`]);r(n,p.status!==null&&typeof p.status==`object`,`output.status must be an object with optional invalidCount`);let _=Object.freeze({...p,status:c(n,p.status,[`invalidCount`])}),x=C(t.grid),S=Object.freeze(h(t.input)),{maximumDistance:w,affineParameters:T,variogramParameters:E}=t;this.fill=new m({id:n,grid:x,input:S,maximumDistance:w,method:t.method,output:Object.freeze({values:_.values,validity:_.validity,filled:_.filled,status:_.status})}),this.distanceLayout=Z(n,x),this.estimatedCommandNodeCount=te+this.distanceLayout.levelCount,d(n,this.estimatedCommandNodeCount),S.storage.kind===`buffer`&&(new i({id:`${n} input`,metadata:x,bands:[S]}),S.scale!==void 0&&f(n,`input.scale`,S.scale),S.offset!==void 0&&f(n,`input.offset`,S.offset)),r(n,E===void 0==(_.semivariance===void 0),`variogramParameters and output.semivariance must be supplied together`),v(n,{output:_,affineParameters:T,variogramParameters:E},{"output.provenance":[`uint32`],"output.nearestObservedDistance":[`float32`],"output.sampleCount":[`uint32`],"output.standardDeviation":[`float32`],"output.semivariance":[`float32`],affineParameters:[`float32`],variogramParameters:[`float32`]},[`affineParameters`,`variogramParameters`,`output.semivariance`]);let D=b(n,x,[...g(S),T,E],u(_));y(_.provenance,D,n,`output.provenance`),y(_.nearestObservedDistance,D,n,`output.nearestObservedDistance`),y(_.sampleCount,D,n,`output.sampleCount`),y(_.standardDeviation,D,n,`output.standardDeviation`),y(_.semivariance,D,n,`output.semivariance`),y(T,10,n,`affineParameters`),y(E,4,n,`variogramParameters`),this.affine=U(n,x,w),this.props=Object.freeze({...t,grid:x,input:S,output:_,spatialContext:o,cellSizeMode:l})}getCommandNodes(e){let{id:t,props:n}=this,{grid:r,input:i,output:a,affineParameters:o,variogramParameters:s}=n,c=[...g(i),o,s,...u(a)];_(t,e,c),l(t,`diagnostics storage binding count`,ee,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),x(e,t,c,{"canonical band planes":r.width*r.height*Float32Array.BYTES_PER_ELEMENT,affine:this.affine.byteLength,"largest observation BVH plane":this.distanceLayout.nodeCount*8});let d=this.fill.getCommandNodes(e),f=o?{parameters:o,nodes:[]}:p(e,`${t}-affine`,this.affine);return[...d,...f.nodes,K(e,t,n),...$(e,t,r,a,this.distanceLayout,f.parameters),...s&&a.semivariance?[J(e,t,r.width*r.height,s,a.nearestObservedDistance,a.semivariance)]:[]]}},re=[`nearest`,`inverse-distance`,`gdal-four-quadrant`],ie=M({parameters:I,rebuildOn:[`method`,`maximumDistance`],caption:`Color marks filled cells in a synthetic gradient. Blank gaps remain unfilled.`,createInputs({world:e}){let t=j({width:33,height:23,cellSize:4}),n=new Float32Array(1518);return{columns:33,rows:23,grid:t,samples:Float32Array.from({length:759},(t,r)=>{let i=r%33,a=Math.floor(r/33);n.set(F(33,23,[0,0,e.width,e.height],i,a),r*2);let o=((i-16)/8)**2+((a-11)/6)**2<1,s=(i/5)**2+((a-5)/4)**2<1,c=(i-27)**2+(a-17)**2<6;return o||s||c?NaN:(i+a/2)/43}),centers:P(n),probeCell:-1}},build(e,{grid:t,samples:n},r){let i=e.upload(`source`,`float32`,n),a=t=>e.allocate(t,`float32`,n.length),o=t=>e.allocate(t,`uint32`,n.length),s=a(`values`),c=o(`provenance`),l=a(`nearest-observed-distance`),u=o(`sample-count`),d=a(`standard-deviation`);return e.graph.add(new ne({grid:t,input:A(i.view,t,{id:`source`}),method:re[r.method],maximumDistance:r.maximumDistance,output:{values:s.view,validity:o(`validity`).view,filled:o(`filled`).view,provenance:c.view,nearestObservedDistance:l.view,sampleCount:u.view,standardDeviation:d.view,status:{}}})),{outputs:{source:i,surface:s,provenance:c,distance:l,sampleCount:u,standardDeviation:d}}},interaction:{kind:`probe`,hint:`probe fill support`,rest:[.38,.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=N(t.centers,e.x,e.y,t.probeCell);t.probeCell=a;let o=[R(t,r,a%t.columns,Math.floor(a/t.columns))],s=i(n.provenance)?.[a],c=i(n.sampleCount)?.[a],l=i(n.distance)?.[a],u=i(n.standardDeviation)?.[a];return s===z.observed?{glyphs:o,readout:`Observed`}:s===z.unfilled?{glyphs:o,readout:`Unfilled`}:c===void 0||l===void 0||u===void 0?{glyphs:o,readout:`Reading fill support`}:{glyphs:o,readout:`${c} ${c===1?`donor`:`donors`} · ${l.toFixed(1)} m · SD ${u.toFixed(2)}`}}},draw:({inputs:e,outputs:t,theme:n})=>[L(e,t.source,{context:!0,ramp:`grey`,range:[0,1]}),L(e,t.surface,{ramp:`grey`,range:[0,1]}),L(e,t.provenance,{categories:[n.background,[0,0,0,0],...n.categories.slice(0,3)],alpha:.82})]});export{ie as default};