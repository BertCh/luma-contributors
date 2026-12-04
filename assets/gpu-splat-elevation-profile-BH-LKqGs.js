import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{C as r,D as i,F as a,N as o,_ as s,j as c,v as l,w as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as f}from"./spatial-context-DmS4L1rK.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as m,s as h,t as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as _,l as v}from"./splat-camera-BetDbJH-.js";import{i as y,n as b,r as x}from"./splat-composite-nodes-fbUvS-qP.js";import{t as S}from"./gpu-reduction-3lRYdrui.js";import{i as C,n as w,o as T,r as E,t as D}from"./splat-scene-BBLMb_cA.js";import{a as O,c as k,i as A}from"./splat-frame-port-TZgT9z1c.js";import{t as j}from"./splat-to-dsm-nodes-DzJkdbR1.js";import{u as M}from"./graph-k_NDdRny.js";import{s as N}from"./splat-limits-CvlJG0xx.js";var P=`GPUSplatElevationProfile`,F=`
fn readCamera(word: u32) -> f32 { return camera[cameraOffset + word]; }
`,I=`
fn readStation(index: u32) -> vec2f {
  let base = stationsOffset + 2u * index;
  return vec2f(stations[base], stations[base + 1u]);
}
fn isFiniteStation(station: vec2f) -> bool {
  return isSplatFinite(station.x) && isSplatFinite(station.y);
}
`;function L(e,t,n,r,i,a){return h(e,{id:`${t}-nominal-bounds`,operation:P,invocationCount:2,bindings:[m(`camera`,n),m(`gridBounds`,r,`read_write`)],declarations:`
${C}
${T}
${F}

fn getProfileCellSize(scale: f32) -> f32 {
  let bits = bitcast<u32>(scale);
  let biasedExponent = i32(bits >> 23u);
  let mantissa = (bits & 0x7fffffu) | 0x800000u;
  let powerOfTwo = mantissa == 0x800000u;
  let exponent = select(126, 127, powerOfTwo) - biasedExponent;
  let normalExponent = max(exponent, -126);
  // scale = mantissa * 2^(biasedExponent - 150). Divide the power of two
  // that gives a 24-bit reciprocal significand (or a subnormal significand).
  let power = 173 - biasedExponent - normalExponent;
  let division = divideUint64ByUint32(vec2u(1u << u32(power - 32), 0u), mantissa);
  let quotient = division.quotient.y;
  let twiceRemainder = division.remainder << 1u;
  let increment = twiceRemainder > mantissa
    || (twiceRemainder == mantissa && (quotient & 1u) != 0u);
  let significand = quotient + select(0u, 1u, increment);
  let exponentBits = select(0u, (u32(exponent + 127) << 23u) - 0x800000u, exponent >= -126);
  return bitcast<f32>(exponentBits + significand);
}

fn roundProfileEdge(edge: FrameDyadic, towardPositive: bool) -> f32 {
  if (edge.words.x == 0u) { return 0.0; }
  let negative = edge.negative != 0u;
  let increaseMagnitude = towardPositive != negative;
  let sign = edge.negative << 31u;
  let exponent = edge.exponent + 120;
  if (exponent > 127) {
    return bitcast<f32>(sign | select(0x7f7fffffu, 0x7f800000u, increaseMagnitude));
  }
  let shift = u32(max(1, -125 - exponent));
  if (shift >= 25u) {
    return bitcast<f32>(sign | select(0u, 1u, increaseMagnitude));
  }
  let significand = edge.words.x >> shift;
  let discarded = (edge.words.x & ((1u << shift) - 1u)) != 0u
    || any(edge.words.yzw != vec3u(0u));
  let exponentBits = select(0u, (u32(exponent + 127) << 23u) - 0x800000u, exponent >= -126);
  return bitcast<f32>(sign | (exponentBits + significand + select(0u, 1u, discarded && increaseMagnitude)));
}
`,body:`
let scale = readCamera(${v.scaleX}u + index);
let translation = readCamera(12u + index);
let principal = readCamera(${v.principalPointX}u + index);
var nearEdge = 0.0;
var farEdge = 0.0;
if (isSplatFinite(scale) && scale >= 0x1p-126f
    && isSplatFinite(translation) && isSplatFinite(principal)) {
  let east = index == 0u;
  let direction = select(-1.0, 1.0, east);
  let cellSize = bitcast<u32>(getProfileCellSize(scale));
  let orientedSize = cellSize ^ select(0x80000000u, 0u, east);
  let origin = sumFrameTerms(getFrameProduct(translation, -direction),
    getFrameProduct(principal, bitcast<f32>(orientedSize ^ 0x80000000u)),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  let span = getFrameProduct(select(${a}.0, ${i}.0, east), bitcast<f32>(orientedSize));
  let end = sumFrameTerms(origin, span, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  nearEdge = roundProfileEdge(origin, east);
  farEdge = roundProfileEdge(end, east);
}
gridBounds[gridBoundsOffset + index] = nearEdge;
gridBounds[gridBoundsOffset + index + 2u] = farEdge;
`})}var R=`
fn getSplatNadirOrderedFloat(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  if ((bits << 1u) == 0u) { return 0x80000000u; }
  return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn isSplatInsideNadirBounds(station: vec2f, bounds: vec4f) -> bool {
  let east = getSplatNadirOrderedFloat(station.x);
  let north = getSplatNadirOrderedFloat(station.y);
  return east >= getSplatNadirOrderedFloat(bounds.x)
    && north <= getSplatNadirOrderedFloat(bounds.y)
    && east < getSplatNadirOrderedFloat(bounds.z)
    && north > getSplatNadirOrderedFloat(bounds.w);
}
fn getSplatNadirPixelCoordinate(coordinate: f32, translation: f32, pixelsPerUnit: f32,
    principalPoint: f32, extent: f32) -> f32 {
  if (!isSplatFinite(translation) || !isSplatFinite(principalPoint)) { return -1.0; }
  let offset = coordinate + translation;
  if (!isSplatFinite(offset)) { return -1.0; }
  let projected = offset * pixelsPerUnit + principalPoint;
  if (!isSplatFinite(projected)) { return -1.0; }
  // The station is inside. Keep rounding at the exclusive pixel edge inside the final tile.
  return clamp(projected, 0.0, bitcast<f32>(bitcast<u32>(extent) - 1u));
}
`;function z(e,t,n,r,i,a,o,s,c){return h(e,{id:`${t}-project-stations`,operation:P,invocationCount:n.length,bindings:[m(`stations`,n),...c?[m(`stationCount`,c)]:[],m(`camera`,r),m(`gridBounds`,s),m(`pixelStations`,i,`read_write`)],declarations:`
${C}
${F}
${I}
${R}
fn isNadirCamera() -> bool {
  return all(vec4f(readCamera(0u), readCamera(1u), readCamera(2u), readCamera(3u)) == vec4f(1.0, 0.0, 0.0, 0.0))
    && all(vec4f(readCamera(4u), readCamera(5u), readCamera(6u), readCamera(7u)) == vec4f(0.0, -1.0, 0.0, 0.0))
    && all(vec4f(readCamera(8u), readCamera(9u), readCamera(10u), readCamera(11u)) == vec4f(0.0, 0.0, -1.0, 0.0))
    && readCamera(15u) == 1.0 && isSplatFinite(readCamera(14u));
}

`,body:`
// Negative pixel x encodes outside (-1), nonfinite (-2) or an inactive suffix (-3).
var pixel = vec2f(-1.0);
${c?`if (index >= stationCount[stationCountOffset]) {
  pixel = vec2f(-3.0);
} else {`:``}
  let station = readStation(index);
  let pixelsPerUnit = vec2f(readCamera(${v.scaleX}u), readCamera(${v.scaleY}u));
  if (!isFiniteStation(station)) {
    pixel = vec2f(-2.0);
  } else if (isNadirCamera()
      && isFiniteStation(pixelsPerUnit) && all(pixelsPerUnit >= vec2f(0x1p-126f))) {
    let bounds = vec4f(gridBounds[gridBoundsOffset], gridBounds[gridBoundsOffset + 1u],
      gridBounds[gridBoundsOffset + 2u], gridBounds[gridBoundsOffset + 3u]);
    if (isSplatInsideNadirBounds(station, bounds)) {
      pixel = vec2f(
        getSplatNadirPixelCoordinate(station.x, readCamera(12u), pixelsPerUnit.x, readCamera(${v.principalPointX}u), ${a}.0),
        getSplatNadirPixelCoordinate(-station.y, readCamera(13u), pixelsPerUnit.y, readCamera(${v.principalPointY}u), ${o}.0));
    }
  }
${c?`}`:``}
let base = pixelStationsOffset + 2u * index;
pixelStations[base] = pixel.x;
pixelStations[base + 1u] = pixel.y;
`})}function B(e,t,n,r,i){return h(e,{id:`${t}-ray-slopes`,operation:P,invocationCount:i.length,bindings:[m(`scales`,n.scales),m(`rotations`,n.rotations),m(`camera`,r),m(`slopes`,i,`read_write`)],declarations:`
${C}
${j}
${F}

fn isProfileAxisPermutation(rotation: vec4f) -> bool {
  let magnitudes = bitcast<vec4u>(rotation) & vec4u(0x7fffffffu);
  let largest = max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w));
  let present = select(vec4u(0u), vec4u(1u), magnitudes != vec4u(0u));
  let count = present.x + present.y + present.z + present.w;
  // One, two or four equal-magnitude nonzero quaternion words give a
  // signed Cartesian axis permutation and thus diagonal precision.
  return largest > 0u && largest < 0x7f800000u && count != 3u
    && all(select(magnitudes, vec4u(largest), magnitudes == vec4u(0u)) == vec4u(largest));
}

`,body:`
let scaleIndex = scalesOffset + 3u * index;
let scale = vec3f(scales[scaleIndex], scales[scaleIndex + 1u], scales[scaleIndex + 2u]);
let rotationIndex = rotationsOffset + 4u * index;
let rotation = vec4f(rotations[rotationIndex], rotations[rotationIndex + 1u],
  rotations[rotationIndex + 2u], rotations[rotationIndex + 3u]);
let pixelsPerUnit = vec2f(readCamera(${v.scaleX}u), readCamera(${v.scaleY}u));
var unresolvedWord = 0x7fc00000u;
var slope = vec2f(bitcast<f32>(unresolvedWord));
if (isSplatFinite(scale.x) && isSplatFinite(scale.y) && isSplatFinite(scale.z)
    && all(pixelsPerUnit >= vec2f(0x1p-126f))
    && isSplatFinite(pixelsPerUnit.x) && isSplatFinite(pixelsPerUnit.y)) {
  let normalScales: bool = all(scale >= vec3f(0x1p-126f));
  let axisPermutation = isProfileAxisPermutation(rotation);
  if (normalScales && axisPermutation) {
    slope = vec2f(0.0);
  } else {
    let axes = getSplatRotationMatrix(rotation);
    var participatingScale = scale;
    if (!normalScales) {
      participatingScale = getNadirParticipatingScales(scale, rotation);
    }
    if (all(participatingScale >= vec3f(0x1p-126f))) {
      if (axisPermutation) {
        slope = vec2f(0.0);
      } else {
        slope = getNadirScaledSlope(axes, participatingScale, pixelsPerUnit);
      }
    }
  }
}

let base = slopesOffset + 2u * index;
slopes[base] = slope.x;
slopes[base + 1u] = slope.y;
`})}function V(e,t,n,r,i,a){let o={stationCount:r,stationProducerOverflow:i?.overflow,stationProducerCandidateOverflow:i?.candidateOverflow,stationProducerComplete:i?.complete},s=[r&&`stationCount[stationCountOffset] > ${n}u`,i?.overflow&&`stationProducerOverflow[stationProducerOverflowOffset] != 0u`,i?.candidateOverflow&&`stationProducerCandidateOverflow[stationProducerCandidateOverflowOffset] != 0u`,i?.complete&&`stationProducerComplete[stationProducerCompleteOffset] == 0u`].filter(Boolean),{candidateOverflow:c,stationOverflow:l}=a;return s.length===0&&!l?[]:[h(e,{id:`${t}-station-loss`,operation:P,invocationCount:1,bindings:[...Object.entries(o).flatMap(([e,t])=>t?[m(e,t)]:[]),m(`candidateOverflow`,c,`read_write`),...l?[m(`stationOverflow`,l,`read_write`)]:[]],body:`
let lost = ${s.join(` || `)||`false`};
if (lost) { candidateOverflow[candidateOverflowOffset] = 1u; }
${l?`stationOverflow[stationOverflowOffset] = select(0u, 1u, lost);`:``}
`})]}function H(e){let{surface:t,rayMaximum:n}=e,r=t===`expected`;return{initialize:`
var weightSum = 0.0;
var anchorDepth = 0.0;
var meanOffset = 0.0;
var secondMoment = 0.0;
var numericalFailure = false;
${r?``:`var selectedDepth = 0.0; var hasSelection = false;`}
`,visit:`
let nextWeight = weightSum + weight;
if (isSplatWeightGreater(visitWeight, vec2f(0.0))) {
  var sampleDepth = depth;
  ${n?`
  let center = vec2f(readRecords(recordOffset + 0u),
    readRecords(recordOffset + 1u));
  let slope = readRaySlopes(row);
  if (!isSplatFinite(slope.x) || !isSplatFinite(slope.y)) {
    numericalFailure = true;
  } else {
    let correctedDepth = depth + dot(slope, position - center);
    if (isSplatFinite(correctedDepth)) {
      sampleDepth = correctedDepth;
    } else {
      numericalFailure = true;
    }
  }
  `:``}
  if (weightSum == 0.0) { anchorDepth = sampleDepth; }
  let delta = (sampleDepth - anchorDepth) - meanOffset;
  // Weighted online variance in a frame centred at the first contributing depth.
  if (nextWeight >= 0x1p-126f) {
    meanOffset += (weight / nextWeight) * delta;
    secondMoment += ((weight * (weightSum / nextWeight)) * delta) * delta;
  } else {
    numericalFailure = true;
  }
  ${r?``:`
  if (!hasSelection && splatReachesOpacity(transparencyAfterVisit, ${t===`median`?`0.5`:`readParameters(2u)`}, roundingMask)) {
    selectedDepth = sampleDepth;
    hasSelection = true;
  }
  `}
  weightSum = nextWeight;
}
`,finish:`
var code = 1u;
var dispersion = 0.0;
${r?`let selectedDepth = anchorDepth + meanOffset;`:``}
if (outside) {
  code = 2u;
  if (position.x == -2.0) { code = 3u; }
  if (position.x == -3.0) { code = 5u; }
} else if (truncated && walkWouldContinue) {
  code = 4u;
} else if (hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask)
    ${r?``:`&& hasSelection`}) {
  if (numericalFailure || weightSum < 0x1p-126f) {
    code = 6u;
  } else {
    dispersion = sqrt(secondMoment / weightSum);
    code = select(6u, 0u, isSplatFinite(selectedDepth) && isSplatFinite(dispersion));
  }
}
writeSamples(index, vec4f(selectedDepth, opacity, dispersion, f32(code)));
`}}function U(e,n,r,i,a,o){let s=t(e,`${n}-valid-stations`,`uint32`,r);return[h(e,{id:`${n}-publish`,operation:P,invocationCount:r,bindings:[m(`camera`,i),m(`samples`,a),m(`elevations`,o.elevations,`read_write`),m(`opacity`,o.opacity,`read_write`),m(`dispersion`,o.dispersion,`read_write`),m(`rowStatus`,o.rowStatus,`read_write`),m(`validStations`,s,`read_write`)],declarations:`${C}\n${F}`,body:`
let base = samplesOffset + 4u * index;
var code = u32(samples[base + 3u]);
var elevation = 0.0;
if (code == 0u) {
  // The nadir view is diag(1,-1,-1) plus translation, so view[14] is topElevation.
  elevation = readCamera(14u) - samples[base];
  if (!isSplatFinite(elevation)) { code = 6u; }
}
let valid = code == 0u;
elevations[elevationsOffset + index] = select(0.0, elevation, valid);
opacity[opacityOffset + index] = samples[base + 1u];
dispersion[dispersionOffset + index] = select(0.0, samples[base + 2u], valid);
rowStatus[rowStatusOffset + index] = code;
validStations[validStationsOffset + index] = select(0u, 1u, valid);
`}),...new S({id:`${n}-valid-count`,operation:`sum`,input:s,output:o.status.validCount}).getCommandNodes(e)]}var W=`gpu-splat-elevation-profile`,G=`GPUSplatElevationProfile`,K=[`elevations`,`opacity`,`dispersion`,`rowStatus`,`status`],q=[`validCount`,`candidateOverflow`,`stationOverflow`],J=[`overflow`,`candidateOverflow`,`complete`],Y=1048576;function X(e,t){let n=Float32Array.of(e),r=n[0];if(t*r>=t*e)return r;let i=new Uint32Array(n.buffer);return i[0]=r===0?t===1?1:2147483649:i[0]+(r>0?t:-t),n[0]}function Z(e,t,n,r){let i=new DataView(new ArrayBuffer(8)),[a,o]=[r*e,t].map(e=>{i.setFloat64(0,e);let t=i.getBigUint64(0),n=Number(t>>52n&2047n),r=t&4503599627370495n|(n?1n<<52n:0n);return{significand:t>>63n?-r:r,exponent:Math.max(1,n)-1075}}),s=Math.min(a.exponent,o.exponent),c=(a.significand<<BigInt(a.exponent-s))+(o.significand*BigInt(n)<<BigInt(o.exponent-s));if(c===0n)return 0;let l=c<0n?-c:c,u=Math.max(0,l.toString(2).length-24,-149-s),d=1n<<BigInt(u),f=c>0n?(c+d-1n)/d:c/d,p=Number(f)*2**(s+u);return r*(f===0n?-0:p)}function ee(e){return _(W,e),Float32Array.of(X(e.westEdge,1),X(e.northEdge,-1),Z(e.westEdge,e.cellSize,e.width,1),Z(e.northEdge,e.cellSize,e.height,-1))}var te={VALID:0,NO_SURFACE:1,OUTSIDE:2,INVALID_STATION:3,TRUNCATED:4,INACTIVE:5,NUMERICAL_FAILURE:6};function ne(t,n){let r=W,i=(t?.length??0)/2;e(r,Number.isInteger(i)&&i>=2&&i-2<=4294967295,`path must contain at least two XY vertices with uint32 segment indices`);let{spacing:a,stationCount:o}=n??{};e(r,a===void 0!=(o===void 0),`provide exactly one of spacing and stationCount`),o===void 0?e(r,a!==void 0&&Number.isFinite(a)&&a>0,`spacing must be finite and positive`):s(r,`stationCount`,o,2,Y,`GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT`);let c=[],l=0,u=0;for(let e=0;e<i;e++){let n=e*2;if(d(r,`path[${n}]`,t[n]),d(r,`path[${n+1}]`,t[n+1]),e===0)continue;let i=Math.hypot(t[n]-t[n-2],t[n+1]-t[n-1]);if(i===0)continue;let a=i-u,o=l+a;u=o-l-a,c.push({index:e-1,start:l,end:o,length:i}),l=o}d(r,`path length`,l,0);let f=o??1;if(a!==void 0&&l>0){let e=Math.max(1,Math.ceil(l/a));Q(e*a,l)||e++,e>1&&Q((e-1)*a,l)&&e--,f=e+1,s(r,`stationCount from spacing`,f,2,Y,`GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT`)}let p=new Float32Array(2*f),m=new Float32Array(f),h=new Uint32Array(f),g=0;for(let e=0;e<f;e++){let n=e+1===f,r=n?l:a===void 0?l*e/(f-1):a*e;for(m[e]=r;g+1<c.length&&Q(r,c[g].end);)g++;let o=c[g];h[e]=o?.index??0;let s=e*2;if(n||e===0||!o){let e=n?2*(i-1):0;p[s]=t[e],p[s+1]=t[e+1]}else{let e=2*o.index,n=Math.min(1,Math.max(0,(r-o.start)/o.length));p[s]=t[e]+n*(t[e+2]-t[e]),p[s+1]=t[e+1]+n*(t[e+3]-t[e+1])}}return{positions:p,distances:m,segmentIndices:h}}function Q(e,t){return t-e<=4*2**-52*t}function $(e={},t=W){let n=e.minimumAlpha??.00392156862745098,r=e.minimumOpacity??.00392156862745098,i=e.firstSurfaceOpacity??.5;return y(t,`minimumAlpha`,n),y(t,`minimumOpacity`,r),y(t,`firstSurfaceOpacity`,i),new Float32Array([n,r,i])}var re=class{id;estimatedCommandNodeCount;spatialContext;frame;scene;stations;parameters;gridBounds;output;maximumTileSplats;initialParameterValues;emptyPlan;hooks;stationCount;stationStatus;views;boundViews;constructor(t){let r=n(t,[`id`,`frame`,`scene`,`stations`,`stationCount`,`stationStatus`,`surface`,`splatDepth`,`parameters`,`gridBounds`,`minimumAlpha`,`minimumOpacity`,`firstSurfaceOpacity`,`maximumTileSplats`,`spatialContext`,`output`]),i=r.id??W;this.id=i,e(i,r.frame!=null,`frame must be given`);let d=n(r.frame,[`cameraKind`,`cameraParameters`,`width`,`height`,`tileSize`,`rowCount`,`records`,`tileOffsets`,`sceneRows`,`status`]);e(i,d.cameraKind===`orthographic`,`frame.cameraKind must be 'orthographic' (nadir)`),s(i,`frame.rowCount`,d.rowCount,0,M,`GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT`);let p={...d,status:A(i,d.status)};this.frame=k(i,p).frame,this.spatialContext=f(i,r.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`});let m=r.surface??`first-surface`;e(i,[`first-surface`,`expected`,`median`].includes(m),`surface must be 'first-surface', 'expected' or 'median'`);let h=r.splatDepth??`ray-maximum`;e(i,h===`ray-maximum`||h===`center`,`splatDepth must be 'ray-maximum' or 'center'`),e(i,h===`center`?r.scene===void 0:r.scene!=null,`scene must be supplied for splatDepth 'ray-maximum' and omitted for 'center'`);let g=r.scene&&D(r.scene);if(g){let t=w(i,g);e(i,t===d.rowCount,`scene must have ${d.rowCount} rows to match frame.rowCount`)}let _=r.stations;c(_,[`float32x2`],`${i} stations`);let v=_.length;s(i,`stations.length`,v,0,Y,`GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT`),this.stations=_,this.stationCount=r.stationCount,this.stationCount!==void 0&&(c(this.stationCount,[`uint32`],`${i} stationCount`),o(i,`stationCount`,this.stationCount,1));let y=O(i,`stationStatus`,r.stationStatus,J);this.stationStatus=y,this.scene=h===`ray-maximum`&&v>0&&d.rowCount>0&&d.sceneRows.length>0?g:void 0;let b=r.maximumTileSplats??4096;s(i,`maximumTileSplats`,b,1,N,`GPU_SPLAT_MAXIMUM_TILE_SPLATS`),this.maximumTileSplats=b,this.parameters=r.parameters,r.parameters&&(c(r.parameters,[`float32`],`${i} parameters`),o(i,`parameters`,r.parameters,3)),this.initialParameterValues=r.parameters?void 0:$(r,i),this.gridBounds=r.gridBounds,r.gridBounds&&(c(r.gridBounds,[`float32`],`${i} gridBounds`),o(i,`gridBounds`,r.gridBounds,4)),this.hooks=H({surface:m,rayMaximum:this.scene!==void 0}),e(i,r.output!=null,`output must be given`);let S=n(r.output,K);E(i,S.status,q);let C=n(S.status,q);this.output={...S,status:C};for(let[e,t,n,r]of[[`elevations`,S.elevations,`float32`,v],[`opacity`,S.opacity,`float32`,v],[`dispersion`,S.dispersion,`float32`,v],[`rowStatus`,S.rowStatus,`uint32`,v],[`status.validCount`,C.validCount,`uint32`,1],[`status.candidateOverflow`,C.candidateOverflow,`uint32`,1]])c(t,[n],`${i} output.${e}`),o(i,`output.${e}`,t,r);C.stationOverflow!==void 0&&(c(C.stationOverflow,[`uint32`],`${i} output.status.stationOverflow`),o(i,`output.status.stationOverflow`,C.stationOverflow,1));let T={"output.elevations":S.elevations,"output.opacity":S.opacity,"output.dispersion":S.dispersion,"output.rowStatus":S.rowStatus,"output.status.validCount":C.validCount,"output.status.candidateOverflow":C.candidateOverflow,"output.status.stationOverflow":C.stationOverflow},j={"frame.cameraParameters":d.cameraParameters,"frame.records":d.records,"frame.tileOffsets":d.tileOffsets,"frame.sceneRows":d.sceneRows,...Object.fromEntries(Object.entries(this.frame.status).map(([e,t])=>[`frame.status.${e}`,t]))},P={stations:_,stationCount:this.stationCount,...Object.fromEntries(Object.entries(y).map(([e,t])=>[`stationStatus.${e}`,t])),parameters:r.parameters,gridBounds:r.gridBounds,...j,"scene.positions":g?.positions,"scene.scales":g?.scales,"scene.rotations":g?.rotations,"scene.opacities":g?.opacities,"scene.colors":g?.colors,"scene.semanticIds":g?.semanticIds,"scene.mask":g?.mask};u(i,T,P);let F=new Map;for(let[t,n]of Object.entries(T)){if(n===void 0)continue;let r=n.buffer.defaultBuffer?a(n.buffer.defaultBuffer):n.buffer,o=F.get(r);e(i,o===void 0,`${t} must use a separate output buffer from ${o}`),F.set(r,t)}this.views=[...Object.values(P),...Object.values(T)];let I=d.rowCount>0&&d.sceneRows.length>0;this.boundViews={stationCount:this.stationCount,"stationStatus.overflow":y.overflow,"stationStatus.candidateOverflow":y.candidateOverflow,"stationStatus.complete":y.complete,"frame.status.overflow":this.frame.status.overflow,"frame.status.precisionCullCount":this.frame.status.precisionCullCount,"output.status.validCount":C.validCount,"output.status.candidateOverflow":C.candidateOverflow,"output.status.stationOverflow":C.stationOverflow,"frame.tileOffsets":I&&(v>0||d.sceneRows.length>b)?d.tileOffsets:void 0,...v>0&&{...T,stations:_,parameters:this.parameters,gridBounds:this.gridBounds,"frame.cameraParameters":d.cameraParameters,"frame.records":I?d.records:void 0,"frame.sceneRows":I?d.sceneRows:void 0,"scene.scales":this.scene?.scales,"scene.rotations":this.scene?.rotations}};let L=Number(!!(this.stationCount||y.overflow||y.candidateOverflow||y.complete||C.stationOverflow));if(v===0)this.emptyPlan=x({id:i,operation:G,frame:this.frame,dispatch:{kind:`positions`,positions:_},maximumTileSplats:b,candidateOverflow:C.candidateOverflow,finish:``}),this.estimatedCommandNodeCount=this.emptyPlan.estimatedCommandNodeCount+1+L;else{let e=1+Math.max(1,Math.ceil(Math.log2(v)/8));this.estimatedCommandNodeCount=4+Number(this.gridBounds===void 0)+Number(this.scene!==void 0)+Number(this.initialParameterValues!==void 0)+e+L}l(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,frame:a,scene:o,stations:c,parameters:l,output:u,emptyPlan:d}=this,f=c.length;i(n,e,this.views),p(e,n,this.boundViews);for(let[t,i,c]of[[`nominal bounds scratch`,!d&&!this.gridBounds?16:0,`supply gridBounds`],[`station scratch`,f*16,`reduce stations.length`],[`ray slope scratch`,o?a.rowCount*8:0,`reduce frame.rowCount`]])r(e.device,n,t,i,c),s(n,`${t} byteLength`,i,0,e.device.limits.maxBufferSize,`device.limits.maxBufferSize`);let m=()=>V(e,n,f,this.stationCount,this.stationStatus,u.status);if(d)return[...b(e,d),g(e,{id:`${n}-valid-count`,operation:G,view:u.status.validCount,type:`u32`,value:`0u`}),...m()];let h=t(e,`${n}-pixel-stations`,`float32x2`,f),_=t(e,`${n}-samples`,`float32x4`,f),v=this.gridBounds??t(e,`${n}-nominal-grid-bounds`,`float32`,4),y=o?t(e,`${n}-ray-slopes`,`float32x2`,a.rowCount):void 0,S=x({id:n,operation:G,frame:a,dispatch:{kind:`positions`,positions:h},initialParameterValues:this.initialParameterValues,includePreciseCompositing:!0,maximumTileSplats:this.maximumTileSplats,parameters:l,inputs:y?{raySlopes:y}:void 0,outputs:{samples:_},candidateOverflow:u.status.candidateOverflow,...this.hooks});return[...this.gridBounds?[]:[L(e,n,a.cameraParameters,v,a.width,a.height)],z(e,n,c,a.cameraParameters,h,a.width,a.height,v,this.stationCount),...o&&y?[B(e,n,o,a.cameraParameters,y)]:[],...b(e,S),...U(e,n,f,a.cameraParameters,_,u),...m()]}};export{ne as a,$ as i,te as n,R as o,ee as r,L as s,re as t};