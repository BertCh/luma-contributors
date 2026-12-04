import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{t as n}from"./gpu-raster-DyQ7IG51.js";import{c as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{D as a,M as o,N as s,O as c,_ as l,j as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as m,n as h}from"./gpu-polygon-triangulation-B52DfEnC.js";import{p as g,r as _}from"./wgsl-common-BKrfDSni.js";import{b as v,s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as b,i as x,r as S,t as ee}from"./gpu-raster-fractional-coverage-rWczGVMv.js";import{n as C,r as w,t as te}from"./gpu-raster-fractional-zonal-distribution-C_zbhvgs.js";import{b as T,c as E,d as ne,i as D,r as O}from"./raster-band-utils-CSuUYOxG.js";import{l as k}from"./raster-algebra-utils-Dg4-pR1C.js";import{i as A}from"./raster-expansion-utils-Cvwnu3CN.js";import{r as j}from"./raster-storage-preflight-7PdhsIKy.js";import{t as M}from"./gpu-scan-DYqXBYCv.js";import{b as re}from"./spatial-context-DmS4L1rK.js";import{a as N}from"./spatial-frame-DJCrTFVk.js";import{a as P,n as F}from"./raster-grid-metadata-DO6MhI3g.js";import{t as ie}from"./dggs-DHUGOOTR.js";import{n as ae}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as oe}from"./raster-fractional-inverse-wgsl-Dj03ZwD8.js";import{n as se}from"./define-run-CmSjKmXo.js";import{L as ce}from"./pointer-overlay-BrluZLp7.js";import{Ig as le}from"./entry-preview-BpX85BBF.js";function ue(e){switch(e){case`h3`:return 11;case`a5`:return 6;case`s2`:case`quadkey`:case`geohash`:return 5;default:throw Error(`Unsupported DGGS boundary family ${e}`)}}var de=8;function I(e,t=[0,0],n=new Float32Array(de)){let r=`getGPURasterCellExchangeParameterValues`;p(r,`localOrigin[0]`,t[0]),p(r,`localOrigin[1]`,t[1]);let[i,a,o,s,c,l]=e.affine;return S({...e,affine:[i,a,o-t[0],s,c,l-t[1]]},n)}var fe=65536,L=2**23;function R(e,n){t(e,typeof n==`object`&&!!n,`grid must be a raster grid`);let r=i(n,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);return t(e,Array.isArray(r.affine)&&r.affine.length===6&&Array.from(r.affine).every(Number.isFinite),`grid.affine must have six finite coefficients`),F(r)}function z(e){return i(e,[`cells`,`wordOrder`,`boundaries`,`boundaryCounts`,`boundaryStride`])}function B(e,t,n,r,i){u(n,[r],{id:e,contributor:e},t),i!==void 0&&s(e,t,n,i)}function V(t,n){let r=ue(`h3`),i=n.boundaryStride??r;l(t,`geometry.boundaryStride`,i,3,r),e(t,`geometry.wordOrder`,n.wordOrder??`little-endian`,[`little-endian`,`high-low`]),B(t,`geometry.cells`,n.cells,`uint32x2`);let a=n.cells.length;return l(t,`geometry.cells length`,a,1,fe),B(t,`geometry.boundaries`,n.boundaries,`float32x2`,a*i),B(t,`geometry.boundaryCounts`,n.boundaryCounts,`uint32`,a),i}function H(n,r,i,a){let o=P(n,r);c(n,`grid.width`,r.width,L),c(n,`grid.height`,r.height,L),e(n,`grid.pixelInterpretation`,r.pixelInterpretation,[`area`,`point`]),t(n,i?.coordinateSpace===`planar`&&i.metric===`native`,`spatialContext must declare planar coordinates and the native metric`);let s=r.coordinateReferenceSystem?.authority?.trim(),u=i.frame;t(n,typeof s==`string`&&s.length>0&&u?.kind===`crs`&&u.crs?.trim()===s,`spatialContext.frame.crs must match the projected grid.coordinateReferenceSystem.authority`);let d=N(s.toUpperCase()),f=u.unit??d;t(n,d?.degreesPerUnit===void 0&&f?.degreesPerUnit===void 0&&f?.metersPerUnit!==void 0&&Number.isFinite(f.metersPerUnit)&&f.metersPerUnit>0,`spatialContext.frame.crs must be projected with a known or declared positive linear unit`),re(n,i,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`area`}),B(n,`parameters`,a,`float32`),l(n,`parameters length`,a.length,de);try{I(r,[r.affine[2],r.affine[5]])}catch(e){throw Error(`${n} grid.affine must pack finite invertible float32 axes and area`,{cause:e})}return o}function U(e,n,r,i){t(e,typeof r==`object`&&!!r,`${n} must be a map`),o(e,r,i,e=>`${n}.${String(e)} must be one of ${i.join(`, `)}`)}function W(e){return{"geometry.cells":e.cells,"geometry.boundaries":e.boundaries,"geometry.boundaryCounts":e.boundaryCounts}}function pe(e){return{width:e.width,height:e.height,affine:[1,0,0,0,1,0],pixelInterpretation:`area`}}function G(e,t){return(n,r,i)=>v(e,`${t}-internal-${n}`,r,i)}var me=`
${g}
fn finitePoint(position: vec2f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y);
}
fn exchangePosition(vertex: u32) -> vec2f {
  let base = positionsOffset + 2u * vertex;
  return vec2f(positions[base], positions[base + 1u]);
}`,he=`
${oe}
fn setting(slot: u32) -> f32 { return settings[settingsOffset + slot]; }
`;function ge(e){return`
${me}
${b(e)}
fn edgePixelCoordinates(vertex: u32) -> vec2f {
  return point(vertex) - vec2f(FRACTIONAL_BOUNDARY_SHIFT);
}`}var _e=`
${me}
${he}
fn centerPixelCoordinates(vertex: u32) -> vec2f {
  let position = exchangePosition(vertex) - vec2f(setting(0u), setting(1u));
  let columnX = setting(2u);
  let rowX = setting(3u);
  let columnY = setting(4u);
  let rowY = setting(5u);
  if (rowX == 0.0 && columnY == 0.0) {
    return vec2f(
      fractionalDivide(fractionalValue(position.x), fractionalValue(columnX)),
      fractionalDivide(fractionalValue(position.y), fractionalValue(rowY))
    );
  }
  let determinant = fractionalProductDifference(columnX, rowY, rowX, columnY);
  let column = fractionalProductDifference(rowY, position.x, rowX, position.y);
  let row = fractionalProductDifference(columnX, position.y, columnY, position.x);
  return vec2f(fractionalDivide(column, determinant), fractionalDivide(row, determinant));
}
`,K={polygon:1,sampleCenter:2,outside:3,unresolved:4};function ve(){return`
${g}
${he}
fn usableAffine() -> bool {
  if (!isFiniteValue(setting(0u)) || !isFiniteValue(setting(1u)) ||
      !isFiniteValue(setting(2u)) || !isFiniteValue(setting(3u)) ||
      !isFiniteValue(setting(4u)) || !isFiniteValue(setting(5u)) ||
      !isFiniteValue(setting(6u)) || setting(6u) == 0.0) {
    return false;
  }
  let determinant = fractionalProductDifference(setting(2u), setting(5u), setting(3u), setting(4u));
  return isFiniteValue(determinant.significand) && determinant.significand != 0.0;
}`}function ye(e){return`
${ie.source}
fn validCellKey(row: u32) -> bool {
  let base = cellsOffset + 2u * row;
  let words = vec2u(cells[base], cells[base + 1u]);
  return dggs_h3_is_valid_cell_id(${e===`high-low`?`words`:`words.yx`});
}`}function be(e,t,n,r){let{outside:i,polygon:a,unresolved:o}=K,s=t?`modes[modesOffset + row] = ${o}u;`:`atomicAdd(&unresolvedCount[unresolvedCountOffset], 1u);`;return`
${t?_:``}
${ae}
const BOUNDARY_STRIDE: u32 = ${e}u;

fn ringEdgesConflict(firstStart: vec2f, firstEnd: vec2f, secondStart: vec2f, secondEnd: vec2f) -> bool {
  if (any(max(firstStart, firstEnd) < min(secondStart, secondEnd)) ||
      any(max(secondStart, secondEnd) < min(firstStart, firstEnd))) {
    return false;
  }
  let firstSide = orientSign(firstStart, firstEnd, secondStart);
  let secondSide = orientSign(firstStart, firstEnd, secondEnd);
  let thirdSide = orientSign(secondStart, secondEnd, firstStart);
  let fourthSide = orientSign(secondStart, secondEnd, firstEnd);
  // An uncertified predicate cannot establish that a ring is simple. With overlapping bounds,
  // the two closed straddle tests also catch collinear overlap and endpoint contact.
  return firstSide == 2 || secondSide == 2 || thirdSide == 2 || fourthSide == 2 ||
    (firstSide * secondSide <= 0 && thirdSide * fourthSide <= 0);
}

fn prepareRing(row: u32) -> u32 {
  var count = counts[countsOffset + row];
  if (count < 3u || count > BOUNDARY_STRIDE) { return 0u; }
  let first = row * BOUNDARY_STRIDE;
  let anchor = exchangePosition(first);
  if (!finitePoint(anchor)) { return 0u; }
  if (all(exchangePosition(first + count - 1u) == anchor)) { count -= 1u; }
  if (count < 3u) { return 0u; }

  var doubleArea = 0.0;
  for (var corner = 0u; corner < count; corner++) {
    let previous = exchangePosition(first + corner);
    let following = exchangePosition(first + (corner + 1u) % count);
    if (!finitePoint(previous) || !finitePoint(following) || all(previous == following)) { return 0u; }
    let relativePrevious = previous - anchor;
    let relativeFollowing = following - anchor;
    doubleArea += relativePrevious.x * relativeFollowing.y - relativePrevious.y * relativeFollowing.x;
    // At most 44 nonadjacent pairs in an 11-vertex ring. The closing edge is adjacent to edge zero.
    let end = select(count, count - 1u, corner == 0u);
    for (var other = corner + 2u; other < end; other++) {
      let otherStart = exchangePosition(first + other);
      let otherEnd = exchangePosition(first + (other + 1u) % count);
      if (ringEdgesConflict(previous, following, otherStart, otherEnd)) { return 0u; }
    }
  }
  let area = 0.5 * abs(doubleArea);
  if (!isFiniteValue(area) || area <= 0.0) { return 0u; }
  ${t?`cellArea[cellAreaOffset + row] = area;
  modes[modesOffset + row] = ${a}u;
  if (affineValid[affineValidOffset] == 0u) { return 0u; }`:``}

  let pixelAnchor = edgePixelCoordinates(first);
  var minimum = pixelAnchor;
  var maximum = pixelAnchor;
  var previous = vec2f(0.0);
  var pixelDoubleArea = 0.0;
  for (var corner = 0u; corner < count; corner++) {
    let position = edgePixelCoordinates(first + corner);
    if (!finitePoint(position)) {
      ${s}
      return 0u;
    }
    minimum = min(minimum, position);
    maximum = max(maximum, position);
    let relative = position - pixelAnchor;
    pixelDoubleArea += previous.x * relative.y - previous.y * relative.x;
    previous = relative;
    let base = preparedOffset + 2u * (first + corner);
    prepared[base] = position.x;
    prepared[base + 1u] = position.y;
  }
  if (any(maximum <= vec2f(0.0)) || any(minimum >= vec2f(${n}.0, ${r}.0))) {
    ${t?`modes[modesOffset + row] = ${i}u;`:``}
    return 0u;
  }
  if (!isFiniteValue(pixelDoubleArea) || pixelDoubleArea == 0.0) {
    ${s}
    return 0u;
  }
  return count;
}`}function xe(e,t){let{id:n,operation:r,geometry:i,boundaryStride:a}=t,o=i.cells.length,s=i.boundaries.length,c=G(e,n),l=c(`positions`,`float32x2`,s),u=c(`prepared-positions`,`float32x2`,s),d=c(`ring-counts`,`uint32`,o+1),f=c(`feature-offsets`,`uint32`,o+1),p=c(`polygon-offsets`,`uint32`,o+1),m=c(`ring-offsets`,`uint32`,o+1),h=c(`row-modes`,`uint32`,o),_=c(`affine-valid`,`uint32`,1),v=t.direction===`aggregate`?t:void 0,b=t.direction===`burn`?t:void 0,x=c(`pixel-affine`,`float32`,v?8:4),S=v?c(`median-probability`,`float32`,1):void 0;return{nodes:[y(e,{id:`${n}-initialize-layout`,operation:r,invocationCount:o+1,bindings:[{name:`features`,view:f,type:`u32`,access:`read_write`},{name:`polygons`,view:p,type:`u32`,access:`read_write`},{name:`identity`,view:x,type:`f32`,access:`read_write`},{name:`settings`,view:t.parameters,type:`f32`,access:`read`},{name:`affineValid`,view:_,type:`u32`,access:`read_write`},...v&&S?[{name:`probability`,view:S,type:`f32`,access:`read_write`},{name:`approximation`,view:v.approximation,type:`u32`,access:`read_write`}]:[],...b?[{name:`unresolvedCount`,view:b.unresolvedCount,type:`u32`,access:`read_write`}]:[]],declarations:ve(),body:`
features[featuresOffset + index] = index;
polygons[polygonsOffset + index] = index;
if (index != 0u) { return; }
affineValid[affineValidOffset] = u32(usableAffine());
identity[identityOffset] = 0.0;
identity[identityOffset + 1u] = 0.0;
identity[identityOffset + 2u] = 1.0;
${v?`
identity[identityOffset + 3u] = 0.0;
identity[identityOffset + 4u] = 0.0;
identity[identityOffset + 5u] = 1.0;
identity[identityOffset + 6u] = 1.0;
identity[identityOffset + 7u] = 0.0;
probability[probabilityOffset] = 0.5;
approximation[approximationOffset] = 0u;`:`
identity[identityOffset + 3u] = 1.0;
unresolvedCount[unresolvedCountOffset] = 0u;`}
`}),y(e,{id:`${n}-select-cell-rows`,operation:r,invocationCount:o,bindings:[{name:`cells`,view:i.cells,type:`u32`,access:`read`},...b||v?.centerSampleMask?[{name:`affineValid`,view:_,type:`u32`,access:`read`}]:[],{name:`modes`,view:h,type:`u32`,access:`read_write`},...v?.centerSampleMask?[{name:`sampleMask`,view:v.centerSampleMask,type:`u32`,access:`read`},{name:`approximation`,view:v.approximation,type:`atomic<u32>`,access:`read_write`}]:[],...b?[{name:`cellValues`,view:b.values,type:`f32`,access:`read`}]:[],...b?.mask?[{name:`mask`,view:b.mask,type:`u32`,access:`read`}]:[],...b?.inputComplete?[{name:`inputComplete`,view:b.inputComplete,type:`u32`,access:`read`}]:[]],declarations:`${ye(i.wordOrder??`little-endian`)}
${b?g:``}`,body:`
let eligible = validCellKey(index)
  ${b?`&& affineValid[affineValidOffset] != 0u && isFiniteValue(cellValues[cellValuesOffset + index])`:``}
  ${b?.mask?`&& mask[maskOffset + index] != 0u`:``}
  ${b?.inputComplete?`&& inputComplete[inputCompleteOffset] == 1u`:``};
var mode = u32(eligible);
${v?.centerSampleMask?`
if (eligible && sampleMask[sampleMaskOffset + index] != 0u) {
  mode = 0u;
  if (affineValid[affineValidOffset] != 0u) {
    mode = ${K.sampleCenter}u;
    atomicOr(&approximation[approximationOffset], 1u);
  }
}`:``}
modes[modesOffset + index] = mode;
`}),y(e,{id:`${n}-prepare-cell-rings`,operation:r,invocationCount:o+1,bindings:[{name:`positions`,view:i.boundaries,type:`f32`,access:`read`},{name:`counts`,view:i.boundaryCounts,type:`u32`,access:`read`},{name:`settings`,view:t.parameters,type:`f32`,access:`read`},{name:`modes`,view:h,type:`u32`,access:v?`read_write`:`read`},{name:`prepared`,view:u,type:`f32`,access:`read_write`},{name:`liveCounts`,view:d,type:`u32`,access:`read_write`},...v?[{name:`cellArea`,view:v.cellArea,type:`f32`,access:`read_write`},{name:`affineValid`,view:_,type:`u32`,access:`read`}]:[],...b?[{name:`unresolvedCount`,view:b.unresolvedCount,type:`atomic<u32>`,access:`read_write`}]:[]],declarations:`${ge(t.grid.pixelInterpretation)}
${be(a,!!v,t.grid.width,t.grid.height)}`,body:`
liveCounts[liveCountsOffset + index] = 0u;
if (index == ${o}u) { return; }
${v?`cellArea[cellAreaOffset + index] = getNaN();`:``}
if (modes[modesOffset + index] == ${K.polygon}u) {
  ${v?`modes[modesOffset + index] = 0u;`:``}
  liveCounts[liveCountsOffset + index] = prepareRing(index);
}
`}),...new M({id:`${n}-internal-ring-scan`,input:d,output:m,mode:`exclusive`}).getCommandNodes(e),y(e,{id:`${n}-pack-cell-rings`,operation:r,invocationCount:s,bindings:[{name:`prepared`,view:u,type:`f32`,access:`read`},{name:`rings`,view:m,type:`u32`,access:`read`},{name:`ringPositions`,view:l,type:`f32`,access:`read_write`}],body:`
let row = index / ${a}u;
let corner = index % ${a}u;
let start = rings[ringsOffset + row];
let end = rings[ringsOffset + row + 1u];
// Live writers are strictly below the terminal offset. The unused tail has disjoint writers.
if (corner < end - start) {
  let destination = ringPositionsOffset + 2u * (start + corner);
  ringPositions[destination] = prepared[preparedOffset + 2u * index];
  ringPositions[destination + 1u] = prepared[preparedOffset + 2u * index + 1u];
}
if (index >= rings[ringsOffset + ${o}u]) {
  ringPositions[ringPositionsOffset + 2u * index] = 0.0;
  ringPositions[ringPositionsOffset + 2u * index + 1u] = 0.0;
}
`})],positions:l,featureOffsets:f,polygonOffsets:p,ringOffsets:m,rowModes:h,affineValid:_,identityParameters:x,probability:S}}var q=`GPURasterToH3`,Se=4194304,Ce=4096,we=32,Te=512,J=[`complete`,`candidateOverflow`,`approximation`,`unresolvedCount`],Ee=w.INCOMPLETE_COVERAGE|w.INVALID_TUPLE|w.NON_FINITE_RESULT,Y=[`candidateOverflow`,`overflow`],De=class{id;props;estimatedCommandNodeCount;boundaryStride;pixelCount;candidateCapacity;constructor(a){let o=i(a,[`id`,`grid`,`spatialContext`,`input`,`geometry`,`parameters`,`centerSampling`,`tupleCapacity`,`candidateCapacity`,`output`]);this.id=o.id??`raster-to-h3`;let s=this.id;t(s,!!o.spatialContext,`spatialContext must declare a projected planar frame`),t(s,!!o.geometry,`geometry must supply H3 cells and projected boundaries`),t(s,!!o.output,`output must supply caller-owned views`);let c=i(o.output,[`mean`,`validity`,`cellArea`,`coveredArea`,`validArea`,`status`,`coverage`]);U(s,`output.status`,c.status,J);let{coverage:u}=c,m;if(u!==void 0){t(s,typeof u==`object`&&!!u,`output.coverage must be a map`);let{status:e}=i(u,[`status`]);U(s,`output.coverage.status`,e,Y),m=Object.freeze({status:i(e,Y)})}t(s,o.input!==null&&typeof o.input==`object`,`input must supply a raster band buffer or texture`);let h=Object.freeze(E(new Proxy(o.input,{get(e,n){let r=Reflect.get(e,n);return n===`storage`&&t(s,typeof r==`object`&&!!r,`input.storage must be a raster band buffer or texture`),r}})));e(s,`input.storage.kind`,h.storage.kind,[`buffer`,`texture`]);let g=Object.freeze({...o,grid:R(s,o.grid),spatialContext:r(o.spatialContext),geometry:z(o.geometry),input:h,centerSampling:o.centerSampling&&i(o.centerSampling,[`positions`,`mask`]),output:Object.freeze({...c,status:i(c.status,J),coverage:m})});this.props=g,this.pixelCount=H(s,g.grid,g.spatialContext,g.parameters),this.boundaryStride=V(s,g.geometry),A(s,`input`,g.input),T(s,g.input,g.grid),p(s,`input.scale`,g.input.scale??1),p(s,`input.offset`,g.input.offset??0),g.input.storage.kind===`buffer`&&new n({id:`${s} input`,metadata:g.grid,bands:[g.input]});let _=g.geometry.cells.length,{centerSampling:v,output:y}=g;v&&(B(s,`centerSampling.positions`,v.positions,`float32x2`,_),B(s,`centerSampling.mask`,v.mask,`uint32`,_)),l(s,`tupleCapacity`,g.tupleCapacity,1,C),this.candidateCapacity=g.candidateCapacity??Math.min(_*this.pixelCount,Se),l(s,`candidateCapacity`,this.candidateCapacity,0,Se);let[b,S,,ee,w]=g.grid.affine;t(s,Number.isFinite(Math.fround(Math.abs(b*w-S*ee)*g.tupleCapacity)),`grid.affine pixel area times tupleCapacity must fit finite float32`);for(let e of[`mean`,`cellArea`,`coveredArea`,`validArea`])B(s,`output.${e}`,y[e],`float32`,_);B(s,`output.validity`,y.validity,`uint32`,_);for(let e of J)B(s,`output.status.${e}`,y.status[e],`uint32`,1);let{status:te,coverage:ne,...D}=y,O=ne?.status;if(O)for(let e of Y)B(s,`output.coverage.status.${e}`,O[e],`uint32`,1);let j={...D,...te,"output.coverage.status.overflow":O?.overflow,"output.coverage.status.candidateOverflow":O?.candidateOverflow};k(s,j),f(s,j,{...W(g.geometry),parameters:g.parameters,"centerSampling.positions":v?.positions,"centerSampling.mask":v?.mask,"input.storage.values":g.input.storage.kind===`buffer`?g.input.storage.values:void 0,"input.validity":g.input.validity}),this.estimatedCommandNodeCount=16+Ce+we*Math.ceil(this.candidateCapacity/x)+Te,d(s,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n}=this,{output:r,centerSampling:i,tupleCapacity:o}=n,s=n.geometry.cells.length,c=n.geometry.boundaries.length,{status:l,coverage:u,...d}=r,f=u?.status,p=[...Object.values(W(n.geometry)),n.parameters,i?.positions,i?.mask,...O(n.input),...Object.values(d),...Object.values(l),f?.overflow,f?.candidateOverflow];a(t,e,p),ne(t,e,n.input,[]),m(e.device,t,c,s,s),j(e,t,p,{"projected ring planes":c*8,"triangle indices":h(c,s,s)*4,"indexed candidate tile":x*8,"polygon offset planes":(s+1)*4,"canonical raster planes":this.pixelCount*4,"zonal tuple records":o*28,"zonal summary":s*48});let v=xe(e,{id:t,operation:q,direction:`aggregate`,geometry:n.geometry,boundaryStride:this.boundaryStride,parameters:n.parameters,grid:n.grid,centerSampleMask:i?.mask,approximation:l.approximation,cellArea:r.cellArea}),b=G(e,t),S={zoneIds:b(`coverage-zone-rows`,`uint32`,o),cellIds:b(`coverage-pixel-rows`,`uint32`,o),fractions:b(`coverage-fractions`,`float32`,o),status:{count:b(`coverage-count`,`uint32`,1),requiredCount:b(`coverage-required-count`,`uint32`,1),overflow:f?.overflow??b(`coverage-overflow`,`uint32`,1),candidateOverflow:f?.candidateOverflow??b(`coverage-candidate-overflow`,`uint32`,1)},zoneValidity:b(`coverage-zone-validity`,`uint32`,s)},C=b(`zonal-mean`,`float32`,s),w=b(`zonal-covered-area`,`float32`,s),T=b(`zonal-valid-area`,`float32`,s),E=b(`zonal-status`,`uint32`,s),k=b(`coverage-complete`,`uint32`,1),{polygon:A,outside:M,unresolved:re,sampleCenter:N}=K,P=[...v.nodes,...new ee({id:`${t}-internal-coverage`,grid:pe(n.grid),zones:{positions:v.positions,featureOffsets:v.featureOffsets,polygonOffsets:v.polygonOffsets,ringOffsets:v.ringOffsets},parameters:v.identityParameters,candidateCapacity:this.candidateCapacity,output:S}).getCommandNodes(e),...new te({id:`${t}-internal-distribution`,input:n.input,grid:n.grid,zoneCount:s,coverage:S,parameters:n.parameters,probabilities:v.probability,output:{mean:C,coveredArea:w,validArea:T,populationVariance:b(`zonal-population-variance`,`float32`,s),sampleVariance:b(`zonal-sample-variance`,`float32`,s),effectiveSampleSizes:b(`zonal-effective-sample-sizes`,`float32`,s),weightSum:b(`zonal-weight-sum`,`float32`,s),squaredWeightSum:b(`zonal-squared-weight-sum`,`float32`,s),quantiles:b(`zonal-quantiles`,`float32`,s),quantileValidity:b(`zonal-quantile-validity`,`uint32`,s),validity:b(`zonal-validity`,`uint32`,s),status:E}}).getCommandNodes(e),y(e,{id:`${t}-coverage-status`,operation:q,invocationCount:1,bindings:[{name:`affineValid`,view:v.affineValid,type:`u32`,access:`read`},{name:`tupleOverflow`,view:S.status.overflow,type:`u32`,access:`read`},{name:`indexedOverflow`,view:S.status.candidateOverflow,type:`u32`,access:`read`},{name:`candidateOverflow`,view:l.candidateOverflow,type:`u32`,access:`read_write`},{name:`coverageComplete`,view:k,type:`u32`,access:`read_write`},{name:`unresolvedCount`,view:l.unresolvedCount,type:`u32`,access:`read_write`}],body:`
unresolvedCount[unresolvedCountOffset] = 0u;
let lostCoverage = tupleOverflow[tupleOverflowOffset] != 0u || indexedOverflow[indexedOverflowOffset] != 0u;
candidateOverflow[candidateOverflowOffset] = u32(lostCoverage);
coverageComplete[coverageCompleteOffset] = u32(affineValid[affineValidOffset] != 0u && !lostCoverage);
`}),y(e,{id:`${t}-publish-areas`,operation:q,invocationCount:s,bindings:[{name:`modes`,view:v.rowModes,type:`u32`,access:`read`},{name:`coverageComplete`,view:k,type:`u32`,access:`read`},{name:`zonalStatus`,view:E,type:`u32`,access:`read`},{name:`unresolvedCount`,view:l.unresolvedCount,type:`atomic<u32>`,access:`read_write`},{name:`covered`,view:w,type:`f32`,access:`read`},{name:`observed`,view:T,type:`f32`,access:`read`},{name:`coveredOut`,view:r.coveredArea,type:`f32`,access:`read_write`},{name:`observedOut`,view:r.validArea,type:`f32`,access:`read_write`}],declarations:`${_}\n${g}`,body:`
coveredOut[coveredOutOffset + index] = getNaN();
observedOut[observedOutOffset + index] = getNaN();
let mode = modes[modesOffset + index];
if (mode == ${M}u) {
  coveredOut[coveredOutOffset + index] = 0.0;
  observedOut[observedOutOffset + index] = 0.0;
  return;
}
if (coverageComplete[coverageCompleteOffset] == 0u) { return; }
if (mode == ${re}u) { atomicAdd(&unresolvedCount[unresolvedCountOffset], 1u); }
if (mode == ${A}u) {
  let coveredArea = covered[coveredOffset + index];
  let validArea = observed[observedOffset + index];
  let usableAreas = isFiniteValue(coveredArea) && isFiniteValue(validArea);
  if (!usableAreas || (zonalStatus[zonalStatusOffset + index] & ${Ee}u) != 0u) {
    atomicAdd(&unresolvedCount[unresolvedCountOffset], 1u);
  }
  coveredOut[coveredOutOffset + index] = select(getNaN(), coveredArea, usableAreas);
  observedOut[observedOutOffset + index] = select(getNaN(), validArea, usableAreas);
}
`})],F=i?b(`center-samples`,`float32`,s):void 0;if(i&&F){let r=D(e,`${t}-internal-center-band`,n.input,n.grid,!0),{width:a,height:o,pixelInterpretation:c}=n.grid,l=c===`point`,u=l?`0.5`:`0.0`;P.push(...r.nodes,y(e,{id:`${t}-sample-centers`,operation:q,invocationCount:s,bindings:[{name:`modes`,view:v.rowModes,type:`u32`,access:`read`},{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`settings`,view:n.parameters,type:`f32`,access:`read`},{name:`bandValues`,view:r.band.storage.values,type:`f32`,access:`read`},{name:`bandValidity`,view:r.band.validity,type:`u32`,access:`read`},{name:`samples`,view:F,type:`f32`,access:`read_write`}],declarations:`${_}\n${_e}`,body:`
samples[samplesOffset + index] = getNaN();
if (modes[modesOffset + index] != ${N}u) { return; }
let pixel = centerPixelCoordinates(index);
if (!finitePoint(pixel) || any(pixel < vec2f(-${u})) ||
    any(pixel >= vec2f(${a}.0, ${o}.0) - vec2f(${u}))) { return; }
let lower = floor(pixel);
${l?`
// Comparing with the half-integer edge avoids rounding a neighbor across it in pixel + 0.5.
let coordinate = vec2u(lower + select(vec2f(0.0), vec2f(1.0), pixel >= lower + vec2f(0.5)));`:`let coordinate = vec2u(lower);`}
let pixelRow = coordinate.x + coordinate.y * ${a}u;
if (bandValidity[bandValidityOffset + pixelRow] != 0u) {
  samples[samplesOffset + index] = bandValues[bandValuesOffset + pixelRow];
}
`}))}return P.push(y(e,{id:`${t}-publish-mean`,operation:q,invocationCount:s,bindings:[{name:`modes`,view:v.rowModes,type:`u32`,access:`read`},{name:`coverageComplete`,view:k,type:`u32`,access:`read`},{name:`zonalMean`,view:C,type:`f32`,access:`read`},{name:`validArea`,view:r.validArea,type:`f32`,access:`read`},{name:`meanOut`,view:r.mean,type:`f32`,access:`read_write`},{name:`validityOut`,view:r.validity,type:`u32`,access:`read_write`},...F?[{name:`samples`,view:F,type:`f32`,access:`read`}]:[]],declarations:`${_}\n${g}`,body:`
let mode = modes[modesOffset + index];
var value = getNaN();
if (mode == ${A}u && coverageComplete[coverageCompleteOffset] != 0u && validArea[validAreaOffset + index] > 0.0) {
  value = zonalMean[zonalMeanOffset + index];
}
${F?`if (mode == ${N}u) { value = samples[samplesOffset + index]; }`:``}
let usable = isFiniteValue(value);
meanOut[meanOutOffset + index] = select(getNaN(), value, usable);
validityOut[validityOutOffset + index] = u32(usable);
`})),P.push(y(e,{id:`${t}-publish-complete`,operation:q,invocationCount:1,bindings:[{name:`coverageComplete`,view:k,type:`u32`,access:`read`},{name:`unresolvedCount`,view:l.unresolvedCount,type:`u32`,access:`read`},{name:`complete`,view:l.complete,type:`u32`,access:`read_write`}],body:`
complete[completeOffset] = u32(coverageComplete[coverageCompleteOffset] != 0u &&
  unresolvedCount[unresolvedCountOffset] == 0u);
`})),P}},X=[-13578348.062073287,4487416.15390408],Z=`EPSG:3857`,Oe=[-34e3,-29e3,34e3,26e3],ke=6,Q=6,$=[[`85283473fffffff`,[0,0],[[6823,-10418],[12707,1139],[5881,11565],[-6830,10414],[-12696,-1153],[-5869,-11559]]],[`85283447fffffff`,[19527,-9291],[[26340,-19726],[32242,-8179],[25426,2263],[12707,1139],[6823,-10418],[13640,-20840]]],[`8528347bfffffff`,[18603,12702],[[25426,2263],[31336,13824],[24509,24271],[11772,23136],[5881,11565],[12707,1139]]],[`85283477fffffff`,[-19530,9248],[[-12696,-1153],[-6830,10414],[-13668,20824],[-26371,19646],[-32219,8068],[-25381,-2321]]],[`8528340ffffffff`,[-18551,-12715],[[-11728,-23112],[-5869,-11559],[-12696,-1153],[-25381,-2321],[-31221,-13885],[-24394,-24270]]],[`8528340bfffffff`,[951,-21969],[[7763,-32383],[13640,-20840],[6823,-10418],[-5869,-11559],[-11728,-23112],[-4911,-33514]]],[`872834620ffffff`,[-3337,13885],[[-2360,12397],[-1521,14050],[-2497,15539],[-4313,15373],[-5152,13720],[-4176,12232]]],[`872834635ffffff`,[2112,14379],[[3088,12891],[3929,14543],[2953,16032],[1136,15868],[296,14215],[1272,12726]]],[`872834636ffffff`,[7563,14871],[[8539,13381],[9380,15034],[8404,16524],[6587,16360],[5746,14707],[6722,13218]]]],Ae={coordinateSpace:`planar`,metric:`native`,frame:{id:Z,kind:`crs`,crs:Z}};function je(e,t,n){let[r,i,a,o]=Oe,s={width:t,height:n,pixelInterpretation:`area`,coordinateReferenceSystem:{authority:Z},affine:[(a-r)/t,0,X[0]+r,0,(i-o)/n,X[1]+o]},c=$.map(([,,t])=>Float32Array.from(t.flatMap(([t,n])=>[(t-r)/(a-r)*e.width,(n-i)/(o-i)*e.height]))),l=[],u=[],d=[];for(let[e,t]of c.entries()){let n=e*Q;for(let t=1;t<5;t++)l.push(n,n+t,n+t+1),u.push(e);for(let e=0;e<Q;e++){let n=(e+1)%Q;d.push(t[e*2],t[e*2+1],t[n*2],t[n*2+1])}}return{grid:s,rings:c,count:$.length,keys:$.map(([e])=>e),centers:Float32Array.from($.flatMap(([,e])=>[...e])),boundaries:Float32Array.from($.flatMap(([,,e])=>e.flat())),positions:Float32Array.from(c.flatMap(e=>Array.from(e))),indices:Uint32Array.from(l),owners:Uint32Array.from(u),segments:Float32Array.from(d)}}function Me(e,t){let n=Uint32Array.from(t.keys.flatMap(e=>{let t=BigInt(`0x${e}`);return[Number(t&4294967295n),Number(t>>32n)]}));return{parameters:e.upload(`affine`,`float32`,I(t.grid,X)).view,geometry:{cells:e.upload(`h3-keys`,`uint32x2`,n).view,boundaries:e.upload(`h3-boundaries`,`float32x2`,t.boundaries).view,boundaryCounts:e.upload(`boundary-counts`,`uint32`,new Uint32Array(t.count).fill(Q)).view,boundaryStride:Q}}}var Ne=se({parameters:le,caption:`Projected H3 cells sample a synthetic band. Hover to inspect a cell value.`,createInputs:({world:e})=>je(e,11,8),build(e,t,n){let{grid:r,count:i}=t,a=e.upload(`source`,`float32`,Float32Array.from({length:r.width*r.height},(e,t)=>{let n=t%r.width,i=Math.floor(t/r.width);return 6+n*4+i*2+(n+i)%2*17})),o=e.allocate(`center-sampling-mask`,`uint32`,i),s=e.allocate(`mean`,`float32`,i),c=e.allocate(`valid-area`,`float32`,i);return e.graph.add(new De({...Me(e,t),grid:r,spatialContext:Ae,input:{id:`synthetic-band`,format:`float32`,storage:{kind:`buffer`,values:a.view},scale:n[`input.scale`]},centerSampling:{positions:e.upload(`h3-centers`,`float32x2`,t.centers).view,mask:o.view},tupleCapacity:i*r.width*r.height,output:{mean:s.view,validArea:c.view,validity:e.allocate(`validity`,`uint32`,i).view,cellArea:e.allocate(`cell-area`,`float32`,i).view,coveredArea:e.allocate(`covered-area`,`float32`,i).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,candidateOverflow:e.allocate(`candidate-overflow`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view,unresolvedCount:e.allocate(`unresolved-count`,`uint32`,1).view}}})),{outputs:{source:a,mean:s,validArea:c,positions:e.upload(`display-vertices`,`float32x2`,t.positions),indices:e.upload(`display-triangles`,`uint32`,t.indices),owners:e.upload(`display-rows`,`uint32`,t.owners)},update:e=>{let n=e[`centerSampling.mask`];o.write(Uint32Array.from(t.keys,(e,t)=>Number(n===2||n===1&&t>=ke)))}}},rebuildOn:[`input.scale`],interaction:{kind:`probe`,hint:`inspect a cell`,rest:[.5,.47],resolve(e,{inputs:t,outputs:n,peek:r}){let i=r(n.mean),a=r(n.validArea),o=ce(t.positions,t.indices,t.owners,e.x,e.y);if(o<0)return{readout:`Outside supplied H3 cells`};let s=i?.[o],c=a?.[o],l=s===void 0||c===void 0?`Cell value …`:Number.isFinite(s)?`${s.toFixed(1)} · ${Number.isNaN(c)?`center sample`:`fractional mean`}`:`No valid value`;return{glyphs:[{shape:`polyline`,points:t.rings[o],closed:!0}],readout:l}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,context:!0,values:t.source,columns:e.grid.width,rows:e.grid.height,range:[0,100]},{layer:`polygons`,positions:t.positions,indices:t.indices,owners:t.owners,values:t.mean,triangleCount:e.owners.length,range:[0,100]}]});export{z as a,H as c,je as createH3ExchangeInputs,Ne as default,pe as i,U as l,G as n,R as o,W as r,V as s,Ae as spatialContext,xe as t,B as u,Me as uploadH3ExchangeInputs};