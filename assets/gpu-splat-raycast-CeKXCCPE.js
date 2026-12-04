import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{c as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{N as i,j as a,v as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import"./splat-limits-CvlJG0xx.js";import{a as c,i as l}from"./splat-ray-walk-nodes-ImH_tsHt.js";import{r as u}from"./splat-scene-BBLMb_cA.js";var d=`gpu-splat-raycast`,f=[`candidateOverflow`],p=[`transmittances`,`opacities`,`hitDistances`,`hitRows`,`hitPositions`,`hitNormals`,`densityIntegrals`,`rowStatus`],m={transmittances:`float32`,opacities:`float32`,hitDistances:`float32`,hitRows:`uint32`,hitPositions:`float32x3`,hitNormals:`float32x3`,densityIntegrals:`float32`,rowStatus:`uint32`},h=Object.freeze({INVALID_RAY:1,MISSED_GRID:2,NO_HIT:4,TRUNCATED:8,ZERO_LENGTH:16});function g(e={}){return _(d,e)}function _(t,n){let r=n.minimumAlpha??.00392156862745098,i=n.minimumOpacity??.00392156862745098,a=n.firstSurfaceOpacity??.5,o=n.tMin??0,c=n.tMax??34028234663852886e22;for(let[n,o]of Object.entries({minimumAlpha:r,minimumOpacity:i,firstSurfaceOpacity:a}))s(t,n,o),e(t,o>=0&&o<=1,`${n} must be in [0, 1]`);return s(t,`tMin`,o),s(t,`tMax`,c),e(t,Math.fround(o)<=Math.fround(c),`tMin must be at most tMax in float32`),new Float32Array([r,i,a,o,c])}var v=class{id;spatialContext;estimatedCommandNodeCount;plan;constructor(s){let l=r(s,[`id`,`spatialContext`,`scene`,`rayGrid`,`rayForm`,`origins`,`directions`,`segments`,`targets`,`hitMode`,`parameters`,`minimumAlpha`,`minimumOpacity`,`firstSurfaceOpacity`,`tMin`,`tMax`,`maximumRayCells`,`maximumCellSplats`,`maximumCellResponses`,`output`]),{parameters:h,origins:g,directions:v,segments:b,targets:x}=l,S=l.id??d;this.id=S,this.spatialContext=n(t(S,l.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}));let C=l.rayForm??`origin-direction`;e(S,C===`origin-direction`||C===`segment-endpoints`,`rayForm must be 'origin-direction' or 'segment-endpoints'`);let w=e=>({parameterIndex:e}),T;C===`segment-endpoints`?(e(S,x!=null,`targets must be given in segment-endpoints form`),e(S,v===void 0&&b===void 0,`directions and segments are only supported in origin-direction form`),T={kind:`views`,origins:g,targets:x}):(e(S,v!=null,`directions must be given in origin-direction form`),e(S,x===void 0,`targets is only supported in segment-endpoints form`),T={kind:`views`,origins:g,directions:v,segments:b,tMin:w(3),tMax:w(4)});let E=l.hitMode??`expected`;e(S,[`expected`,`median`,`first-surface`,`maximum-weight`].includes(E),`hitMode must be 'expected', 'median', 'first-surface' or 'maximum-weight'`),e(S,l.output!=null,`output must be given`),e(S,!(`candidateOverflow`in s),`use output.status.candidateOverflow`);let D=l.output.status;D!==void 0&&u(S,D,f);let O=D?r(D,f).candidateOverflow:void 0,k={},A=r(l.output,p);for(let e of p){let t=A[e];t!==void 0&&(a(t,[m[e]],`${S} output.${e}`),k[e]=t)}e(S,Object.keys(k).length>0||O!==void 0,`output must include at least one destination`),h&&(a(h,[`float32`],`${S} parameters`),i(S,`parameters`,h,5));let j=h?void 0:_(S,{...l,tMin:b||x?void 0:l.tMin,tMax:b||x?void 0:l.tMax}),M=!!(A.hitDistances||A.hitRows||A.hitPositions||A.hitNormals);this.plan=c({id:S,operation:`GPUSplatRaycast`,scene:l.scene,rayGrid:l.rayGrid,dispatch:T,walk:M?`ordered`:`unordered`,includeSegmentTransmittance:!!A.transmittances,includeSegmentOpacity:!!A.opacities,integrateDensity:!!A.densityIntegrals,responses:M||!!(A.transmittances||A.opacities||A.rowStatus)||O!==void 0&&!A.densityIntegrals,parameters:h,parameterValues:j,minimumAlpha:w(0),maximumRayCells:l.maximumRayCells,maximumCellSplats:l.maximumCellSplats,maximumCellResponses:l.maximumCellResponses,outputs:k,candidateOverflow:O,...y(A,E,M,!!O)}),this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount,o(S,this.estimatedCommandNodeCount)}getCommandNodes(e){return l(e,this.plan)}};function y(e,t,n,r){let i=!!(e.hitDistances||e.hitPositions),a=i||!!e.hitNormals,o=t===`expected`&&i,s=!!e.rowStatus,c=!s&&!r,l=t===`maximum-weight`||t===`expected`,u=t===`median`?`0.5`:t===`first-surface`?`readParameters(2u)`:`0.0`,d=[a?`selectedDistance = t;`:``,e.hitPositions?`selectedDistanceResidual = responsePeak.y;`:``].join(` `),f=l?`if (rayLess(bestWeight, preciseWeight)) { bestWeight = preciseWeight; hitRow = row; ${d} }`:`if (hitRow == 0xffffffffu && rayLess(vec2f(0.0), preciseWeight) &&
      rayReachesOpacity(transparencyAfterResponse, ${u})) {
    hitRow = row;
    ${d}
  }`,p=h;return{initialize:n?[`var hitRow = 0xffffffffu;`,a?`var selectedDistance = 0.0;`:``,e.hitPositions?`var selectedDistanceResidual = 0.0;`:``,l?`var bestWeight = vec2f(0.0);`:``,o?`var weightedDistance = 0.0; var weightSum = 0.0;`:``].join(`
`):``,visit:n?[o?`weightedDistance += weight * t; weightSum += weight;`:``,f].join(`
`):``,finish:`
${n?`let hasHit: bool = hitRow != 0xffffffffu && rayReachesOpacity(remainingTransparency, readParameters(1u));`:``}
${c?`let publishResults = !truncated;`:`let publishResults = true;`}
var rayMissingWord = 0x7fc00000u;
let rayMissing = bitcast<f32>(rayMissingWord);
${e.transmittances?`writeTransmittances(index, select(rayMissing, segmentTransmittance, publishResults));`:``}
${e.opacities?`writeOpacities(index, select(rayMissing, segmentOpacity, publishResults));`:``}
${e.densityIntegrals?`writeDensityIntegrals(index, select(rayMissing, densityIntegral, publishResults));`:``}
${i?`
var hitDistance = ${o?`rayMissing`:`selectedDistance`};
${o?`
// A single positive weight cancels analytically. Keep the selected peak exactly.
if (contributionCount == 1u) { hitDistance = selectedDistance; }
else if (weightSum >= 0x1p-126f) { hitDistance = weightedDistance / weightSum; }`:``}
let hasHitDistance: bool = hasHit && isSplatFinite(hitDistance);
`:``}
${e.hitPositions?`
var hitPosition = fma(vec3f(hitDistance), direction, origin);
// For an axial sphere, repair cancellation if the rounded distance put the
// selected point beyond the sphere's axial support. Keep the ordinary FMA path.
if (hasHitDistance && exactAxis < 3u && selectedDistanceResidual != 0.0${o?` && contributionCount == 1u`:``}) {
  let scale = readRaySceneScales(hitRow);
  let centre = readRayScenePositions(hitRow);
  if (all(scale == vec3f(scale.x)) &&
      abs(hitPosition[rayAxis] - centre[rayAxis]) > supportSigma * scale.x) {
    hitPosition[rayAxis] = fma(selectedDistanceResidual, axialDirection, hitPosition[rayAxis]);
  }
}
if (!hasHitDistance || !isRayVectorFinite(hitPosition) || !publishResults) { hitPosition = vec3f(rayMissing); }
writeHitPositions(index, hitPosition);
`:``}
${e.hitDistances?`writeHitDistances(index, select(rayMissing, hitDistance, hasHitDistance && publishResults));`:``}
${e.hitRows?`writeHitRows(index, select(0xffffffffu, hitRow, hasHit && publishResults));`:``}
${e.hitNormals?`
var hitNormal = vec3f(rayMissing);
if (hasHit && publishResults) {
  hitNormal = getSplatShortestAxis(readRaySceneScales(hitRow), readRaySceneRotations(hitRow));
  let towardOrigin = select(-direction, direction, selectedDistance < 0.0);
  if (dot(hitNormal, towardOrigin) < 0.0) { hitNormal = -hitNormal; }
}
writeHitNormals(index, hitNormal);
`:``}
${s?`
${n?`let statusHasHit = ${i?`hasHitDistance`:`hasHit`};`:`let statusHasHit = segmentHasResponse && rayReachesOpacity(segmentTransparency, readParameters(1u))
  && rayReachesOpacity(segmentTransparency, ${u});`}
let rayStatus = (select(0u, ${p.INVALID_RAY}u, invalidRay) |
  select(0u, ${p.MISSED_GRID}u, missedGrid) |
  select(0u, ${p.NO_HIT}u, !statusHasHit) |
  select(0u, ${p.TRUNCATED}u, truncated) |
  select(0u, ${p.ZERO_LENGTH}u, zeroLength));
writeRowStatus(index, rayStatus);`:``}
`}}export{h as n,g as r,v as t};