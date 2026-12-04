import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{c as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{N as i,_ as a,j as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as c}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{a as l,c as u,i as d,l as f,o as p,s as m}from"./splat-sky-view-factor-support-DXxCQpzj.js";import{i as h,r as g}from"./splat-scene-BBLMb_cA.js";var _=`
${c}
fn addSolarTerm(total: vec2f, term: f32) -> vec2f {
  let next = total.x + term;
  return vec2f(next, total.y + getAdditionRoundingError(total.x, term, next));
}
`;function v(e,t,n){return{...e.ray,hasCandidates:t&&e.ray.hasCandidates,includeSegmentOpacity:!1,finish:`
let code = select(0u, ${l.invalidTarget}u, invalidRay) |
  select(0u, ${l.outsideGrid}u, outsideGrid) |
  select(0u, ${l.truncatedWalk}u, truncated);
${n?`let sunlit = u32(!rayLess(segmentTransparency, vec2f(readParameters(3u), 0.0)));`:`let sunlit = 0u;`}
writeDirectionSamples(index, vec4f(segmentTransmittance, sampleWeight, incidence, f32(code | (sunlit << 3u))));
`}}var y=`gpu-splat-solar-exposure`,b=`GPUSplatSolarExposure`,x=[`candidateOverflow`,`invalidCount`],S=d,C=Object.freeze({INVALID_TARGET:l.invalidTarget,OUTSIDE_GRID:l.outsideGrid,TRUNCATED:l.truncatedWalk});function w(e={}){return T(y,e)}function T(t,n){let r=u(t,n),i=n.sunlitThreshold??.5;return e(t,i>=0&&i<=1,`sunlitThreshold must be in [0, 1]`),new Float32Array([...r,i])}var E=class{id;spatialContext;estimatedCommandNodeCount;plan;constructor(c){let l=r(c,[`id`,`spatialContext`,`scene`,`rayGrid`,`targets`,`normals`,`sunDirections`,`directionCount`,`incidence`,`parameters`,`startOffset`,`maximumDistance`,`minimumAlpha`,`sunlitThreshold`,`maximumRayCells`,`maximumCellSplats`,`output`]),u=l.id??y;this.id=u,this.spatialContext=n(t(u,l.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}));let d=l.incidence??(l.normals?`surface`:`none`);e(u,d===`surface`||d===`none`,`incidence must be 'surface' or 'none'`);let{sunDirections:m,parameters:w}=l,{directionCount:E}=l;a(u,`directionCount`,E,0,S,`GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS`),e(u,m!=null,`sunDirections must be given`),o(m,[`float32x4`],`${u} sunDirections`),i(u,`sunDirections`,m,E),w&&(o(w,[`float32`],`${u} parameters`),i(u,`parameters`,w,4));let D=w?void 0:T(u,l);e(u,l.output!=null,`output must be given`);let{exposures:O,unobstructedExposures:k,sunlitWeights:A,validity:j,targetStatus:M,status:N}=r(l.output,[`exposures`,`unobstructedExposures`,`sunlitWeights`,`validity`,`targetStatus`,`status`]);g(u,N,x);let{candidateOverflow:P,invalidCount:F}=r(N,x),I=d===`surface`?l.normals:void 0;l.normals&&!I&&o(l.normals,[`float32x3`],`${u} normals`);let L=p(D,3),R=f({...l,id:u,operation:b,normals:I,parameterValues:D,directionCount:Math.max(1,E),directionInputs:E?{sunDirections:m}:void 0,generateDirection:E?`
let sun = readSunDirections(directionIndex);
direction = sun.xyz;
sampleWeight = select(0.0, sun.w, sun.z > 0.0);
`:`sampleWeight = 0.0;`,outputs:{exposures:{view:O},...k?{unobstructedExposures:{view:k}}:{},...A?{sunlitWeights:{view:A}}:{}},validity:j,targetStatus:M,candidateOverflow:P,invalidCount:F,countInvalidSceneRows:!0,reductionDeclarations:`${I?``:h}\n${_}`,initialize:`
var exposureSum = vec2f(0.0);
${k?`var unobstructedSum = vec2f(0.0);`:``}
${A?`var sunlitSum = vec2f(0.0);`:``}
let sunlitThreshold = ${L};
`,accumulate:`
if (sampleWeight > 0.0) {
  let potential = ${d===`surface`?`sampleWeight * incidence`:`sampleWeight`};
  exposureSum = addSolarTerm(exposureSum, potential * transmission);
  ${k?`unobstructedSum = addSolarTerm(unobstructedSum, potential);`:``}
  ${A?`if (sampleSector != 0u) { sunlitSum = addSolarTerm(sunlitSum, sampleWeight); }`:``}
}
`,finish:`
let exposure = exposureSum.x + exposureSum.y;
${k?`let unobstructedExposure = unobstructedSum.x + unobstructedSum.y;`:``}
${A?`let sunlitWeight = sunlitSum.x + sunlitSum.y;`:``}
let invalidSum = !isSplatFinite(exposure) ${k?`|| !isSplatFinite(unobstructedExposure)`:``}
  ${A?`|| !isSplatFinite(sunlitWeight)`:``};
let invalidThreshold = !isSplatFinite(sunlitThreshold) || sunlitThreshold < 0.0 || sunlitThreshold > 1.0;
if (invalidThreshold || invalidSum) {
  statusCode |= ${C.INVALID_TARGET}u;
  targetStatus[targetStatusOffset + index] = statusCode;
  targetValidity[targetValidityOffset + index] = 0u;
}
let publishExposure = (statusCode & ${C.INVALID_TARGET|C.OUTSIDE_GRID}u) == 0u;
exposures[exposuresOffset + index] = select(missingValue, exposure, publishExposure);
${k?`unobstructedExposures[unobstructedExposuresOffset + index] = select(missingValue, unobstructedExposure, publishExposure);`:``}
${A?`sunlitWeights[sunlitWeightsOffset + index] = select(missingValue, sunlitWeight, publishExposure);`:``}
`});l.normals&&!I&&i(u,`normals`,l.normals,R.targetCount);let z={normals:I?void 0:l.normals,sunDirections:E?void 0:m};s(u,R.destinations,z);let B={...R.upstream,normals:l.normals,sunDirections:m};this.plan={...R,upstream:B,ray:v(R,E>0,!!A)},this.estimatedCommandNodeCount=R.estimatedCommandNodeCount}getCommandNodes(e){return m(e,this.plan)}};export{w as n,E as t};