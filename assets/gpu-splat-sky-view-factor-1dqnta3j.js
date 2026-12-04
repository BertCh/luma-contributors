import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{c as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{N as i,_ as a,j as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as s,i as c,l,s as u}from"./splat-sky-view-factor-support-DXxCQpzj.js";import{r as d}from"./splat-scene-BBLMb_cA.js";var f=`gpu-splat-sky-view-factor`,p=`GPUSplatSkyViewFactor`,m=[`candidateOverflow`,`invalidCount`,`approximation`],h=1640531527,g=4294967296,_=c;function v(e={}){return s(f,e)}var y=class{id;spatialContext;estimatedCommandNodeCount;plan;constructor(c){let u=r(c,[`id`,`spatialContext`,`scene`,`rayGrid`,`targets`,`normals`,`directionCount`,`weighting`,`sectorCount`,`parameters`,`startOffset`,`maximumDistance`,`minimumAlpha`,`maximumRayCells`,`maximumCellSplats`,`output`]),{directionCount:v,parameters:y}=u,b=u.id??f;this.id=b,this.spatialContext=n(t(b,u.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}));let x=u.weighting??`cosine`;e(b,x===`cosine`||x===`uniform`,`weighting must be 'cosine' or 'uniform'`),a(b,`directionCount`,v,1,_,`GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT`),e(b,u.output!=null,`output must be given`);let{skyViewFactors:S,openness:C,validity:w,targetStatus:T,status:E}=r(u.output,[`skyViewFactors`,`openness`,`validity`,`targetStatus`,`status`]);d(b,E,m);let D=r(E,m);e(b,u.sectorCount===void 0||C!=null,`sectorCount requires output.openness`);let O=C?u.sectorCount??8:0;C&&a(b,`sectorCount`,O,1,32,`GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT`),y&&(o(y,[`float32`],`${b} parameters`),i(b,`parameters`,y,3));let k=x===`cosine`;this.plan=l({...u,id:b,operation:p,parameterValues:y?void 0:s(b,u),generateDirection:`
let height = (f32(directionIndex) + 0.5) / ${v}.0;
let turnWord = directionIndex * ${h}u;
let azimuth = f32(turnWord) * ${2*Math.PI/g};
let radius = sqrt(max(0.0, 1.0 - height * height));
direction = vec3f(radius * cos(azimuth), radius * sin(azimuth), height);
${O?`
sampleSector = (((turnWord >> 16u) * ${O}u) +
  (((turnWord & 65535u) * ${O}u) >> 16u)) >> 16u;`:``}
`,initialize:`
var unobstructed = true;
${k?`var projectedTransmission = 0.0; var projectedWeights = 0.0;`:`var totalTransmission = 0.0;`}
${O?`
var sectorTransmission: array<f32, ${O}>;
var sectorSamples: array<u32, ${O}>;`:``}
`,accumulate:`
unobstructed = unobstructed && transmission == 1.0;
${k?`projectedTransmission += incidence * transmission; projectedWeights += incidence;`:`totalTransmission += transmission;`}
${O?`sectorTransmission[sampleSector] += transmission; sectorSamples[sampleSector]++;`:``}
`,finish:`
${k?`
let clampedUp = clamp(normalUp, -1.0, 1.0);
var openSky = 0.5 * (1.0 + clampedUp);
if (clampedUp < 0.0) {
  // Rationalize 1 + n.z to retain the grazing cap of a nearly downward surface.
  let horizontal = unitTargetNormal.xy;
  openSky = dot(horizontal, horizontal) / (2.0 * (1.0 - clampedUp));
}
var skyFactor = openSky;
if (!unobstructed && projectedWeights >= 0x1p-126f) {
  skyFactor = openSky * (projectedTransmission / projectedWeights);
}
`:`let skyFactor = select(totalTransmission / ${v}.0, 1.0, unobstructed);`}
skyViewFactors[skyViewFactorsOffset + index] = select(missingValue, clamp(skyFactor, 0.0, 1.0), targetValid);
${O?`
for (var sectorIndex = 0u; sectorIndex < ${O}u; sectorIndex++) {
  var meanTransmission = missingValue;
  if (targetValid && sectorSamples[sectorIndex] != 0u) {
    meanTransmission = sectorTransmission[sectorIndex] / f32(sectorSamples[sectorIndex]);
  }
  openness[opennessOffset + index * ${O}u + sectorIndex] = meanTransmission;
}`:``}
`,outputs:{skyViewFactors:{view:S},...C?{openness:{view:C,stride:O}}:{}},validity:w,targetStatus:T,countInvalidSceneRows:!0,...D}),this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){return u(e,this.plan)}};export{v as n,y as t};