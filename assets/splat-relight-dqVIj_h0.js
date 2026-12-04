import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,_ as i,j as a,n as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{t as p}from"./gpu-reduction-3lRYdrui.js";import{b as m}from"./spatial-context-DmS4L1rK.js";import{a as h,i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as _,s as v,t as y,u as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as ee}from"./gpu-splat-transform-validity-BHWUPHmM.js";import{p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{n as C}from"./splat-sh-numerics-wgsl-CBMfi28X.js";import{t as w}from"./gpu-splat-sky-view-factor-1dqnta3j.js";import{t as T}from"./gpu-splat-solar-exposure-D6FIwyMN.js";import{n as E}from"./define-run-CmSjKmXo.js";import{o as D}from"./pointer-overlay-BrluZLp7.js";import{r as O}from"./graph-k_NDdRny.js";import{n as k,t as A}from"./scene-B2czsKer.js";import{n as j,r as M,t as N}from"./splat-sky-view-factor-support-DXxCQpzj.js";import{Pn as P}from"./entry-preview-BpX85BBF.js";var F=`gpu-splat-relight`,I=65536,te=1/16,ne=1/1024;function L(t,n){let{sunDirection:r=[0,0,1],sunIrradiance:i=1,skyRadiance:a=.2}=t,o=`${n}sunDirection`;e(F,r?.length===3&&Number.isFinite(r[0])&&Number.isFinite(r[1])&&Number.isFinite(r[2]),`${o} must have three finite components`);let[s,c,u]=r,d=Math.max(Math.abs(s),Math.abs(c),Math.abs(u));e(F,d>0,`${o} must be nonzero`);let f=s/d,p=c/d,m=u/d,h=Math.hypot(f,p,m);return l(F,`${n}sunIrradiance`,i,0,I),l(F,`${n}skyRadiance`,a,0,I),[f/h,p/h,m/h,i,a]}function re(t={}){let{cameraPosition:n=[0,0,1],originalLighting:r={}}=t;return e(F,n?.length===3&&[n[0],n[1],n[2]].every(e=>typeof e==`number`&&Number.isFinite(Math.fround(e))),`cameraPosition must have three finite float32 components`),e(F,typeof r==`object`&&!!r,`originalLighting must be given as an object`),new Float32Array([...L(t,``),...n,...L(r,`originalLighting.`)])}var R=`GPUSplatRelight`,z=b(I),B=`
const MASKED_ROW: f32 = -1.0;
const INVALID_ROW: f32 = -2.0;
`,V=`
${x}
fn isUnitInterval(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 && value <= 1.0;
}
`,ie=`
${C}
const INVERSE_PI: f32 = 0.3183098861837907;

fn isFiniteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn getUnitDirection(value: vec3f) -> vec3f {
  return getSplatSHViewDirection(bitcast<vec3u>(value), vec3u(0u));
}

fn readParameterVector(firstWord: u32) -> vec3f {
  let word = parametersOffset + firstWord;
  return bitcast<vec3f>(vec3u(parameters[word], parameters[word + 1u], parameters[word + 2u]));
}

struct SplatRelightLight {
  direction: vec3f,
  irradiance: f32,
  skyRadiance: f32,
  aboveHorizon: bool,
  valid: bool,
}

fn readRelightLight(firstWord: u32) -> SplatRelightLight {
  let direction = readParameterVector(firstWord);
  let upWord = parameters[parametersOffset + firstWord + 2u];
  let irradiance = bitcast<f32>(parameters[parametersOffset + firstWord + 3u]);
  let skyRadiance = bitcast<f32>(parameters[parametersOffset + firstWord + 4u]);
  let valid = isFiniteVector(direction) && isFiniteValue(irradiance) && isFiniteValue(skyRadiance) &&
    irradiance >= 0.0 && irradiance <= ${z} &&
    skyRadiance >= 0.0 && skyRadiance <= ${z};
  if (!valid) { return SplatRelightLight(vec3f(0.0), 0.0, 0.0, false, false); }
  let unitDirection = getUnitDirection(direction);
  // A positive subnormal z still defines daylight even when normalization rounds it to zero.
  let aboveHorizon = upWord > 0u && upWord < 0x7f800000u;
  return SplatRelightLight(
    unitDirection, irradiance, skyRadiance, aboveHorizon, any(unitDirection != vec3f(0.0)));
}

fn getSunCosine(normal: vec3f, lighting: SplatRelightLight) -> f32 {
  if (!lighting.aboveHorizon) { return 0.0; }
  return clamp(dot(normal, lighting.direction), 0.0, 1.0);
}

fn getClearSkyFactor(normal: vec3f) -> f32 {
  if (normal.z < 0.0) {
    // For a nearly downward normal, avoid losing the small projected sky cap to 1 + z.
    return dot(normal.xy, normal.xy) / (2.0 * (1.0 - normal.z));
  }
  return min(1.0, 0.5 * (1.0 + normal.z));
}
`,ae=`
fn shadeRelightMaterial(
  base: vec3f, normal: vec3f, eyeDirection: vec3f, lighting: SplatRelightLight,
  sunTransmittance: f32, skyFactor: f32, perceptualRoughness: f32, metallic: f32
) -> vec3f {
  let normalView = clamp(dot(normal, eyeDirection), 0.0, 1.0);
  if (normalView <= 0.0) { return vec3f(0.0); }
  let dielectricWeight = 1.0 - metallic;
  let sky = base * (dielectricWeight * lighting.skyRadiance * skyFactor);
  let normalLight = getSunCosine(normal, lighting);
  let beam = lighting.irradiance * sunTransmittance;
  if (normalLight <= 0.0 || beam <= 0.0) { return sky; }
  let halfway = getUnitDirection(lighting.direction + eyeDirection);
  if (all(halfway == vec3f(0.0))) { return sky; }

  let normalHalf = clamp(dot(normal, halfway), 0.0, 1.0);
  let viewHalf = clamp(dot(eyeDirection, halfway), 0.0, 1.0);
  let roughnessValue = max(perceptualRoughness, ${b(te)});
  let alpha = roughnessValue * roughnessValue;
  let alphaSquared = alpha * alpha;
  let normalHalfSquared = normalHalf * normalHalf;
  // Cross-product sine keeps nearly aligned half vectors from losing the narrow lobe.
  let normalHalfCross = cross(normal, halfway);
  let distributionDenominator =
    dot(normalHalfCross, normalHalfCross) + alphaSquared * normalHalfSquared;
  let distribution = INVERSE_PI * alphaSquared / (distributionDenominator * distributionDenominator);

  // Correlated Smith visibility times N·L. Cancel a common cosine scale before division.
  let cosineScale = max(normalLight, normalView);
  let relativeLight = normalLight / cosineScale;
  let relativeView = normalView / cosineScale;
  let smithLight = sqrt(alphaSquared + (1.0 - alphaSquared) * normalLight * normalLight);
  let smithView = sqrt(alphaSquared + (1.0 - alphaSquared) * normalView * normalView);
  let projectedVisibility = 0.5 * relativeLight /
    (relativeView * smithLight + relativeLight * smithView);

  let fresnelBase = 1.0 - viewHalf;
  let fresnelSquared = fresnelBase * fresnelBase;
  let fresnelWeight = fresnelSquared * fresnelSquared * fresnelBase;
  let dielectricFresnel = 0.04 + 0.96 * fresnelWeight;
  let reflectance = mix(vec3f(0.04), base, metallic);
  let fresnel = reflectance + (vec3f(1.0) - reflectance) * fresnelWeight;
  let diffuse = base * (dielectricWeight * (1.0 - dielectricFresnel) * INVERSE_PI * normalLight);
  let specular = fresnel * (distribution * projectedVisibility);
  return sky + beam * (diffuse + specular);
}
`,oe=`
fn getDiffuseFactor(
  normal: vec3f, lighting: SplatRelightLight, sunTransmittance: f32, skyFactor: f32
) -> f32 {
  return lighting.skyRadiance * skyFactor +
    lighting.irradiance * sunTransmittance * getSunCosine(normal, lighting) * INVERSE_PI;
}
`;function H(e,t,n,r,i){return n===void 0?i:(e.push(_(t,n)),`${t}[${t}Offset + ${r}]`)}function se(e,t,n){let r=[],{mask:i,roughness:a,metallic:o,solarExposure:s,skyView:c}=t,l=H(r,`inputMask`,i,`index`,`1u`),u=H(r,`exposures`,s?.exposures,`index`,`1.0`),d=H(r,`solarValidity`,s?.validity,`index`,`1u`),f=H(r,`skyViewFactors`,c?.skyViewFactors,`index`,`1.0`),p=H(r,`skyValidity`,c?.validity,`index`,`1u`),m=H(r,`roughness`,a,`index`,`0.5`),h=H(r,`metallic`,o,`index`,`0.0`);return r.push(_(`preparedRows`,n,`read_write`)),v(e,{id:`${t.id}-prepare`,operation:R,invocationCount:t.rowCount,bindings:r,declarations:B+V,body:`
let word = preparedRowsOffset + 4u * index;
let direct = ${u};
let skyFactor = ${f};
let roughnessValue = ${m};
let metallicValue = ${h};
let valid = ${d} != 0u && ${p} != 0u &&
  isUnitInterval(direct) && isUnitInterval(skyFactor) &&
  isUnitInterval(roughnessValue) && isUnitInterval(metallicValue);
preparedRows[word] = select(MASKED_ROW, select(INVALID_ROW, direct, valid), ${l} != 0u);
preparedRows[word + 1u] = skyFactor;
preparedRows[word + 2u] = roughnessValue;
preparedRows[word + 3u] = metallicValue;
`})}function ce(e,t,n,r){let{id:i,rowCount:a,normals:o,sourceColors:s,parameters:c,positions:l,material:u,skyView:d,output:f}=t;return v(e,{id:`${i}-shade`,operation:R,invocationCount:a,bindings:[_(`normals`,o),_(`sourceColors`,s),{name:`parameters`,view:c,type:`u32`,access:`read`},_(`preparedRows`,n),...l?[_(`positions`,l)]:[],_(`outputColors`,f.colors,`read_write`),_(`validity`,f.validity,`read_write`),_(`invalidRows`,r,`read_write`)],declarations:`
${S}
${B}
${V}
${ie}
${u?ae:oe}

struct SplatRelightResult {
  color: vec4f,
  valid: bool,
}
const MISSING_RELIGHT_RESULT = SplatRelightResult(vec4f(0.0), false);

fn shadeRelightRow(rowIndex: u32, direct: f32) -> SplatRelightResult {
  let normalWord = normalsOffset + 3u * rowIndex;
  let rawNormal = vec3f(normals[normalWord], normals[normalWord + 1u], normals[normalWord + 2u]);
  let sourceWord = sourceColorsOffset + 4u * rowIndex;
  let base = vec3f(sourceColors[sourceWord], sourceColors[sourceWord + 1u], sourceColors[sourceWord + 2u]);
  let alpha = sourceColors[sourceWord + 3u];
  if (!isFiniteVector(rawNormal) || !isFiniteVector(base) || !isUnitInterval(alpha) ||
    any(base < vec3f(0.0)) || any(base > vec3f(${u?`1.0`:z}))) {
    return MISSING_RELIGHT_RESULT;
  }
  let normal = getUnitDirection(rawNormal);
  let lighting = readRelightLight(0u);
  if (all(normal == vec3f(0.0)) || !lighting.valid) { return MISSING_RELIGHT_RESULT; }
  let clearSky = getClearSkyFactor(normal);
  let preparedWord = preparedRowsOffset + 4u * rowIndex;
  let skyFactor = ${d?`preparedRows[preparedWord + 1u]`:`clearSky`};
  ${u?`
  let positionWord = positionsOffset + 3u * rowIndex;
  let position = vec3f(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
  let camera = readParameterVector(5u);
  if (!isFiniteVector(position) || !isFiniteVector(camera)) { return MISSING_RELIGHT_RESULT; }
  // The SH helper points away from the eye. Relight specular needs the opposite direction.
  let eyeDirection = -getSplatSHViewDirection(bitcast<vec3u>(position), bitcast<vec3u>(camera));
  if (all(eyeDirection == vec3f(0.0))) { return MISSING_RELIGHT_RESULT; }
  let color = shadeRelightMaterial(base, normal, eyeDirection, lighting, direct, skyFactor,
    preparedRows[preparedWord + 2u], preparedRows[preparedWord + 3u]);
`:`
  let original = readRelightLight(8u);
  if (!original.valid) { return MISSING_RELIGHT_RESULT; }
  let originalFactor = getDiffuseFactor(normal, original, 1.0, clearSky);
  if (originalFactor < ${b(ne)}) {
    return MISSING_RELIGHT_RESULT;
  }
  let color = base * (getDiffuseFactor(normal, lighting, direct, skyFactor) / originalFactor);
`}
  if (!isFiniteVector(color)) { return MISSING_RELIGHT_RESULT; }
  return SplatRelightResult(vec4f(color, alpha), true);
}
`,body:`
let direct = preparedRows[preparedRowsOffset + 4u * index];
var color = vec4f(vec3f(getNaN()), 0.0);
var valid = false;
if (direct >= 0.0) {
  let shaded = shadeRelightRow(index, direct);
  valid = shaded.valid;
  if (valid) { color = shaded.color; }
}
let outputWord = outputColorsOffset + 4u * index;
outputColors[outputWord] = color.x;
outputColors[outputWord + 1u] = color.y;
outputColors[outputWord + 2u] = color.z;
outputColors[outputWord + 3u] = color.w;
validity[validityOffset + index] = u32(valid);
invalidRows[invalidRowsOffset + index] = u32(direct != MASKED_ROW && !valid);
`})}function U(e,{id:t,normalStatus:n,solarExposure:r,skyView:i,output:a}){let o=[],s=[],c=[];for(let[e,t]of[[`normal`,n],[`solar`,r?.status],[`sky`,i?.status]]){if(t===void 0)continue;let n=H(o,`${e}CandidateOverflow`,t.candidateOverflow,`0u`,`0u`),r=H(o,`${e}Complete`,t.complete,`0u`,`1u`);s.push(`${n} != 0u`),c.push(`${r} != 1u`)}return o.push(_(`candidateOverflow`,a.status.candidateOverflow,`read_write`),_(`inputIncomplete`,a.status.inputIncomplete,`read_write`)),v(e,{id:`${t}-status`,operation:R,invocationCount:1,bindings:o,body:`
candidateOverflow[candidateOverflowOffset] = u32(${s.join(` || `)||`false`});
inputIncomplete[inputIncompleteOffset] = u32(${c.join(` || `)||`false`});
`})}function W(e,{id:t,normalStatus:n,solarExposure:r,skyView:i,material:a,output:o}){let s=[],c=[String(!a||i!==void 0)];for(let[e,t]of[[`normal`,n],[`solar`,r?.status],[`sky`,i?.status]]){if(t?.approximation===void 0)continue;let n=H(s,`${e}Approximation`,t.approximation,`0u`,`0u`);c.push(`${n} != 0u`)}return s.push(_(`approximation`,o.status.approximation,`read_write`)),v(e,{id:`${t}-approximation`,operation:R,invocationCount:1,bindings:s,body:`
approximation[approximationOffset] = u32(${c.join(` || `)});
`})}var G=[`candidateOverflow`,`inputIncomplete`,`invalidCount`,`approximation`],le=[`candidateOverflow`,`complete`,`approximation`,`invalidCount`],K=4*Float32Array.BYTES_PER_ELEMENT,ue=o/K;function q(t,n,i,o,s){e(t,i!=null,`${n} must be one packed ${o} view`),a(i,[o],`${t} ${n}`,t),r(t,n,i,s)}function J(t,n,r,i,a){if(r===void 0)return;e(t,typeof r==`object`&&!!r,`${n} must be given as an object`);let o=d(r,[`validity`,`status`]),s=r[i];q(t,`${n}.${i}`,s,`float32`,a),q(t,`${n}.validity`,o.validity,`uint32`,a);let c=Y(t,`${n}.status`,o.status);return{values:s,validity:o.validity,status:c}}function Y(t,n,r){e(t,typeof r==`object`&&!!r,`${n} must be given as an object`);let i=f(t,r,le,n);q(t,`${n}.candidateOverflow`,i.candidateOverflow,`uint32`,1);for(let e of[`complete`,`approximation`,`invalidCount`])i[e]!==void 0&&q(t,`${n}.${e}`,i[e],`uint32`,1);return i}function X(e,t){return{[`${e}.candidateOverflow`]:t?.candidateOverflow,[`${e}.complete`]:t?.complete,[`${e}.approximation`]:t?.approximation}}var de=class{id;spatialContext;estimatedCommandNodeCount;plan;views;statusViews;constructor(t){let n=d(t,[`id`,`spatialContext`,`normals`,`normalStatus`,`mask`,`albedo`,`colors`,`positions`,`roughness`,`metallic`,`solarExposure`,`skyView`,`parameters`,`output`]),r=n.id??`gpu-splat-relight`;this.id=r,this.spatialContext=m(r,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]});let{normals:a,mask:o,albedo:l,colors:u,positions:p,roughness:h,metallic:_,parameters:v}=n,y=a?.length??0;q(r,`normals`,a,`float32x3`,y),i(r,`normals.length`,y,0,ue,`GPU_SPLAT_RELIGHT_MAXIMUM_ROWS`),e(r,l!==void 0!=(u!==void 0),`exactly one of albedo and colors must be given`);let b=l!==void 0,x=l??u,S=b?`albedo`:`colors`;q(r,S,x,`float32x4`,y),b?q(r,`positions`,p,`float32x3`,y):e(r,p===void 0&&h===void 0&&_===void 0,`positions, roughness and metallic require albedo`),h!==void 0&&q(r,`roughness`,h,`float32`,y),_!==void 0&&q(r,`metallic`,_,`float32`,y),o!==void 0&&q(r,`mask`,o,`uint32`,y),q(r,`parameters`,v,`float32`,13);let C=n.normalStatus===void 0?void 0:Y(r,`normalStatus`,n.normalStatus),w=J(r,`solarExposure`,n.solarExposure,`exposures`,y),T=J(r,`skyView`,n.skyView,`skyViewFactors`,y),E=w&&{exposures:w.values,validity:w.validity,status:w.status},D=T&&{skyViewFactors:T.values,validity:T.validity,status:T.status};e(r,n.output!=null,`output must be given`);let O=d(n.output,[`colors`,`validity`,`status`]);e(r,O.status!==null&&typeof O.status==`object`,`output.status must be given as an object`);let k=f(r,O.status,G),A={...O,status:k};q(r,`output.colors`,A.colors,`float32x4`,y),q(r,`output.validity`,A.validity,`uint32`,y);for(let e of G)q(r,`output.status.${e}`,k[e],`uint32`,1);let j={...X(`normalStatus`,C),...X(`solarExposure.status`,E?.status),...X(`skyView.status`,D?.status)},M={normals:a,mask:o,[S]:x,positions:p,roughness:h,metallic:_,parameters:v,"solarExposure.exposures":E?.exposures,"solarExposure.validity":E?.validity,"skyView.skyViewFactors":D?.skyViewFactors,"skyView.validity":D?.validity,"normalStatus.invalidCount":C?.invalidCount,"solarExposure.status.invalidCount":E?.status.invalidCount,"skyView.status.invalidCount":D?.status.invalidCount,...j},N={"output.colors":A.colors,"output.validity":A.validity},P={"output.status.candidateOverflow":k.candidateOverflow,"output.status.inputIncomplete":k.inputIncomplete},F={...P,"output.status.invalidCount":k.invalidCount,"output.status.approximation":k.approximation},I={...N,...F};c(r,I,M),g(r,I,{separateDispatches:!0}),y>0&&g(r,N,{strictAlignedBindings:!0}),g(r,P,{strictAlignedBindings:!0}),this.views={...M,...I},this.statusViews={...j,...F},this.plan={id:r,rowCount:y,normals:a,normalStatus:C,mask:o,sourceColors:x,material:b,positions:p,roughness:h,metallic:_,solarExposure:E,skyView:D,parameters:v,output:A},this.estimatedCommandNodeCount=y===0?3:4+ee(y),s(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r,rowCount:i,output:a}=this.plan;if(i===0)return n(r,e,Object.values(this.views)),h(e,r,this.statusViews),[U(e,this.plan),W(e,this.plan),y(e,{id:`${r}-clear-invalid`,operation:`GPUSplatRelight`,view:a.status.invalidCount,type:`u32`,value:`0u`})];h(e,r,this.views),t(e.device,r,`preparedRows`,i*K,`reduce the Gaussian row count`);let o=u(e,`${r}-prepared-rows`,`float32x4`,i),s=u(e,`${r}-invalid-rows`,`uint32`,i);return[se(e,this.plan,o),ce(e,this.plan,o,s),...new p({id:`${r}-invalid-count`,input:s,output:a.status.invalidCount,operation:`sum`}).getCommandNodes(e),U(e,this.plan),W(e,this.plan)]}},Z=[.23,.28],Q=.42;function $(e,t,n){return[2*e*(t-.5),2*(.5-n)]}var fe=E({parameters:P,caption:`Relight synthetic terrain materials. The ridge and canopy block direct sun and sampled sky.`,createInputs:({aspect:e})=>{let t=M(e,44),{data:n,positions:r,targetCount:i}=t,a=new Float32Array(i*3),o=new Float32Array(i*4),s=new Float32Array(i),c=n.getGroundElevation;for(let e=0;e<i;e++){let[t,i,l]=r.subarray(e*3,e*3+3),u=(c(t+1,i)-c(t-1,i))/2,d=(c(t,i+1)-c(t,i-1))/2;a.set([-u,-d,1],e*3);let f=Math.hypot((t-n.lake[0])/186,(i-n.lake[1])/118)<.88,p=D((l-110)/230,0,1),m=k[A.meadow],h=k[A.snow],g=f?k[A.water]:m.map((e,t)=>e+(h[t]-e)*p);o.set([...g,1],e*4),s[e]=f?.32:.75}return{...t,normals:a,albedo:o,roughness:s,sunOffset:$(e,...Z)}},build(e,t){let{targetCount:n}=t,r=j(e,t.data),i=e.upload(`terrain-positions`,`float32x3`,t.positions),a=e.upload(`terrain-normals`,`float32x3`,t.normals),o=e.upload(`terrain-albedo`,`float32x4`,t.albedo),s=e.upload(`terrain-roughness`,`float32`,t.roughness),c=e.allocate(`sun-directions`,`float32x4`,1),l={exposures:e.allocate(`solar-exposures`,`float32`,n).view,sunlitWeights:e.allocate(`sunlit-weights`,`float32`,n).view,validity:e.allocate(`solar-validity`,`uint32`,n).view,targetStatus:e.allocate(`solar-target-status`,`uint32`,n).view,status:O(e,`solar`,[`candidateOverflow`,`invalidCount`]).views};e.graph.add(new T({...r,...N,targets:i.view,sunDirections:c.view,directionCount:1,incidence:`none`,maximumDistance:800,output:l}));let u={skyViewFactors:e.allocate(`sky-view-factors`,`float32`,n).view,validity:e.allocate(`sky-validity`,`uint32`,n).view,targetStatus:e.allocate(`sky-target-status`,`uint32`,n).view,status:O(e,`sky`,[`candidateOverflow`,`invalidCount`,`approximation`]).views};e.graph.add(new w({...r,...N,targets:i.view,normals:a.view,directionCount:12,weighting:`cosine`,maximumDistance:800,output:u}));let d=e.allocate(`relight-settings`,`float32`,13),f=e.allocate(`relit-colors`,`float32x4`,n),p=e.allocate(`relight-validity`,`uint32`,n),m=O(e,`relight`,[`candidateOverflow`,`inputIncomplete`,`invalidCount`,`approximation`]);return e.graph.add(new de({positions:i.view,normals:a.view,albedo:o.view,roughness:s.view,solarExposure:l,skyView:u,parameters:d.view,output:{colors:f.view,validity:p.view,status:m.views}})),{outputs:{albedo:o,colors:f},update:e=>{let n=re({sunDirection:[...t.sunOffset,Q],sunIrradiance:e.sunIrradiance,skyRadiance:e.skyRadiance,cameraPosition:[0,0,2400]});d.write(n),c.write(Float32Array.of(n[0],n[1],n[2],1))}}},interaction:{kind:`aim`,hint:`aim the sun`,rest:Z,resolve(e,{inputs:t,world:n}){let[r,i]=$(n.width/n.height,e.unitX,e.unitY),a=r!==t.sunOffset[0]||i!==t.sunOffset[1];t.sunOffset=[r,i];let o=(Math.round(Math.atan2(r,i)*180/Math.PI)+360)%360,s=Math.round(Math.atan2(Q,Math.hypot(r,i))*180/Math.PI);return{rerun:a,glyphs:[{shape:`arrow`,from:[n.width*.5,n.height*.5],to:[e.x,e.y]}],readout:`Sun ${o}° / ${s}° up`}}},draw:({inputs:{grid:e},outputs:t})=>[{layer:`image`,colors:t.albedo,columns:e.width,rows:e.height,context:!0},{layer:`image`,colors:t.colors,columns:e.width,rows:e.height,smoothing:!0}]});export{fe as default};