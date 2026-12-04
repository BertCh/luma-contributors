import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{p as n}from"./wgsl-common-BKrfDSni.js";import{N as r,O as i,_ as a,j as o,u as s,v as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,o as u,r as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as f,n as p}from"./pointcloud-chunk-kernel-nodes-BLEtAgtM.js";import{c as m,n as h}from"./pointcloud-grid-index-Q_wrDRH7.js";import{a as g,r as _,t as v}from"./gpu-pointcloud-surfaces-B_Gu4s15.js";import{n as y}from"./define-run-CmSjKmXo.js";import{M as b}from"./pointer-overlay-BrluZLp7.js";import{c as x,r as S}from"./text-fVlFSh6m.js";import{S as C,_ as w,f as T,g as E,i as D,l as O,n as k,r as A,s as j,u as M,y as N}from"./helpers-Drz5mMx0.js";import{_h as P}from"./entry-preview-BpX85BBF.js";import{n as F,s as I}from"./pointcloud-display-run-DDueSZqC.js";function L(t,n,r){e(t,n.radius>0&&Math.fround(n.radius**2)>0&&Number.isFinite(Math.fround(n.radius**2)),`interpolation.radius must be positive with a finite nonzero float32 square`),i(t,`interpolation.radius in cells`,n.radius/r.cellSize,64),e(t,Math.fround((n.power??2)/2)>0&&(n.power??2)<=8,`interpolation.power must be positive in float32 and at most GPU_POINT_CLOUD_MAXIMUM_IDW_POWER (8)`),a(t,`interpolation.minimumSupport`,n.minimumSupport??1)}var R=[`gridParameters`,`parameters`,`id`,`positions`,`grid`,`terrain`,`coverage`,`coverageBit`,`interpolation`,`output`],z=[`heights`,`status`],B=[`origin`,`cellSize`,`width`,`height`,`rowDirection`,`cellMembership`],V=[`method`,`radius`,`power`,`minimumSupport`],H=`
const MAXIMUM_TERRAIN_ELEVATION: f32 = 0x1.fffffep127f;
const HALF_MAXIMUM_TERRAIN_ELEVATION: f32 = 0x1.fffffep126f;
// Spacing between adjacent values at the float32 elevation endpoint, before halving.
const TERRAIN_ENDPOINT_ULP: f32 = 0x1p104f;

fn halveTerrainElevation(value: f32) -> f32 {
  let word = bitcast<u32>(value);
  if ((word & 0x7f800000u) >= 0x01000000u) {
    // Rebase the exponent so fast math cannot move the halving after a weighted addition.
    return bitcast<f32>(word - 0x00800000u);
  }
  return value * 0.5;
}

fn restoreTerrainElevation(halfElevation: f32, minimum: f32, maximum: f32) -> f32 {
  if (!isFiniteValue(halfElevation)) { return halfElevation; }
  // Positive weights bound the elevation by the support. Clamp only after all signed
  // contributions, so rounding near the endpoints cannot overflow on restoration.
  let bounded = clamp(halfElevation, halveTerrainElevation(minimum), halveTerrainElevation(maximum));
  let word = bitcast<u32>(bounded);
  if ((word & 0x7f800000u) != 0u) {
    return bitcast<f32>(word + 0x00800000u);
  }
  return bounded * 2.0;
}
`,U=`
var useScaledElevation = false;
var minimumTerrainElevation = MAXIMUM_TERRAIN_ELEVATION;
var maximumTerrainElevation = -MAXIMUM_TERRAIN_ELEVATION;
`;function W(e){return`
minimumTerrainElevation = min(minimumTerrainElevation, terrainElevation);
maximumTerrainElevation = max(maximumTerrainElevation, terrainElevation);
// With bounded normalized weights, taps in the lower half of the float32 range have ample headroom.
// Switch once and keep the half-scale units even when later taps cancel the extreme values.
if (!useScaledElevation && abs(terrainElevation) > HALF_MAXIMUM_TERRAIN_ELEVATION) {
  ${e} = halveTerrainElevation(${e});
  useScaledElevation = true;
}
var interpolationElevation = terrainElevation;
if (useScaledElevation) {
  interpolationElevation = halveTerrainElevation(terrainElevation);
}
`}var G=class{props;id;estimatedCommandNodeCount;chunkPlan;constructor(n){this.props=n;let i=t(n,R);this.id=i.id??`gpu-pointcloud-height`,e(this.id,i.output!==void 0&&i.output!==null,`output must be given`);let l=t(i.grid,B),u=i.interpolation,p=u&&t(u,V),h=Object.freeze({...i,grid:Object.freeze({...l,origin:Object.freeze([l.origin[0],l.origin[1]])}),interpolation:p,output:t(i.output,z)});this.props=h,g(h.grid,this.id),m(this.id,h.gridParameters),h.interpolation?.method===`idw`&&L(this.id,h.interpolation,h.grid),h.parameters&&(o(h.parameters,[`uint32`],`${this.id} parameters`),r(this.id,`parameters`,h.parameters,5)),o(h.terrain,[`float32`],`${this.id} terrain`),o(h.coverage,[`uint32`],`${this.id} coverage`);for(let[e,t,n]of[[`positions`,h.positions,`float32x3`],[`heights`,h.output.heights,`float32`],[`status`,h.output.status,`uint32`]])for(let r of s(t))o(r,[n],`${this.id} ${e}`);this.chunkPlan=d(this.id,{positions:h.positions,heights:h.output.heights,status:h.output.status}),f(this.id,this.chunkPlan,[`positions`],[`heights`,`status`],{terrain:h.terrain,coverage:h.coverage,parameters:h.parameters,gridParameters:h.gridParameters},[{inputNames:[`positions`],outputNames:[`heights`,`status`],inputs:{terrain:h.terrain,coverage:h.coverage,parameters:h.parameters,gridParameters:h.gridParameters}}]),this.estimatedCommandNodeCount=1+this.chunkPlan.nonemptyChunkCount,c(this.id,this.estimatedCommandNodeCount);let _=h.grid.width*h.grid.height;r(this.id,`terrain`,h.terrain,_),r(this.id,`coverage`,h.coverage,_),r(this.id,`heights`,h.output.heights,h.positions.length),r(this.id,`status`,h.output.status,h.positions.length),a(this.id,`coverageBit`,h.coverageBit??4294967295)}getCommandNodes(e){let{positions:t,grid:r,terrain:i,coverage:a,interpolation:o,output:{heights:c,status:d}}=this.props;if(!this.chunkPlan.nonemptyChunkCount)return[];u(e,this.id,this.chunkPlan),l(e,this.id,{terrain:i,coverage:a,parameters:this.props.parameters,gridParameters:this.props.gridParameters});let f=this.props.parameters?`readParameters(0u)`:`${this.props.coverageBit??4294967295}u`,m=`(readCoverage(sampleIndex)&${f})!=0u && isFiniteValue(terrainElevation)`,g=`elevation = readTerrain(cellIndex);
if ((readCoverage(cellIndex) & ${f}) == 0u || !isFiniteValue(elevation)) { writeStatus(index, 2u); return; }`;if(o?.method===`bilinear`&&(g=`
${U}
let centered=coordinate-vec2f(0.5);let lower=vec2i(floor(centered));let fraction=fract(centered);
var valid=true;
var hasSmallTerrainTap = false;
for(var vertical=0;vertical<2;vertical++){for(var horizontal=0;horizontal<2;horizontal++){
 let weight=select(1.0-fraction.x,fraction.x,horizontal==1)*select(1.0-fraction.y,fraction.y,vertical==1);
 if(weight==0.0){continue;}let location=lower+vec2i(horizontal,vertical);
 if(any(location<vec2i(0))||any(location>=vec2i(${r.width},${r.height}))){valid=false;continue;}
 let sampleIndex=u32(location.y)*${r.width}u+u32(location.x);
 let terrainElevation=readTerrain(sampleIndex);
 if(!(${m})){valid=false;continue;}
 let terrainMagnitude = bitcast<u32>(terrainElevation) & 0x7fffffffu;
 hasSmallTerrainTap = hasSmallTerrainTap ||
   (terrainMagnitude != 0u && terrainMagnitude < bitcast<u32>(TERRAIN_ENDPOINT_ULP));
 ${W(`elevation`)}
 elevation+=weight*interpolationElevation;
}}
if(!valid){writeStatus(index, 2u);return;}
if(useScaledElevation){
 if (hasSmallTerrainTap && minimumTerrainElevation < 0.0 && maximumTerrainElevation > 0.0 &&
     abs(elevation) < TERRAIN_ENDPOINT_ULP * 0.5) {
   writeStatus(index, 4u); return;
 }
 elevation=restoreTerrainElevation(elevation, minimumTerrainElevation, maximumTerrainElevation);
}`),o?.method===`idw`){let e=this.props.gridParameters?`(i32(ceil(getScaledQuotient(sqrt(radiusSquared), readGridParameters(3u), 1.0, 0))) + 1)`:this.props.parameters?`i32(readParameters(4u))`:Math.ceil(o.radius/r.cellSize)+1,t=this.props.parameters?`bitcast<f32>(readParameters(1u))`:Math.fround(o.radius**2),n=this.props.parameters?`bitcast<f32>(readParameters(2u))`:Math.fround((o.power??2)/2),i=this.props.parameters?`readParameters(3u)`:`${o.minimumSupport??1}u`,a=a=>`
${a?`${U}\nvar lostPositiveWeight = false;`:``}
let center=vec2i(${r.cellMembership===`exact`?`cell`:`floor(coordinate)`});var meanElevation=0.0;var totalWeight=0.0;var minimumSquaredDistance=3.402823e38;var support=0u;var exact=false;
for(var row=max(0,center.y-${e});row<=min(${r.height-1},center.y+${e});row++){
 for(var column=max(0,center.x-${e});column<=min(${r.width-1},center.x+${e});column++){
  let sampleIndex=u32(row)*${r.width}u+u32(column);
  let terrainElevation=readTerrain(sampleIndex);
  if(!(${m})){continue;}
  let difference=(vec2f(f32(column),f32(row))+vec2f(0.5)-coordinate)*${this.props.gridParameters?`readGridParameters(3u)`:Math.fround(r.cellSize)};
  let distanceSquared=dot(difference,difference);if(distanceSquared>${t}){continue;}
  support++;if(distanceSquared==0.0){exact=true;elevation=terrainElevation;continue;}
  ${a?``:`if (abs(terrainElevation) > HALF_MAXIMUM_TERRAIN_ELEVATION) {
    needsScaledElevation = true;
    break;
  }`}
  // Normalize to the closest sample so near-centre queries cannot overflow inverse powers.
  if(distanceSquared<minimumSquaredDistance){
   ${a?`let rescaledWeight=totalWeight*pow(getScaledQuotient(distanceSquared,minimumSquaredDistance,1.0,0),${n});
   lostPositiveWeight = lostPositiveWeight || (totalWeight > 0.0 && rescaledWeight == 0.0);
   totalWeight=rescaledWeight;`:`totalWeight*=pow(getScaledQuotient(distanceSquared,minimumSquaredDistance,1.0,0),${n});`}
   minimumSquaredDistance=distanceSquared;
  }
  let weight=pow(getScaledQuotient(minimumSquaredDistance,distanceSquared,1.0,0),${n});
  let combinedWeight=totalWeight+weight;
  ${a?`let combinedWeightWord = bitcast<u32>(combinedWeight);
  let previousWeightWord = bitcast<u32>(totalWeight);
  let newWeightWord = bitcast<u32>(weight);
  lostPositiveWeight = lostPositiveWeight ||
    (newWeightWord != 0u && combinedWeightWord == previousWeightWord) ||
    (previousWeightWord != 0u && combinedWeightWord == newWeightWord);
  ${W(`meanElevation`)}`:``}
  meanElevation=meanElevation*(totalWeight/combinedWeight)+${a?`interpolationElevation`:`terrainElevation`}*(weight/combinedWeight);
  totalWeight=combinedWeight;
 }
 ${a?``:`if (needsScaledElevation) { break; }`}
}
${a?``:`if (!needsScaledElevation) {`}
let valid=exact||(support>=${i}&&totalWeight>0.0);
if(!valid){writeStatus(index, 2u);return;}
if(!exact){
 ${a?`if (useScaledElevation && lostPositiveWeight && minimumTerrainElevation != maximumTerrainElevation) {
   writeStatus(index, 4u); return;
 }`:``}
 elevation=meanElevation;
 ${a?`if(useScaledElevation){elevation=restoreTerrainElevation(elevation, minimumTerrainElevation, maximumTerrainElevation);}`:``}
}
${a?``:`}`}
`;g=`${this.props.gridParameters?`let radiusSquared = ${t};
if (!(getScaledQuotient(sqrt(radiusSquared), readGridParameters(3u), 1.0, 0) <= 64.0)) { writeStatus(index, 2u); return; }`:``}
// Keep the ordinary weight calculation independent of the precision diagnostics.
var needsScaledElevation = false;
{
 ${a(!1)}
}
if (needsScaledElevation) {
 ${a(!0)}
}`}let v={id:this.id,length:t.length,inputs:{positions:s(t)[0],terrain:i,coverage:a,...this.props.parameters?{parameters:this.props.parameters}:{},...this.props.gridParameters?{gridParameters:this.props.gridParameters}:{}},outputs:{heights:s(c)[0],status:s(d)[0]},declarations:n+(r.cellMembership===`exact`?h:``)+(o?H:``),body:`let position = readPositions(index);
${_(r,`position`,!!this.props.gridParameters)}
writeHeights(index, 0.0);
if (!inside || !isFiniteValue(position.x) || !isFiniteValue(position.y) || !isFiniteValue(position.z)) { writeStatus(index, 1u); return; }
var elevation=0.0;
${g}
let height=position.z-elevation;
// The signed difference can still overflow after a finite interpolation.
if(!isFiniteValue(elevation)||!isFiniteValue(height)){writeStatus(index, 3u);return;}
writeHeights(index,height);writeStatus(index, 0u);`};return p(e,{...v,plan:this.chunkPlan})}},K=9e3;function q({random:e,world:t}){let n=M(e,t.width,K),r=A(t.width,E(n.positions,K));return{cloud:n,layout:r,probe:D(n),mapPositions:j(r,n.positions,K),profilePositions:O(r,n.positions,K),focus:{row:-1}}}var J=y({parameters:P,caption:`Height above ground per point; the strip below is the side profile (x against height).`,createInputs:q,build(e,t,n){let r=k(t.cloud.width,n.cellSize),i=r.width*r.height,a=e.allocate(`positions`,`float32x3`,K),o=e.allocate(`terrain`,`float32`,i),s=e.allocate(`coverage`,`uint32`,i);e.graph.add(new v({positions:a.view,classifications:e.upload(`classes`,`uint32`,t.cloud.classes).view,groundClass:2,grid:r,output:{terrain:o.view,surface:e.allocate(`surface`,`float32`,i).view,canopy:e.allocate(`canopy`,`float32`,i).view,coverage:s.view}}));let c=e.allocate(`heights`,`float32`,K),l=e.allocate(`status`,`uint32`,K);e.graph.add(new G({positions:a.view,grid:r,terrain:o.view,coverage:s.view,coverageBit:2,interpolation:n.interpolation===0?void 0:n.interpolation===1?{method:`bilinear`}:{method:`idw`,radius:n.cellSize*3},output:{heights:c.view,status:l.view}}));let u=e.upload(`map`,`float32x2`,t.mapPositions),d=e.upload(`profile`,`float32x2`,t.profilePositions);return{outputs:{map:u,profile:d,displayMap:F(e,`supported-map`,u,l,K,{components:2}),displayProfile:F(e,`supported-profile`,d,l,K,{components:2}),heights:F(e,`supported-heights`,c,l,K),status:l},update:e=>a.write(w(t.cloud,e.noise))}},async afterRun({outputs:e,inputs:t}){let n=await e.heights.buffer.readAsync(),r=new Float32Array(n.buffer.slice(n.byteOffset,n.byteOffset+n.byteLength)),i=0;for(let e of r)Number.isFinite(e)&&e>i&&(i=e);return{maximumHeight:Math.max(i,.01)/t.cloud.scale}},rebuildOn:[`interpolation`,`cellSize`],interaction:{kind:`probe`,hint:`hover a point`,rest:({inputs:e})=>{let t=e.probe.restRow,[n,r]=C(e.layout,e.cloud.footprint[t*2],e.cloud.footprint[t*2+1]);return[n/e.layout.width,1-r]},resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let{cloud:a,layout:o,probe:s}=t,[c,l]=T(o,e.x,Math.max(e.y,o.offsetY)),u=s.index.within(c,l,a.width*.1),d=b(s.index,c,l,t.focus.row);for(let e of u)(d<0||a.positions[e*3+2]>a.positions[d*3+2])&&(d=e);if(t.focus.row=d,d<0)return{};let f=i(n.status)?.[d],p=f===0?i(n.heights)?.[d]:void 0,m=a.positions[d*3],h=a.positions[d*3+1],g=a.positions[d*3+2],_=r.cellSize,v=C(o,Math.floor(m/_)*_,Math.floor(h/_)*_),y=N(o,m,g),x=p===void 0?y:N(o,m,Math.max(g-p,0)),S=p===void 0?void 0:p/a.scale;return{glyphs:[{shape:`box`,minimum:v,maximum:[v[0]+_*o.scale,v[1]+_*o.scale]},{shape:`line`,from:x,to:y},{shape:`dot`,at:y}],readout:`${I(f)} · height ${p===void 0?`unavailable`:p.toFixed(2)}${S===void 0?``:` (${S.toFixed(0)} m)`} · ${[`cell`,`bilinear`,`idw`][r.interpolation]}`}}},draw:({inputs:e,outputs:t,extra:n,theme:r})=>{let i=r.background[0]<.5,a=n?n.maximumHeight*e.cloud.scale:.2,{layout:o}=e,s={values:t.heights,range:[0,a],fade:!0},c=[{text:`top view`,at:[o.offsetX,.995],anchor:`top-left`,offset:[2,0],role:`title`},{text:`side profile`,at:[o.offsetX,o.profileBottom+o.profileHeight+.004],anchor:`bottom-left`,offset:[2,0],role:`title`}];return[{layer:`dots`,context:!0,positions:t.map,radius:2.4},{layer:`dots`,context:!0,positions:t.profile,radius:2},{layer:`dots`,positions:t.displayMap,...s,radius:2.8},{layer:`dots`,positions:t.displayProfile,...s,radius:2.2},{layer:`text`,...x({labels:c},S({corner:`top-right`,title:`height above ground`,entries:[{label:`ground (0 m)`,swatch:[.45,.48,.58]},{label:n?`top of the ramp: ${Math.round(n.maximumHeight)} m`:`top of the ramp: higher`,swatch:i?[1,.93,.55]:[.35,.05,.35]}]}))}]}});export{J as default};