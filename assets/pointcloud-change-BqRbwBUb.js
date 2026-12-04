import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{u as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{N as i,O as a,T as o,_ as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as c,o as l,r as u}from"./pointcloud-grid-index-Q_wrDRH7.js";import{a as d,i as f,n as p}from"./pointcloud-kernel-nodes-Dezkgqvk.js";import{a as m,i as h,t as g}from"./pointcloud-limits-D7Eoz48I.js";import{a as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as v}from"./define-run-CmSjKmXo.js";import{M as y,N as b}from"./pointer-overlay-BrluZLp7.js";import{i as x,l as S,n as C}from"./pointcloud-display-run-DDueSZqC.js";import{u as w}from"./helpers-Drz5mMx0.js";import{Ch as T}from"./entry-preview-BpX85BBF.js";var E=4096,D=256,O=`
fn getEpochSamplingVariance(variance: f32, correlationSum: f32, count: u32) -> f32 {
  let supportSquared = f32(count) * f32(count);
  let varianceExponent = (bitcast<u32>(variance) >> 23u) & 255u;
  let correlationExponent = (bitcast<u32>(correlationSum) >> 23u) & 255u;
  // With bias 127 on both exponents, a sum of 381 can yield an exponent of 128
  // after mantissa multiplication. Divide first on that path, preserving the ordinary order.
  if (correlationExponent < 255u && varianceExponent + correlationExponent >= 381u) {
    // The exact correlation fraction is at most one. Block rounding can push it slightly higher.
    return variance * min(correlationSum / supportSquared, 1.0);
  }
  return variance * correlationSum / supportSquared;
}
`;function k(e){return`
fn quarterChangeVariance(variance: f32) -> f32 {
  let bits = bitcast<u32>(variance) & 0x7fffffffu;
  // On this path another variance is at least 2^126. These tiny terms cannot affect its sum.
  if (bits < 0x01800000u) { return 0.0; }
  return bitcast<f32>(bits - (2u << 23u));
}
fn getChangeUncertainty(reference: f32, comparison: f32, registration: f32) -> f32 {
  let maximum = max(${e?`max(reference, comparison), registration`:`reference, comparison`});
  // Three terms below 2^126 cannot overflow. Quarter by editing exponent bits so the
  // shader compiler cannot factor out the scale and reintroduce an overflowing addition.
  if ((bitcast<u32>(maximum) & 0x7fffffffu) >= 0x7e800000u) {
    let scaledSampling = quarterChangeVariance(reference) + quarterChangeVariance(comparison);
    let deviation = ldexp(sqrt(scaledSampling${e?` + quarterChangeVariance(registration)`:``}), 1);
    return ${e?`deviation`:`deviation + sqrt(registration)`};
  }
  let sampling = reference + comparison;
  return ${e?`sqrt(sampling + registration)`:`sqrt(sampling) + sqrt(registration)`};
}
`}function A(t,n){if(s(t,`minimumSupport`,n.minimumSupport??3,2),e(t,(n.registrationError??0)>=0&&Number.isFinite(Math.fround((n.registrationError??0)**2)),`registrationError must be nonnegative with a finite float32 square`),e(t,Math.fround(n.confidenceMultiplier??1.96)>0&&Number.isFinite(Math.fround(n.confidenceMultiplier??1.96)),`confidenceMultiplier must be positive and finite in float32; received ${n.confidenceMultiplier??1.96}, rounded ${Math.fround(n.confidenceMultiplier??1.96)}`),n.samplingCovariance){let r=n.samplingCovariance;e(t,[r.referenceVariance,r.comparisonVariance].every(e=>e>=0&&Number.isFinite(Math.fround(e))),`samplingCovariance variances must be nonnegative and finite in float32`),e(t,r.correlationLength>0&&Number.isFinite(Math.fround(2*r.correlationLength**2))&&Math.fround(r.correlationLength**2)>0,`samplingCovariance.correlationLength must be positive with a finite nonzero float32 square`)}if(n.registrationCovariance){e(t,n.registrationCovariance.every(e=>Number.isFinite(Math.fround(e))),`registrationCovariance must hold finite numbers`);let r=Math.max(...n.registrationCovariance.map(Math.abs)),[i,a,o,s,c,l]=n.registrationCovariance.map(e=>r>0?e/r:0),u=32*2**-52;e(t,i>=0&&s>=0&&l>=0&&i*s-a*a>=-u&&i*l-o*o>=-u&&s*l-c*c>=-u,`registrationCovariance must be positive semidefinite`),e(t,i*s*l+2*a*o*c-i*c*c-s*o*o-l*a*a>=-u,`registrationCovariance must be positive semidefinite`)}}var j=[`parameters`,`id`,`reference`,`comparison`,`cores`,`normals`,`alignment`,`radius`,`halfDepth`,`minimumSupport`,`registrationError`,`registrationCovariance`,`uncertaintyCombination`,`confidenceMultiplier`,`samplingCovariance`,`grid`,`output`],M=[`changes`,`roughness`,`counts`,`status`],N=class{props;id;constructor(t){let n=r(t,j);this.id=n.id??`gpu-pointcloud-change`;let s=n.grid&&r(n.grid,[`origin`,`cellSize`,`dimensions`]),c=Object.freeze({...n,...s&&{grid:Object.freeze({...s,origin:Array.isArray(s.origin)?Object.freeze(s.origin.slice()):s.origin,dimensions:Array.isArray(s.dimensions)?Object.freeze(s.dimensions.slice()):s.dimensions})},...typeof n.alignment==`object`&&n.alignment!==null&&{alignment:r(n.alignment,[`transform`])},...n.samplingCovariance&&{samplingCovariance:r(n.samplingCovariance,[`referenceVariance`,`comparisonVariance`,`correlationLength`])},...n.registrationCovariance&&{registrationCovariance:Object.freeze([...n.registrationCovariance])},output:n.output&&r(n.output,M)});if(o(this.id,c,{reference:{required:!0,viewType:`data`,formats:[`float32x3`]},comparison:{required:!0,viewType:`data`,formats:[`float32x3`]},cores:{required:!0,viewType:`data`,formats:[`float32x3`]},normals:{required:!0,viewType:`data`,formats:[`float32x3`]},parameters:{required:!1,viewType:`data`,formats:[`uint32`]},"alignment.transform":{required:!1,viewType:`data`,formats:[`float32`]},"output.changes":{required:!0,viewType:`data`,formats:[`float32x3`]},"output.roughness":{required:!0,viewType:`data`,formats:[`float32x3`]},"output.counts":{required:!0,viewType:`data`,formats:[`uint32`]},"output.status":{required:!0,viewType:`data`,formats:[`uint32`]}}),this.props=c,e(this.id,c.alignment===`already-aligned`||typeof c.alignment==`object`&&c.alignment!==null&&!!c.alignment.transform,`alignment must be 'already-aligned' or hold a float32 transform; received `+String(c.alignment)),e(this.id,c.uncertaintyCombination===void 0||c.uncertaintyCombination===`linear`||c.uncertaintyCombination===`quadrature`,`uncertaintyCombination must be 'linear' or 'quadrature'; received `+String(c.uncertaintyCombination)),f(this.id,{reference:c.reference,comparison:c.comparison,cores:c.cores,normals:c.normals,parameters:c.parameters,transform:c.alignment===`already-aligned`?void 0:c.alignment.transform},{changes:c.output.changes,roughness:c.output.roughness,counts:c.output.counts,status:c.output.status},[{inputs:{reference:c.reference,comparison:c.comparison,cores:c.cores,normals:c.normals,parameters:c.parameters},outputs:{counts:c.output.counts}},{inputs:{counts:c.output.counts,...c.parameters?{parameters:c.parameters}:{cores:c.cores,normals:c.normals}},outputs:{changes:c.output.changes,roughness:c.output.roughness,status:c.output.status}}]),e(this.id,c.alignment===`already-aligned`||c.alignment.transform.length===16,`alignment must be 'already-aligned' or hold a transform of 16 rows`),e(this.id,c.radius>0&&Number.isFinite(Math.fround(c.radius**2))&&Math.fround(c.radius**2)>0,`radius must be positive with a finite nonzero float32 square`),e(this.id,Math.fround(c.halfDepth)>0&&Number.isFinite(Math.fround(c.halfDepth)),`halfDepth must be positive and finite in float32; received ${c.halfDepth}, rounded ${Math.fround(c.halfDepth)}`),A(this.id,c),c.parameters&&i(this.id,`parameters`,c.parameters,12),c.samplingCovariance&&a(this.id,`samplingCovariance points per cloud`,Math.max(c.reference.length,c.comparison.length),h),c.grid){l(this.id,`grid`,c.grid);let t=Math.ceil(2*Math.hypot(c.halfDepth,c.radius)/c.grid.cellSize)+3;e(this.id,t**3<=g,`each core would visit ${t**3} grid cells, above the ${g} limit; enlarge the grid cellSize`)}else{let t=c.cores.length*(c.reference.length+c.comparison.length);e(this.id,t<=m,`cores x (reference + comparison) is ${t}, above the ${m} limit of a scan without an index; pass grid`)}i(this.id,`normals`,c.normals,c.cores.length),i(this.id,`changes`,c.output.changes,c.cores.length),i(this.id,`roughness`,c.output.roughness,c.cores.length),i(this.id,`status`,c.output.status,c.cores.length),i(this.id,`counts`,c.output.counts,c.cores.length*2)}getCommandNodes(e){let{reference:r,comparison:i,cores:a,normals:o,grid:s,parameters:l,output:{changes:f,roughness:m,counts:h,status:g}}=this.props;_(e,this.id,{reference:r,comparison:i,cores:a,normals:o,changes:f,roughness:m,counts:h,status:g,parameters:l,transform:this.props.alignment===`already-aligned`?void 0:this.props.alignment.transform}),d(e,this.id,{"M3C2 moments and settings":a.length*12,"aligned comparison":this.props.alignment===`already-aligned`?0:i.length*12}),s&&(c(e,this.id,r,s.dimensions),c(e,this.id,i,s.dimensions));let v=[],y=i;this.props.alignment!==`already-aligned`&&(y=n(e,`${this.id}-aligned-comparison`,`float32x3`,i.length),v.push(...p(e,{id:`${this.id}-align`,length:i.length,inputs:{comparison:i,transform:this.props.alignment.transform},outputs:{aligned:y},body:`let rotation = mat3x3f(vec3f(readTransform(0u),readTransform(1u),readTransform(2u)),vec3f(readTransform(4u),readTransform(5u),readTransform(6u)),vec3f(readTransform(8u),readTransform(9u),readTransform(10u)));
let translation = vec3f(readTransform(12u),readTransform(13u),readTransform(14u));
writeAligned(index,rotation*readComparison(index)+translation);`})));let b=t(this.props.halfDepth),x=t(this.props.radius**2),S=l?`readParameters(0u)`:`${this.props.minimumSupport??3}u`,C=this.props.samplingCovariance,w=`let registrationCovariance = mat3x3f(${l?[3,4,5,4,6,7,5,7,8].map(e=>`bitcast<f32>(readParameters(${e}u))`).join(`,`):(()=>{let[e,n,r,i,a,o]=this.props.registrationCovariance??[0,0,0,0,0,0];return[e,n,r,n,i,a,r,a,o].map(t).join(`,`)})()});
let registrationVariance = max(dot(normal,registrationCovariance*normal),0.0)+${l?`bitcast<f32>(readParameters(1u))`:t((this.props.registrationError??0)**2)};`,T={reference:n(e,`${this.id}-reference-moments`,`float32`,a.length*3),comparison:n(e,`${this.id}-comparison-moments`,`float32`,a.length*3)};for(let[n,i,c]of[[0,`reference`,r],[1,`comparison`,y]]){let r=s?u(e,`${this.id}-${i}-grid`,c,s):void 0;r&&v.push(...r.nodes);let d=(e,t,n)=>s?`for (var depth${t} = lower.z; depth${t} <= upper.z; depth${t}++) {
 for (var row${t} = lower.y; row${t} <= upper.y; row${t}++) {
  for (var column${t} = lower.x; column${t} <= upper.x; column${t}++) {
   let cell${t} = (u32(depth${t}) * ${s.dimensions[1]}u + u32(row${t})) * ${s.dimensions[0]}u + u32(column${t});
   for (var slot${t} = readOffsets(cell${t}); slot${t} < readOffsets(cell${t} + 1u); slot${t}++) {
    let ${e} = readSortedIndices(slot${t});
${n}
   }
  }
 }
}`:`for (var ${e} = 0u; ${e} < ${c.length}u; ${e}++) {
${n}
}`,f=s?`// Bounding box of the cylinder: half-depth along the normal plus radius across it, one cell of margin.
let halfExtent = vec3f(${b}) * abs(normal) + ${t(this.props.radius)} * sqrt(max(vec3f(1.0) - normal * normal, vec3f(0.0)));
let displacement = core - vec3f(${s.origin.map(t).join(`,`)});
// Clamp in floating point before integer conversion so far-away cores cannot overflow cell coordinates.
let lower = vec3i(clamp(floor(getPointCloudQuotient3(displacement - halfExtent, ${t(s.cellSize)})) - vec3f(1.0), vec3f(0.0), vec3f(${s.dimensions.map(e=>`${e}.0`).join(`,`)})));
let upper = vec3i(clamp(floor(getPointCloudQuotient3(displacement + halfExtent, ${t(s.cellSize)})) + vec3f(1.0), vec3f(-1.0), vec3f(${s.dimensions.map(e=>`${e-1}.0`).join(`,`)})));`:``,m=e=>`let ${e}Point=readPoints(${e});let ${e}Delta=${e}Point-core;let ${e}Normal=dot(${e}Delta,normal);let ${e}Radial=${e}Delta-normal*${e}Normal;
 if(!(abs(${e}Normal)<=${b})||!(dot(${e}Radial,${e}Radial)<=${x})){continue;}`,g=``;if(C){let e=`exp(-getScaledQuotient(dot(separation,separation),${l?`bitcast<f32>(readParameters(11u))`:t(2*C.correlationLength**2)},1.0,0))`,n=s?d(`second`,`Second`,` if(second==first){continue;}
 ${m(`second`)}
 let separation=firstPoint-secondPoint;partialSum+=${e};`):`for(var second=first+1u;second<${c.length}u;second++){
  ${m(`second`)}
  let separation=firstPoint-secondPoint;partialSum+=2.0*${e};
 }`;g=`var correlationSum=0.0;
var blockSum=0.0;
var blockRows=0u;
let reduceInBlocks=count>${E}u;
${d(`first`,`First`,` ${m(`first`)}
 // Smaller supports preserve the existing sequence of float32 additions.
 var partialSum=select(correlationSum,0.0,reduceInBlocks);
 partialSum+=1.0;
 ${n}
 if (reduceInBlocks) {
   blockSum+=partialSum;
   blockRows++;
   if (blockRows==${D}u) {
     correlationSum+=blockSum;
     blockSum=0.0;
     blockRows=0u;
   }
 } else {
   correlationSum=partialSum;
 }`)}
writeMoments(index*3u+2u,correlationSum+blockSum);`}v.push(...p(e,{id:`${this.id}-${i}`,length:a.length,inputs:{points:c,...l?{parameters:l}:{},cores:a,normals:o,...r?{sortedIndices:r.sortedIndices,offsets:r.offsets}:{}},outputs:{counts:h,moments:T[i]},body:`let core = readCores(index); let normal = safeNormal(readNormals(index));
writeCounts(index*2u+${n}u,0u); writeMoments(index*3u,0.0); writeMoments(index*3u+1u,0.0); writeMoments(index*3u+2u,0.0);
if (!all(abs(core) <= vec3f(3.402823e38)) || dot(normal,normal) < 0.5) { return; }
${f}
var count = 0u; var mean = 0.0; var variance = 0.0;
${d(`point`,``,`  let difference = readPoints(point) - core;
  let distance = dot(difference,normal);
  let radial = difference - normal * distance;
  if (!(abs(distance) <= ${b}) || !(dot(radial,radial) <= ${x})) { continue; }
  count++; let delta = distance - mean; mean += delta / f32(count); variance += delta * (distance - mean);`)}
writeCounts(index*2u+${n}u,count); writeMoments(index*3u,mean); writeMoments(index*3u+1u,variance);
// The pair sum is wasted work below the support minimum; the final kernel then reports insufficient support.
if (count < ${S}) { return; }
${g}`}))}let A=s?`// Cells the cylinder needs (without the search margin) that lie outside the grid.
let outsideHalfExtent = vec3f(${b}) * abs(normal) + ${t(this.props.radius)} * sqrt(max(vec3f(1.0) - normal * normal, vec3f(0.0)));
let outsideDisplacement = core - vec3f(${s.origin.map(t).join(`,`)});
let outsideLower = floor(getPointCloudQuotient3(outsideDisplacement - outsideHalfExtent, ${t(s.cellSize)}));
let outsideUpper = floor(getPointCloudQuotient3(outsideDisplacement + outsideHalfExtent, ${t(s.cellSize)}));
let outsideBit = select(0u, 256u, any(outsideLower < vec3f(0.0)) || any(outsideUpper > vec3f(${s.dimensions.map(e=>`${e-1}.0`).join(`,`)})));`:`let outsideBit = 0u;`,j=l?n(e,`${this.id}-core-settings`,`float32x3`,a.length):void 0;return j&&v.push(...p(e,{id:`${this.id}-core-settings`,length:a.length,inputs:{cores:a,normals:o,parameters:l},outputs:{coreSettings:j},body:`let core = readCores(index); let normal = safeNormal(readNormals(index));
let valid = all(abs(core) <= vec3f(3.402823e38)) && dot(normal,normal) >= 0.5;
${A}
${w}
writeCoreSettings(index, vec3f(registrationVariance, f32(outsideBit), select(0.0, 1.0, valid)));`})),v.push(...p(e,{id:this.id,length:a.length,inputs:{referenceMoments:T.reference,comparisonMoments:T.comparison,counts:h,...j?{coreSettings:j}:{cores:a,normals:o},...l?{parameters:l}:{}},outputs:{changes:f,roughness:m,status:g},declarations:(C?O:``)+k(this.props.uncertaintyCombination===`quadrature`),body:`${j?`let settings = readCoreSettings(index);`:`let core = readCores(index); let normal = safeNormal(readNormals(index));`}
writeChanges(index,vec3f(0.0)); writeRoughness(index,vec3f(0.0));
if (${j?`settings.z == 0.0`:`!all(abs(core) <= vec3f(3.402823e38)) || dot(normal,normal) < 0.5`}) { writeStatus(index,1u); return; }
${j?`let outsideBit = u32(settings.y);`:A}
let referenceCount = readCounts(index*2u); let comparisonCount = readCounts(index*2u+1u);
if (referenceCount < ${S} || comparisonCount < ${S}) { writeStatus(index,2u | outsideBit); return; }
let referenceMean = readReferenceMoments(index*3u); let comparisonMean = readComparisonMoments(index*3u);
let referenceVarianceValue = max(readReferenceMoments(index*3u+1u) / f32(referenceCount - 1u),0.0);
let comparisonVarianceValue = max(readComparisonMoments(index*3u+1u) / f32(comparisonCount - 1u),0.0);
let referenceSamplingVariance = ${C?`getEpochSamplingVariance(${l?`bitcast<f32>(readParameters(9u))`:t(C.referenceVariance)},readReferenceMoments(index*3u+2u),referenceCount)`:`referenceVarianceValue/f32(referenceCount)`};
let comparisonSamplingVariance = ${C?`getEpochSamplingVariance(${l?`bitcast<f32>(readParameters(10u))`:t(C.comparisonVariance)},readComparisonMoments(index*3u+2u),comparisonCount)`:`comparisonVarianceValue/f32(comparisonCount)`};
${j?`let registrationVariance = settings.x;`:w}
// Reject nonfinite components before rebiasing their exponents.
if (any((bitcast<vec4u>(vec4f(referenceVarianceValue,comparisonVarianceValue,referenceSamplingVariance,comparisonSamplingVariance)) & vec4u(0x7f800000u)) == vec4u(0x7f800000u)) ||
    (bitcast<u32>(registrationVariance) & 0x7f800000u) == 0x7f800000u) {
  writeStatus(index,3u | outsideBit); return;
}
let detection=${l?`bitcast<f32>(readParameters(2u))`:t(this.props.confidenceMultiplier??1.96)}*getChangeUncertainty(referenceSamplingVariance,comparisonSamplingVariance,registrationVariance);
let difference = comparisonMean - referenceMean;
// A finite input can still overflow a published confidence interval.
if (any((bitcast<vec4u>(vec4f(detection,difference,difference-detection,difference+detection)) & vec4u(0x7f800000u)) == vec4u(0x7f800000u))) {
  writeStatus(index,3u | outsideBit); return;
}
writeChanges(index,vec3f(difference,difference-detection,difference+detection));
writeRoughness(index,vec3f(sqrt(referenceVarianceValue),sqrt(comparisonVarianceValue),detection)); writeStatus(index,0u | outsideBit);`})),v}},P=8e3,F=8;function I({random:e,world:t}){let n=w(e,t.width,P),r=new Float32Array(P/F*2);for(let e=0;e<P/F;e++)r.set(n.positions.subarray(e*4*6,e*4*6+2),e*2);return{...n,center:[t.width/2,.5],coreFootprint:r,coreIndex:b(r),focus:{row:-1}}}var L=v({parameters:T,caption:`Vertical change after a simulated slump in the King County lidar sample.`,createInputs:I,build(e,t,n){let r=t,i=new Float32Array(P/2*3),a=new Float32Array(P/2*3),o=new Float32Array(P/F*3),s=new Float32Array(P/F*3);for(let e=0;e<P/2;e++)i.set(r.positions.subarray(e*6,e*6+3),e*3),a.set(r.positions.subarray(e*6+3,e*6+6),e*3);for(let e=0;e<P/F;e++)o.set(i.subarray(e*4*3,e*4*3+3),e*3),s.set([0,0,1],e*3);let c=e.allocate(`comparison`,`float32x3`,P/2),l=e.allocate(`changes`,`float32x3`,P/F),u=e.allocate(`status`,`uint32`,P/F);e.graph.add(new N({reference:e.upload(`reference`,`float32x3`,i).view,comparison:c.view,cores:e.upload(`cores`,`float32x3`,o).view,normals:e.upload(`normals`,`float32x3`,s).view,alignment:`already-aligned`,radius:n.radius,halfDepth:n.halfDepth,output:{changes:l.view,roughness:e.allocate(`roughness`,`float32x3`,P/F).view,counts:e.allocate(`counts`,`uint32`,P/F*2).view,status:u.view}}));let d=new Float32Array(P/F*2);for(let e=0;e<P/F;e++)d.set(o.subarray(e*3,e*3+2),e*2);let f=e.upload(`core-footprint`,`float32x2`,d);return{outputs:{status:u,cores:f,measurementCores:C(e,`supported-cores`,f,u,P/F,{components:2}),change:C(e,`change`,l,u,P/F,{componentStart:0})},update:e=>{let n=Float32Array.from(a,(n,r)=>{if(r%3!=2)return n;let i=a[r-2]-t.center[0],o=a[r-1]-t.center[1];return n-e.change*Math.exp(-(i*i+o*o)/.05)});c.write(n)}}},rebuildOn:[`radius`,`halfDepth`],interaction:{kind:`place`,hint:`move the slump`,rest:({inputs:e})=>[e.center[0]/e.width,1-e.center[1]],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){t.center=[e.x,e.y];let a=y(t.coreIndex,e.x,e.y,t.focus.row);t.focus.row=a;let o=i(n.change),s=i(n.status),{strongest:c,changed:l,supported:u}=S(o,s);return{rerun:!0,glyphs:[{shape:`ring`,at:[e.x,e.y],radius:Math.sqrt(.05*Math.LN2),dashed:!0},...a>=0?[{shape:`ring`,at:[t.coreFootprint[a*2],t.coreFootprint[a*2+1]],radius:r.radius}]:[]],readout:`${x(a>=0?s?.[a]:void 0)} · slump at (${e.x.toFixed(1)}, ${e.y.toFixed(1)}) · max ${c===void 0?`unavailable`:c.toFixed(2)} · ${l} of ${u} supported cores changed`}}},draw:({outputs:e,theme:t})=>[{layer:`dots`,context:!0,positions:e.cores,radius:5.5,color:[...t.muted,.7]},{layer:`dots`,positions:e.measurementCores,values:e.change,ramp:`diverging`,range:[-.05,.05],radius:8}]});export{L as default};