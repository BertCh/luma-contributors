import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,y as n}from"./construction-snapshot-DoJVhTks.js";import{a as r,i,n as a,t as o}from"./raster-time-series-chunks-iSY6cphH.js";import{T as s,_ as c,u as l,v as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,t as p}from"./raster-kernel-utils-DFXVd3el.js";import{n as m}from"./define-run-CmSjKmXo.js";import{c as h}from"./pointer-overlay-BrluZLp7.js";import{a as g,i as _,n as v,r as y,t as b}from"./panel-lHgDcAzn.js";import{Is as x}from"./entry-preview-BpX85BBF.js";import{a as S,i as C,r as w}from"./gestures-1xRYRQUE.js";import{a as T,i as E,n as D,o as O,r as k,t as A}from"./hazy-scenes-CZK7B-gW.js";function j(e){let{id:t=`getGPURasterGeometricMedianCompositeOutputLayout`,cellCount:n,bandCount:r}=e;c(t,`cellCount`,n),c(t,`bandCount`,r);let i=n*r;return c(t,`cellCount times bandCount`,i),{composite:{format:`float32`,length:i},status:{format:`uint32`,length:n},...e.lastStep?{lastStep:{format:`float32`,length:n}}:{}}}function M(t={},n=new Float32Array(1)){e(`getGPURasterGeometricMedianCompositeParameterValues`,n.length>=1,`target must hold at least 1 float32 words; received ${n.length}`);let r=t.distanceEpsilon??1e-5;return d(`getGPURasterGeometricMedianCompositeParameterValues`,`distanceEpsilon`,r,Number.MIN_VALUE,1/0),n[0]=r,n}var N=class{id;estimatedCommandNodeCount;props;chunkProps;constructor(i){let o=t(i,[`id`,`cellCount`,`sliceCount`,`bandCount`,`iterationCount`,`values`,`mask`,`parameters`,`output`]),d=Object.freeze({...o,output:o.output&&t(o.output,[`composite`,`status`,`lastStep`])});this.props=d;let f=d.id??`raster-geometric-median-composite`;this.id=f,s(f,d,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},"output.composite":{required:!0,viewType:`either`,formats:[`float32`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]},"output.lastStep":{required:!1,viewType:`either`,formats:[`float32`]}}),c(f,`cellCount`,d.cellCount),c(f,`sliceCount`,d.sliceCount,1,256),c(f,`bandCount`,d.bandCount,1,16),c(f,`iterationCount`,d.iterationCount,1,64);let p=d.cellCount*d.sliceCount;c(f,`cellCount times sliceCount`,p),e(f,d.values.length>=p*d.bandCount&&(!d.mask||d.mask.length>=p),`values must hold cellCount times sliceCount times bandCount entries and mask cellCount times sliceCount`);let m=j({id:f,cellCount:d.cellCount,bandCount:d.bandCount,lastStep:d.output.lastStep!==void 0});for(let[t,r]of Object.entries(m)){let i=d.output[t];e(f,i.length>=r.length,`output.${t} must hold at least ${r.length} entries`);for(let e of l(i))n(e,[r.format],`${f} output.${t}`)}e(f,d.parameters.length>=1,`parameters must hold 1 entries`),this.chunkProps=a(f,d,{values:d.sliceCount*d.bandCount,mask:d.sliceCount,"output.composite":d.bandCount,"output.status":1,"output.lastStep":1}),this.estimatedCommandNodeCount=this.chunkProps.length*1,u(f,this.estimatedCommandNodeCount),r(f,this.getInputs(),this.getOutputs())}getInputs(){let{values:e,mask:t,parameters:n}=this.props;return[e,n,...t?[t]:[]]}getOutputs(){let{composite:e,status:t,lastStep:n}=this.props.output;return[e,t,...n?[n]:[]]}getCommandNodes(e){return i(e,this.id,[...this.getInputs(),...this.getOutputs()]),this.chunkProps.flatMap((t,n)=>this.getChunkCommandNodes(e,{...t,id:`${this.id}-chunk-${n}`}))}getChunkCommandNodes(e,t){let n=t.id,{sliceCount:r,bandCount:i,iterationCount:a,values:s,mask:c,parameters:l,output:u}=t;return[o(e,{id:n,operation:`GPURasterGeometricMedianComposite`,invocationCount:t.cellCount,workgroupSize:64,bindings:[f(`values`,s),f(`parameters`,l),...c?[f(`mask`,c)]:[],f(`composite`,u.composite,!0),f(`status`,u.status,!0),...u.lastStep?[f(`lastStep`,u.lastStep,!0)]:[]],declarations:`${p}
fn isObservationValid(cell: u32, slice: u32) -> bool {
  let source = cell * ${r}u + slice;
  ${c?`if (mask[maskOffset + source] == 0u) { return false; }`:``}
  for (var band = 0u; band < ${i}u; band++) {
    if (!finite(values[valuesOffset + source * ${i}u + band])) { return false; }
  }
  return true;
}
fn differenceNorm(differences: array<f32, ${i}>, maximum: f32) -> f32 {
  // Up to 16 bands. These bounds keep the direct squared norm normal and finite.
  if (maximum >= 0x1p-63 && maximum <= 0x1p60) {
    var squared = 0.0;
    for (var band = 0u; band < ${i}u; band++) {
      squared += differences[band] * differences[band];
    }
    return sqrt(squared);
  }
  let scale = select(0x1p-90, 0x1p90, maximum < 1.0);
  var scaledSquares = 0.0;
  for (var band = 0u; band < ${i}u; band++) {
    let scaled = differences[band] * scale;
    scaledSquares += scaled * scaled;
  }
  return sqrt(scaledSquares) / scale;
}`,body:`let distanceEpsilon = parameters[parametersOffset];
var estimate: array<f32, ${i}>;
var seedExponents: array<i32, ${i}>;
var numerator: array<f32, ${i}>;
var validCount = 0u;
var firstSlice = 0u;
for (var slice = 0u; slice < ${r}u; slice++) {
  if (!isObservationValid(index, slice)) { continue; }
  if (validCount == 0u) { firstSlice = slice; }
  validCount++;
  for (var band = 0u; band < ${i}u; band++) {
    let value = values[valuesOffset + (index * ${r}u + slice) * ${i}u + band];
    let origin = values[valuesOffset + (index * ${r}u + firstSlice) * ${i}u + band];
    // Even 256 differences of observations bounded by 2^118 sum to at most 2^127.
    // On larger inputs keep the centered seed sum in a runtime-scaled coordinate system.
    if (abs(value) > 0x1p118) {
      let exponent = frexp(abs(value)).exp;
      if (exponent > seedExponents[band]) {
        estimate[band] = ldexp(estimate[band], seedExponents[band] - exponent);
        seedExponents[band] = exponent;
      }
    }
    let exponent = seedExponents[band];
    if (exponent == 0i) {
      estimate[band] += value - origin;
    } else {
      estimate[band] += ldexp(value, -exponent) - ldexp(origin, -exponent);
    }
  }
}
var step = 0.0;
if (validCount > 0u) {
  for (var band = 0u; band < ${i}u; band++) {
    let origin = values[valuesOffset + (index * ${r}u + firstSlice) * ${i}u + band];
    let exponent = seedExponents[band];
    if (exponent == 0i) {
      estimate[band] = origin + estimate[band] / f32(validCount);
    } else {
      let scaledMean = ldexp(origin, -exponent) + estimate[band] / f32(validCount);
      estimate[band] = ldexp(scaledMean, exponent);
    }
  }
  for (var iteration = 0u; validCount > 1u && iteration < ${a}u; iteration++) {
    var weightSum = 0.0;
    var weightScale = 1.0;
    for (var band = 0u; band < ${i}u; band++) { numerator[band] = 0.0; }
    for (var slice = 0u; slice < ${r}u; slice++) {
      if (!isObservationValid(index, slice)) { continue; }
      let base = (index * ${r}u + slice) * ${i}u;
      var differences: array<f32, ${i}>;
      var maximumDifference = 0.0;
      for (var band = 0u; band < ${i}u; band++) {
        let difference = values[valuesOffset + base + band] - estimate[band];
        differences[band] = difference;
        maximumDifference = max(maximumDifference, abs(difference));
      }
      let norm = differenceNorm(differences, maximumDifference);
      let distance = max(norm, distanceEpsilon);
      // Even when every reciprocal fits, their sum can overflow. Scale the running
      // accumulators before adding the first weight that could violate this bound.
      if (weightScale == 1.0 && distance < f32(validCount) * 0x1p-126) {
        weightScale = 0x1p-32;
        weightSum *= weightScale;
        for (var band = 0u; band < ${i}u; band++) { numerator[band] *= weightScale; }
      }
      if (weightScale == 1.0) {
        let weight = 1.0 / distance;
        weightSum += weight;
        for (var band = 0u; band < ${i}u; band++) { numerator[band] += weight * differences[band]; }
      } else {
        // Move the divisor into range for division. Form each direction component
        // before applying the common weight scale so a tiny weight can still move a large value.
        let distanceScale = select(0x1p-32, 0x1p32, distance < 1.0);
        var scaledDistance = distance * distanceScale;
        // Recover a subnormal denominator from its bits before float operations can flush it.
        let distanceBits = max(bitcast<u32>(norm), bitcast<u32>(distanceEpsilon));
        if (distanceBits < 0x00800000u) {
          scaledDistance = f32(distanceBits) * 0x1p-117;
        }
        weightSum += (weightScale * distanceScale) / scaledDistance;
        for (var band = 0u; band < ${i}u; band++) {
          numerator[band] += ((differences[band] * distanceScale) / scaledDistance) * weightScale;
        }
      }
    }
    ${u.lastStep?`var displacement: array<f32, ${i}>;
    var maximumDisplacement = 0.0;`:``}
    for (var band = 0u; band < ${i}u; band++) {
      let next = estimate[band] + numerator[band] / weightSum;
      ${u.lastStep?`let difference = next - estimate[band];
      displacement[band] = difference;
      maximumDisplacement = max(maximumDisplacement, abs(difference));`:``}
      estimate[band] = next;
    }
    ${u.lastStep?`step = differenceNorm(displacement, maximumDisplacement);`:``}
  }
}
status[statusOffset + index] = select(0u, 1u, validCount == 0u);
${u.lastStep?`lastStep[lastStepOffset + index] = select(step, missing(), validCount == 0u);`:``}
for (var band = 0u; band < ${i}u; band++) {
  composite[compositeOffset + index * ${i}u + band] = select(estimate[band], missing(), validCount == 0u);
}`})]}},P=[1,2,4,8,16,32],F=[1e-5,.001,.01,.05,.2,.5],I=2,L=3,R=[.03,.06,.4,.5],z=[0,.35],B=[.05,.35],V=m({parameters:x,rebuildOn:[`iterationCount`],buildCache:6,caption:`Eight synthetic scenes from one July image in; the geometric median per cell out.`,createInputs:async({random:e,aspect:t,world:n})=>({panel:b(n,[y(R)]),scenes:await k(e,t,20),composed:null}),build(e,t,n){let{cellCount:r}=t.scenes,i=e.allocate(`values`,`float32`,r*8*A),a=e.allocate(`validity`,`uint32`,r*8),o=e.allocate(`parameters`,`float32`,1),s=e.allocate(`composite`,`float32`,r*A),c=e.allocate(`status`,`uint32`,r),l=e.allocate(`last-step`,`float32`,r);e.graph.add(new N({cellCount:r,sliceCount:8,bandCount:A,iterationCount:P[Math.round(n.iterationCount)],values:i.view,mask:a.view,parameters:o.view,output:{composite:s.view,status:c.view,lastStep:l.view}}));let u=t=>e.allocate(t,`float32`,8);return{outputs:{panel:g(e,t.panel),composite:s,lastStep:l,allRed:u(`all-red`),allNearInfrared:u(`all-near-infrared`),acceptedRed:u(`accepted-red`),acceptedNearInfrared:u(`accepted-near-infrared`),meanRed:e.allocate(`mean-red`,`float32`,1),meanNearInfrared:e.allocate(`mean-near-infrared`,`float32`,1),medianRed:e.allocate(`median-red`,`float32`,1),medianNearInfrared:e.allocate(`median-near-infrared`,`float32`,1)},update:e=>{let n=D(t.scenes,8,e.haze);t.composed=n,i.write(n.values),a.write(n.validity),o.write(M({distanceEpsilon:F[Math.round(e.distanceEpsilon)]}))}}},async afterRun({inputs:e,outputs:t,upload:n}){let r=await t.composite.buffer.readAsync(),{cellCount:i}=e.scenes,a=new Float32Array(r.buffer,r.byteOffset,i*A);return{nearInfrared:n(`near-infrared`,`float32`,Float32Array.from({length:i},(e,t)=>a[t*A+L]))}},interaction:{kind:`probe`,hint:`probe a cell`,rest:({inputs:e,world:t,toUnit:n})=>{let{column:r,row:i}=E(e.scenes,8);return n(S(e.scenes,t,r,i))},resolve:(e,{inputs:t,outputs:n,world:r,peek:i})=>{let{scenes:a,composed:o}=t,s={columns:a.columns,rows:a.rows},{column:c,row:l,index:u}=w(s,r,e);if(!o)return{};let d=T(o,u,8),f=(e,t)=>Float32Array.from({length:8},(n,r)=>e[r*A+t]);n.allRed.write(f(d.all,I)),n.allNearInfrared.write(f(d.all,L)),n.acceptedRed.write(f(d.accepted,I)),n.acceptedNearInfrared.write(f(d.accepted,L));let p=O(o,u,8);n.meanRed.write(Float32Array.of(p[I])),n.meanNearInfrared.write(Float32Array.of(p[L]));let m=i(n.composite),g=i(n.lastStep);m&&(n.medianRed.write(Float32Array.of(m[u*A+I])),n.medianNearInfrared.write(Float32Array.of(m[u*A+L])));let _=m?Math.hypot(m[u*A+I]-p[I],m[u*A+L]-p[L]):NaN;return{spotlight:null,glyphs:[C(s,r,c,l),{shape:`box`,minimum:[r.width*R[0],r.height*R[1]],maximum:[r.width*R[2],r.height*R[3]]}],readout:`median moved (red + NIR) ${h(_,3)} from the mean | last step ${g?h(g[u],4):`-`}`}}},draw:({inputs:e,outputs:t,extra:n,theme:r})=>{let i={layer:`chart`,kind:`scatter`,xRange:z,range:B,rectangle:R};return[{layer:`raster`,values:n.nearInfrared,columns:e.scenes.columns,rows:e.scenes.rows,ramp:`sequential`,range:[0,.3]},...v(t.panel,r),{...i,values:t.allNearInfrared,xValues:t.allRed,radius:4.5,color:[1,.72,.2,.95]},{...i,values:t.acceptedNearInfrared,xValues:t.acceptedRed,radius:4.5,color:_(r.ink,.8)},{...i,values:t.meanNearInfrared,xValues:t.meanRed,radius:8,color:_(r.muted,1)},{...i,values:t.medianNearInfrared,xValues:t.medianRed,radius:8,color:_(r.categories[0],1)}]}});export{V as default};