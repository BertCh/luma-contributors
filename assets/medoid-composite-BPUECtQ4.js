import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,r as i,t as a}from"./raster-time-series-chunks-b-DvRSwvFB.js";import{T as o,_ as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as c}from"./raster-kernel-utils-DFXVd3el.js";import{n as l}from"./define-run-CmSjKmXo.js";import{c as u}from"./pointer-overlay-BrluZLp7.js";import{i as d}from"./panel-lHgDcAzn.js";import{a as f,i as p,o as m,r as h}from"./positioned-panel-C395wNHZ.js";import{Fs as g}from"./entry-preview-BpX85BBF.js";import{a as _,i as v,r as y}from"./gestures-1xRYRQUE.js";import{a as b,i as x,n as S,o as C,r as w,t as T}from"./hazy-scenes-CZK7B-gW.js";var E=class{id;props;chunkPlan;estimatedCommandNodeCount;constructor(n){this.props=n;let i=n.id??`raster-medoid-composite`;this.id=i,o(i,n,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},"output.composite":{required:!0,viewType:`either`,formats:[`float32`]},"output.sliceIndex":{required:!0,viewType:`either`,formats:[`uint32`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]}}),n={...n,output:{...n.output}},this.props=n,s(i,`cellCount`,n.cellCount),s(i,`sliceCount`,n.sliceCount,1,64),s(i,`bandCount`,n.bandCount,1,16);let a=n.cellCount*n.sliceCount;s(i,`cellCount times sliceCount`,a),e(i,n.values.length>=a*n.bandCount&&(!n.mask||n.mask.length>=a),`values must hold cellCount times sliceCount times bandCount entries and mask cellCount times sliceCount`),e(i,n.output.composite.length>=n.cellCount*n.bandCount&&n.output.sliceIndex.length>=n.cellCount&&n.output.status.length>=n.cellCount,`output.composite must hold cellCount times bandCount entries; sliceIndex and status one per cell`),this.chunkPlan=r(this.id,n.cellCount,{values:{view:n.values,entriesPerCell:n.sliceCount*n.bandCount},mask:{view:n.mask,entriesPerCell:n.sliceCount},"output.composite":{view:n.output.composite,entriesPerCell:n.bandCount},"output.sliceIndex":{view:n.output.sliceIndex,entriesPerCell:1},"output.status":{view:n.output.status,entriesPerCell:1}}),this.estimatedCommandNodeCount=this.chunkPlan.estimatedCommandNodeCount,t(this.id,this.getInputs(),this.getOutputs(),this.chunkPlan)}getInputs(){return[this.props.values,...this.props.mask?[this.props.mask]:[]]}getOutputs(){let{composite:e,sliceIndex:t,status:n}=this.props.output;return[e,t,n]}getCommandNodes(e){let{props:t,id:r}=this,{sliceCount:o,bandCount:s,values:l,mask:u,output:d}=t;return n(r,e,this.getInputs(),this.getOutputs()),a(e,this.chunkPlan,{id:r,operation:`GPURasterMedoidComposite`,invocationCount:t.cellCount,workgroupSize:64,bindings:[i(`values`,l),...u?[i(`mask`,u)]:[],i(`composite`,d.composite,!0),i(`sliceIndex`,d.sliceIndex,!0),i(`status`,d.status,!0)],declarations:`${c}
fn isObservationValid(cell: u32, slice: u32) -> bool {
  let source = cell * ${o}u + slice;
  ${u?`if (mask[maskOffset + source] == 0u) { return false; }`:``}
  for (var band = 0u; band < ${s}u; band++) {
    if (!finite(values[valuesOffset + source * ${s}u + band])) { return false; }
  }
  return true;
}`,body:`var validMask = array<u32, 2>(0u, 0u);
for (var slice = 0u; slice < ${o}u; slice++) {
  if (isObservationValid(index, slice)) { validMask[slice / 32u] |= 1u << (slice % 32u); }
}
var bestSlice = 0xffffffffu;
var validCount = 0u;
var firstSlice = 0u;
for (var slice = 0u; slice < ${o}u; slice++) {
  if (((validMask[slice / 32u] >> (slice % 32u)) & 1u) == 0u) { continue; }
  if (validCount == 0u) { firstSlice = slice; }
  validCount++;
}
var varyingBands: array<u32, ${s}>;
var varyingBandCount = 0u;
var scalarBand = 0u;
var magnitudeBits = 0u;
if (validCount > 0u) {
  for (var band = 0u; band < ${s}u; band++) {
    let firstValue = values[valuesOffset + (index * ${o}u + firstSlice) * ${s}u + band];
    for (var slice = 0u; slice < ${o}u; slice++) {
      if (((validMask[slice / 32u] >> (slice % 32u)) & 1u) == 0u) { continue; }
      let value = values[valuesOffset + (index * ${o}u + slice) * ${s}u + band];
      if (value != firstValue) { varyingBands[band] = 1u; }
      // Infinity from subtracting opposite extreme finite values has exponent 255, which
      // requests one extra scale bit. No infinity literal or reciprocal is needed.
      magnitudeBits = max(magnitudeBits, bitcast<u32>(value - firstValue) & 0x7fffffffu);
    }
    if (varyingBands[band] != 0u) { varyingBandCount++; scalarBand = band; }
  }
}
if (varyingBandCount <= 1u) {
  // Constant coordinates contribute zero distance. Use scalar ranks even in a multiband stack.
  for (var candidate = 0u; candidate < ${o}u; candidate++) {
    if (((validMask[candidate / 32u] >> (candidate % 32u)) & 1u) == 0u) { continue; }
    let value = values[valuesOffset + (index * ${o}u + candidate) * ${s}u + scalarBand];
    var below = 0u;
    var above = 0u;
    for (var other = 0u; other < ${o}u; other++) {
      if (((validMask[other / 32u] >> (other % 32u)) & 1u) == 0u) { continue; }
      let otherValue = values[valuesOffset + (index * ${o}u + other) * ${s}u + scalarBand];
      below += select(0u, 1u, otherValue < value);
      above += select(0u, 1u, otherValue > value);
    }
    if (below <= validCount / 2u && above <= validCount / 2u) { bestSlice = candidate; break; }
  }
} else {
  // Choose a common scale from differences, independent of absolute or constant-band offsets.
  let scaleExponent = 127 - i32((magnitudeBits >> 23u) & 255u);
  let firstExponent = clamp(scaleExponent, -126, 126);
  let firstScale = bitcast<f32>(u32(firstExponent + 127) << 23u);
  let secondScale = bitcast<f32>(u32(scaleExponent - firstExponent + 127) << 23u);
  var bestSum = 0.0;
  for (var candidate = 0u; candidate < ${o}u; candidate++) {
    if (((validMask[candidate / 32u] >> (candidate % 32u)) & 1u) == 0u) { continue; }
    var sum = 0.0;
    for (var other = 0u; other < ${o}u; other++) {
      if (other == candidate || ((validMask[other / 32u] >> (other % 32u)) & 1u) == 0u) { continue; }
      var squared = 0.0;
      for (var band = 0u; band < ${s}u; band++) {
        if (varyingBands[band] == 0u) { continue; }
        let firstValue = values[valuesOffset + (index * ${o}u + candidate) * ${s}u + band];
        let secondValue = values[valuesOffset + (index * ${o}u + other) * ${s}u + band];
        var difference = firstValue - secondValue;
        if (finite(difference)) { difference = (difference * firstScale) * secondScale; }
        else { difference = (firstValue * firstScale) * secondScale - (secondValue * firstScale) * secondScale; }
        squared += difference * difference;
      }
      sum += sqrt(squared);
    }
    if (bestSlice == 0xffffffffu || sum < bestSum) { bestSlice = candidate; bestSum = sum; }
  }
}
sliceIndex[sliceIndexOffset + index] = bestSlice;
status[statusOffset + index] = select(0u, 1u, bestSlice == 0xffffffffu);
for (var band = 0u; band < ${s}u; band++) {
  var component = missing();
  if (bestSlice != 0xffffffffu) { component = values[valuesOffset + (index * ${o}u + bestSlice) * ${s}u + band]; }
  composite[compositeOffset + index * ${s}u + band] = component;
}`})}},D=4294967295,O=[0,.55],k={parameters:g,rebuildOn:[`sliceCount`],caption:`Eight synthetic scenes from one July image in; one real observation per cell out.`,createInputs:async({random:e,aspect:t,world:n})=>({world:n,scenes:await w(e,t,20),composed:null}),build(e,t,n){let{cellCount:r}=t.scenes,i=Math.round(n.sliceCount),a=e.allocate(`values`,`float32`,r*i*T),o=e.allocate(`validity`,`uint32`,r*i),s=e.allocate(`composite`,`float32`,r*T),c=e.allocate(`slice-index`,`uint32`,r),l=e.allocate(`status`,`uint32`,r);e.graph.add(new E({cellCount:r,sliceCount:i,bandCount:T,values:a.view,mask:o.view,output:{composite:s.view,sliceIndex:c.view,status:l.view}}));let u=i*T,d=Float32Array.from({length:u},(e,t)=>t%T);return{outputs:{backing:m(e,t.world,[h]),composite:s,sliceIndex:c,bandX:e.upload(`band-x`,`float32`,d),validY:e.allocate(`valid-y`,`float32`,u),flaggedY:e.allocate(`flagged-y`,`float32`,u),meanLine:e.allocate(`mean-line`,`float32`,T),medoidLine:e.allocate(`medoid-line`,`float32`,T)},update:e=>{let n=S(t.scenes,i,e.haze);t.composed=n,a.write(n.values),o.write(n.validity)}}},async afterRun({inputs:e,outputs:t,upload:n}){let r=await t.composite.buffer.readAsync(),i=new Float32Array(r.buffer,r.byteOffset,e.scenes.cellCount*T);return{nearInfrared:n(`near-infrared`,`float32`,Float32Array.from({length:e.scenes.cellCount},(e,t)=>i[t*T+3]))}},interaction:{kind:`probe`,hint:`probe a cell`,rest:({inputs:e,world:t,toUnit:n})=>{let{column:r,row:i}=x(e.scenes,8);return n(_(e.scenes,t,r,i))},resolve:(e,{inputs:t,outputs:n,values:r,world:i,peek:a})=>{let{scenes:o,composed:s}=t,c={columns:o.columns,rows:o.rows},{column:l,row:d,index:p}=y(c,i,e);if(!s)return{};let m=Math.round(r.sliceCount),g=b(s,p,m);n.validY.write(g.accepted),n.flaggedY.write(g.all),n.meanLine.write(C(s,p,m));let _=a(n.composite),x=a(n.sliceIndex);_&&n.medoidLine.write(_.slice(p*T,(p+1)*T));let S=0;for(let e=0;e<m;e++)S+=s.validity[p*m+e];let w=x?x[p]:D,[E,O,k,A]=f(h,i);return{spotlight:null,glyphs:[v(c,i,l,d),{shape:`box`,minimum:[E,O],maximum:[k,A]}],readout:w===D?`no valid observation (${u(S,0)} of ${m})`:`medoid: scene ${w} | ${u(S,0)} of ${m} valid`}}},draw:({inputs:e,outputs:t,extra:n,theme:r})=>[{layer:`raster`,values:n.nearInfrared,columns:e.scenes.columns,rows:e.scenes.rows,ramp:`sequential`,range:[0,.3]},...p(t.backing,r),{layer:`chart`,kind:`scatter`,values:t.flaggedY,xValues:t.bandX,xRange:[-.5,T-.5],range:O,panel:h,radius:3.5,color:[1,.72,.2,.95]},{layer:`chart`,kind:`scatter`,values:t.validY,xValues:t.bandX,xRange:[-.5,T-.5],range:O,panel:h,radius:3.5,color:d(r.ink,.8)},{layer:`chart`,kind:`line`,values:t.meanLine,range:O,panel:h,color:d(r.muted,1)},{layer:`chart`,kind:`line`,values:t.medoidLine,range:O,panel:h,color:d(r.categories[0],1)}]},A=l(k);export{A as default,k as medoidCompositeSpec};