import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{a as n,i as r,n as i,r as a,t as o}from"./raster-time-series-chunks-b-DvRSwvFB.js";import{T as s,_ as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{f as u,u as d}from"./gpu-raster-streaming-accumulator-BVYYsgHi.js";import{t as f}from"./scaled-quotient-wgsl-UDyhQag6.js";import{t as p}from"./raster-kernel-utils-DFXVd3el.js";import{a as m,i as h,n as g,o as _,r as v,t as y}from"./gpu-raster-standardized-index-calibration-DCyd1Ypq.js";import{n as b}from"./define-run-CmSjKmXo.js";import{a as x,c as S}from"./pointer-overlay-BrluZLp7.js";import{Ms as C}from"./entry-preview-BpX85BBF.js";import{a as w,n as T,o as E,r as D,t as O}from"./climate-stack-ByVrkSzi.js";import{a as k,i as A,n as j,t as M}from"./panel-lHgDcAzn.js";var N=`
fn getNormalQuantileValue(probability: f32) -> f32 {
  if (probability <= 0.0) { return -1.0 / 0.000000000000001; }
  if (probability >= 1.0) { return 1.0 / 0.000000000000001; }
  let centered = probability - 0.5;
  if (abs(centered) <= 0.425) {
    let radius = 0.180625 - centered * centered;
    return centered * (((((((radius * 2509.0809287301226727 + 33430.575583588128105) * radius + 67265.770927008700853) * radius + 45921.953931549871457) * radius + 13731.693765509461125) * radius + 1971.5909503065514427) * radius + 133.14166789178437745) * radius + 3.387132872796366608)
      / (((((((radius * 5226.495278852854561 + 28729.085735721942674) * radius + 39307.89580009271061) * radius + 21213.794301586595867) * radius + 5394.1960214247511077) * radius + 687.1870074920579083) * radius + 42.313330701600911252) * radius + 1.0);
  }
  let tail = select(1.0 - probability, probability, centered < 0.0);
  var radius = sqrt(-log(tail));
  var value: f32;
  if (radius <= 5.0) {
    radius -= 1.6;
    value = (((((((radius * 7.7454501427834140764e-4 + 0.0227238449892691845833) * radius + 0.24178072517745061177) * radius + 1.27045825245236838258) * radius + 3.64784832476320460504) * radius + 5.7694972214606914055) * radius + 4.6303378461565452959) * radius + 1.42343711074968357734)
      / (((((((radius * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * radius + 0.0151986665636164571966) * radius + 0.14810397642748007459) * radius + 0.68976733498510000455) * radius + 1.6763848301838038494) * radius + 2.05319162663775882187) * radius + 1.0);
  } else {
    radius -= 5.0;
    value = (((((((radius * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * radius + 0.0012426609473880784386) * radius + 0.026532189526576123093) * radius + 0.29656057182850489123) * radius + 1.7848265399172913358) * radius + 5.4637849111641143699) * radius + 6.6579046435011037772)
      / (((((((radius * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * radius + 1.8463183175100546818e-5) * radius + 7.868691311456132591e-4) * radius + 0.0148753612908506148525) * radius + 0.13692988092273580531) * radius + 0.59983220655588793769) * radius + 1.0);
  }
  return select(value, -value, centered < 0.0);
}
`,P=2**24,F=8.21;function I(e,t,n=new Float32Array(2)){let r=`getGPURasterStandardizedIndexParameterValues`;u(r,n,2);let i=e.activeSliceCount??t;return d(r,t,i,P),l(r,`location`,e.location??0),n.set([i,e.location??0]),n}var L=class{id;props;chunkPlan;estimatedCommandNodeCount;slotCount;constructor(r){let a=v(r.id??`raster-standardized-index`,r);this.props={...r,zeroAtom:a,output:{...r.output}};let o=r.id??`raster-standardized-index`;this.id=o,s(o,r,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},slotIndices:{required:!1,viewType:`data`,formats:[`uint32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},fit:{required:!0,viewType:`either`,formats:[`float32`]},"output.index":{required:!0,viewType:`either`,formats:[`float32`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]}});let l=r.slotCount??1;this.slotCount=l,c(o,`cellCount`,r.cellCount),c(o,`chunkSliceCount`,r.chunkSliceCount,1,P),c(o,`slotCount`,l,1,366),e(o,`distribution`,r.distribution,[`gamma`,`fisk`]);let u=r.cellCount*r.chunkSliceCount;c(o,`cellCount times chunkSliceCount`,u),t(o,r.values.length>=u&&(!r.mask||r.mask.length>=u)&&r.output.index.length>=u&&r.output.status.length>=u,`values, mask, output.index and output.status must hold cellCount times chunkSliceCount entries`),t(o,r.fit.length>=r.cellCount*l*3,`fit must hold three entries per slot`),t(o,l===1||!!r.slotIndices&&r.slotIndices.length>=r.chunkSliceCount,`slotIndices must hold one entry per chunk slice when slotCount exceeds 1`),t(o,r.parameters.length>=2,`parameters must hold 2 entries`),this.chunkPlan=i(this.id,r.cellCount,{values:{view:r.values,entriesPerCell:r.chunkSliceCount},mask:{view:r.mask,entriesPerCell:r.chunkSliceCount},fit:{view:r.fit,entriesPerCell:(r.slotCount??1)*3},"output.index":{view:r.output.index,entriesPerCell:r.chunkSliceCount},"output.status":{view:r.output.status,entriesPerCell:r.chunkSliceCount}}),this.estimatedCommandNodeCount=this.chunkPlan.estimatedCommandNodeCount,n(this.id,this.getInputs(),this.getOutputs(),this.chunkPlan)}getInputs(){let{values:e,mask:t,slotIndices:n,fit:r,parameters:i}=this.props;return[e,r,i,...t?[t]:[],...(this.props.slotCount??1)>1&&n?[n]:[]]}getOutputs(){return[this.props.output.index,this.props.output.status]}getCommandNodes(e){let{props:t,id:n,slotCount:i}=this,{chunkSliceCount:s,values:c,mask:l,slotIndices:u,fit:d,parameters:g,output:v}=t,y=t.zeroAtom??!1;r(n,e,this.getInputs(),this.getOutputs());let b=t.distribution===`gamma`?`getConvergedRegularizedGammaTails(fitShape, getRasterClimateShiftedRatio(value, parameters[parametersOffset + 1u], fitScale))`:`getFiskTails(fitShape, getRasterClimateShiftedRatio(value, parameters[parametersOffset + 1u], fitScale))`;return o(e,this.chunkPlan,{id:n,operation:`GPURasterStandardizedIndex`,invocationCount:t.cellCount*s,workgroupSize:64,bindings:[a(`values`,c),a(`fit`,d),a(`parameters`,g),...l?[a(`mask`,l)]:[],...i>1&&u?[a(`slotIndices`,u)]:[],a(`indexOut`,v.index,!0),a(`statusOut`,v.status,!0)],declarations:`${p}
${f}
${h}
${y?m:``}
${t.distribution===`gamma`?_:``}
${N}
fn getFiskTails(shape: f32, ratio: f32) -> vec2<f32> {
  if (!(ratio > 0.0)) { return vec2<f32>(0.0, 1.0); }
  let logistic = shape * log(ratio);
  return vec2<f32>(1.0 / (1.0 + exp(-logistic)), 1.0 / (1.0 + exp(logistic)));
}`,body:`let cell = index / ${s}u;
let slice = index % ${s}u;
let source = cell * ${s}u + slice;
var result = missing();
var code = 1u;
let activeSliceCount = u32(clamp(parameters[parametersOffset], 0.0, ${s}.0));
let value = values[valuesOffset + source];
if (slice < activeSliceCount && finite(value) ${l?`&& mask[maskOffset + source] != 0u`:``}) {
  let slot = ${i>1?`slotIndices[slotIndicesOffset + slice]`:`0u`};
  code = 2u;
  if (slot < ${i}u) {
    let entry = cell * ${i}u + slot;
    let fitShape = fit[fitOffset + 3u * entry];
    let fitScale = fit[fitOffset + 3u * entry + 1u];
    let zeroProbability = fit[fitOffset + 3u * entry + 2u];
    if (finite(fitShape) && finite(fitScale) && fitShape > 0.0 && fitScale > 0.0 ${y?`&& finite(zeroProbability) && zeroProbability >= 0.0 && zeroProbability <= 1.0`:``}) {
      code = 3u;
      let tails = ${b};
      if (finite(tails.x) && finite(tails.y)) {
        code = 0u;
        var lowerTail = tails.x;
        var upperTail = tails.y;
        ${y?`lowerTail = (1.0 - zeroProbability) * tails.x + select(0.0, zeroProbability, !isRasterClimateOriginalNegative(value));
        upperTail = (1.0 - zeroProbability) * tails.y + select(0.0, zeroProbability, isRasterClimateOriginalNegative(value));`:``}
        result = select(getNormalQuantileValue(lowerTail), -getNormalQuantileValue(upperTail), upperTail < lowerTail);
        result = clamp(result, -${F}, ${F});
      }
    }
  }
}
indexOut[indexOutOffset + index] = result;
statusOut[statusOutOffset + index] = code;`})}},R=150,z=300,B=60,V=12,H=[`gamma`,`fisk`],U=[.03,.03,.97,.22],W=[.06,.06,.94,.2],G=[-3,3],K=b({parameters:C,rebuildOn:[`distribution`],buildCache:2,caption:`Synthetic 30-year rainfall, Helene-interpolated wetness, in; standard deviations out.`,createInputs:({random:e,world:t})=>({...D(e,t),panel:M(t,[U])}),build(e,t,n){let{cellCount:r}=t,i=r*V,a=H[Math.round(n.distribution)],o=e.allocate(`state-counts`,`uint32`,i*3),s=e.allocate(`state-moments`,`uint32`,i*9),c=e.allocate(`fit`,`float32`,i*3);for(let n of[0,1])e.graph.add(new y({id:`calibration-${n}`,cellCount:r,chunkSliceCount:R,slotCount:V,distribution:a,values:e.upload(`values-${n}`,`float32`,w(t,n*R,R)).view,slotIndices:e.upload(`slots-${n}`,`uint32`,E(n*R,R)).view,parameters:e.upload(`calibration-parameters-${n}`,`float32`,g({reset:n===0,maximumValueMagnitude:O},R)).view,state:{counts:o.view,moments:s.view},fit:c.view}));let l=e.allocate(`index`,`float32`,r*B),u=e.allocate(`status`,`uint32`,r*B);return e.graph.add(new L({cellCount:r,chunkSliceCount:B,slotCount:V,distribution:a,values:e.upload(`evaluated`,`float32`,w(t,z,B)).view,slotIndices:e.upload(`evaluated-slots`,`uint32`,E(z,B)).view,fit:c.view,parameters:e.upload(`index-parameters`,`float32`,I({},B)).view,output:{index:l.view,status:u.view}})),{outputs:{index:l,panel:k(e,t.panel)},update:()=>void 0}},async afterRun({inputs:e,outputs:t,values:n,upload:r}){let i=await t.index.buffer.readAsync(),a=new Float32Array(i.buffer,i.byteOffset,e.cellCount*B),o=Math.round(n.month);return{shown:r(`shown`,`float32`,Float32Array.from({length:e.cellCount},(e,t)=>a[t*B+o])),strip:r(`strip`,`float32`,q(a,e.cellCount))}},interaction:x(C,{kind:`time`,hint:`scrub the month`,x:`month`,decorate:(e,t,{inputs:n,outputs:r,peek:i,world:a})=>{let o=Math.round(e.month),s=i(r.index),c=``;if(s){let e=q(s,n.cellCount),t=0;for(let e=0;e<n.cellCount;e++)s[e*B+o]<-1.5&&t++;c=` · area mean ${S(e[o],2)} · ${S(100*t/n.cellCount,0)}% below -1.5`}let l=a.width*(W[0]+(o+.5)/B*(W[2]-W[0]));return{glyphs:[{shape:`line`,from:[l,a.height*W[1]],to:[l,a.height*W[3]],dashed:!1}],readout:`${T[(z+o)%12]} of year ${Math.floor((z+o)/12)+1}${c}`}}}),draw:({inputs:e,outputs:t,extra:n,theme:r})=>[{layer:`raster`,values:n.shown,columns:e.columns,rows:e.rows,ramp:`diverging`,range:[-3,3]},...j(t.panel,r),{layer:`chart`,kind:`bars`,values:n.strip,range:G,rectangle:W,color:A(r.categories[0])}]});function q(e,t){let n=new Float32Array(B);for(let r=0;r<B;r++){let i=0,a=0;for(let n=0;n<t;n++){let t=e[n*B+r];Number.isFinite(t)&&(i+=t,a++)}n[r]=a?i/a:0}return n}export{K as default};