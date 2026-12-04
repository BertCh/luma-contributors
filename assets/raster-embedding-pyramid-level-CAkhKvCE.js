import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n}from"./construction-snapshot-DoJVhTks.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{_ as i,j as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as o,s,t as c}from"./raster-kernel-utils-DFXVd3el.js";import{c as l,l as u,o as d,s as f}from"./raster-embedding-common-D8pfdFa1.js";import{n as p}from"./define-run-CmSjKmXo.js";import{c as m}from"./pointer-overlay-BrluZLp7.js";import{o as h,r as g}from"./embedding-lF-kgM64.js";import{t as _}from"./kernels-CfsKFNuW.js";import{Go as v}from"./entry-preview-BpX85BBF.js";var y=class{id;width;height;horizontalScale;verticalScale;props;constructor(t){let r=Object.freeze({...n(t,[`id`,`sourceWidth`,`sourceHeight`,`dimensions`,`scale`,`vectors`,`quantized`,`aggregation`,`mask`,`output`]),scale:typeof t.scale==`number`?t.scale:Object.freeze([...t.scale]),aggregation:t.aggregation&&n(t.aggregation,[`vectorSums`,`validCount`]),output:n(t.output,[`vectors`,`vectorSums`,`validity`,`validCount`,`meanLength`])});this.props=r;let o=r.id??`raster-embedding-pyramid-level`;this.id=o;let{sourceWidth:c,sourceHeight:d,dimensions:p,output:m}=r;i(o,`sourceWidth`,c),i(o,`sourceHeight`,d);let[h,g]=typeof r.scale==`number`?[r.scale,r.scale]:r.scale;i(o,`horizontal scale`,h,1,16),i(o,`vertical scale`,g,1,16),this.horizontalScale=h,this.verticalScale=g,this.width=Math.ceil(c/h),this.height=Math.ceil(d/g);let _=c*d,v=this.width*this.height;l(o,_,p),e(o,Number(r.vectors!==void 0)+Number(r.quantized!==void 0)+Number(r.aggregation!==void 0)===1,`needs exactly one of vectors, quantized, and aggregation`),r.vectors?u(o,`vectors`,r.vectors,_,p,r.mask):r.aggregation?(u(o,`aggregation.vectorSums`,r.aggregation.vectorSums,_,p,r.mask),a(r.aggregation.validCount,[`uint32`],`${o} aggregation.validCount`),e(o,r.aggregation.validCount.length===_,`aggregation.validCount must hold sourceWidth times sourceHeight entries`)):(f(o,`quantized`,r.quantized,_,p),e(o,!r.mask||r.mask.length===_,`mask must hold sourceWidth times sourceHeight entries`)),u(o,`output.vectors`,m.vectors,v,p),m.vectorSums&&u(o,`output.vectorSums`,m.vectorSums,v,p),e(o,(!m.validity||m.validity.length===v)&&(!m.validCount||m.validCount.length===v)&&(!m.meanLength||m.meanLength.length===v),`overview outputs must hold ceil(sourceWidth / scale) times ceil(sourceHeight / scale) entries`);let y=this.getInputs(),b=this.getOutputs();s(o,y,b,[{inputs:y,outputs:b}])}getInputs(){let{vectors:e,quantized:t,aggregation:n,mask:r}=this.props;return[...e?[e]:[],...t?[t]:[],...n?[n.vectorSums,n.validCount]:[],...r?[r]:[]]}getOutputs(){let{vectors:e,vectorSums:t,validity:n,validCount:r,meanLength:i}=this.props.output;return[e,...t?[t]:[],...n?[n]:[],...r?[r]:[],...i?[i]:[]]}getCommandNodes(e){let{id:n,props:i,width:a,height:s,horizontalScale:l,verticalScale:u}=this,{sourceWidth:f,sourceHeight:p,dimensions:m,output:h}=i;t(e,n,{vectors:i.vectors,quantized:i.quantized,"aggregation.vectorSums":i.aggregation?.vectorSums,"aggregation.validCount":i.aggregation?.validCount,mask:i.mask,"output.vectors":h.vectors,"output.vectorSums":h.vectorSums,"output.validity":h.validity,"output.validCount":h.validCount,"output.meanLength":h.meanLength});let g=i.vectors??i.aggregation?.vectorSums??i.quantized,_=i.vectors?`vectors`:i.aggregation?`sourceSums`:`quantized`,v=i.vectors||i.aggregation?`let value = ${_}[${_}Offset + pixel * ${m}u + band];
        if (!finite(value)) { pixelValid = false; }`:`let byte = readEmbeddingByte(pixel * ${m}u + band);
        if (byte == -128) { pixelValid = false; }
        let value = getEmbeddingValue(byte);`;return[r(e,{id:n,operation:`GPURasterEmbeddingPyramidLevel`,variant:`unit-vector-mean`,invocationCount:a*s,workgroupSize:64,bindings:[o(_,g),...i.aggregation?[o(`sourceValidCount`,i.aggregation.validCount)]:[],...i.mask?[o(`mask`,i.mask)]:[],o(`overview`,h.vectors,!0),...h.vectorSums?[o(`vectorSums`,h.vectorSums,!0)]:[],...h.validity?[o(`overviewValidity`,h.validity,!0)]:[],...h.validCount?[o(`validCount`,h.validCount,!0)]:[],...h.meanLength?[o(`meanLength`,h.meanLength,!0)]:[]],declarations:`${c}${i.quantized?d(`quantized`):``}`,body:`let outColumn = index % ${a}u;
let outRow = index / ${a}u;
var total: array<f32, ${m}>;
var validPixels = 0u;
for (var row = outRow * ${u}u; row < min((outRow + 1u) * ${u}u, ${p}u); row++) {
  for (var column = outColumn * ${l}u; column < min((outColumn + 1u) * ${l}u, ${f}u); column++) {
    let pixel = row * ${f}u + column;
    let pixelCount = ${i.aggregation?`sourceValidCount[sourceValidCountOffset + pixel]`:`1u`};
    var pixelValid = ${i.mask?`mask[maskOffset + pixel] != 0u`:`true`};
    var decoded: array<f32, ${m}>;
    for (var band = 0u; band < ${m}u; band++) {
      ${v}
      decoded[band] = value;
    }
    if (pixelValid && pixelCount > 0u) {
      for (var band = 0u; band < ${m}u; band++) { total[band] += decoded[band]; }
      validPixels += pixelCount;
    }
  }
}
var largestComponent = 0.0;
for (var band = 0u; band < ${m}u; band++) {
  ${h.vectorSums?`vectorSums[vectorSumsOffset + index * ${m}u + band] = total[band];`:``}
  largestComponent = max(largestComponent, abs(total[band]));
}
let componentScale = select(1.0, largestComponent, largestComponent > 0.0);
var squaredLength = 0.0;
for (var band = 0u; band < ${m}u; band++) {
  let scaled = total[band] / componentScale;
  squaredLength += scaled * scaled;
}
let scaledLength = sqrt(squaredLength);
let meanLengthValue = largestComponent * (scaledLength / f32(max(validPixels, 1u)));
let isValid = validPixels > 0u && largestComponent > 0.0 && finite(scaledLength);
for (var band = 0u; band < ${m}u; band++) {
  overview[overviewOffset + index * ${m}u + band] = select(missing(), (total[band] / componentScale) / max(scaledLength, 1.0), isValid);
}
${h.validity?`overviewValidity[overviewValidityOffset + index] = select(0u, 1u, isValid);`:``}
${h.validCount?`validCount[validCountOffset + index] = validPixels;`:``}
${h.meanLength?`meanLength[meanLengthOffset + index] = select(missing(), meanLengthValue, validPixels > 0u);`:``}`})]}},b=[1,2,4,8],x=p({parameters:v,rebuildOn:[`scale`],buildCache:5,caption:`Overview pixels average the valid vectors under them, then renormalize; dark marks a mixed footprint. 10% of source pixels are set invalid by default. Six Sentinel-2 bands stand in for a learned embedding.`,createInputs:async({aspect:e,random:t})=>{let n=await g(e,48,8);return{...n,order:Float32Array.from({length:n.pixelCount},()=>t())}},build(e,t,n){let{scale:r,width:i,height:a}=S(t,n),o=i*a,s=e.allocate(`validity`,`uint32`,t.pixelCount),c=e.allocate(`overview-vectors`,`float32`,o*6),l=e.allocate(`valid-count`,`uint32`,o),u=e.allocate(`mean-length`,`float32`,o);e.graph.add(new y({sourceWidth:t.columns,sourceHeight:t.rows,dimensions:6,scale:r,vectors:e.upload(`vectors`,`float32`,t.vectors).view,mask:s.view,output:{vectors:c.view,validCount:l.view,meanLength:u.view}}));let d=e.upload(`component`,`uint32`,Uint32Array.of(3)),f=e.allocate(`band`,`float32`,o);return _(e,`band-extract`,c,6,d,f),{outputs:{band:f,meanLength:u,validCount:l},update:e=>s.write(Uint32Array.from(t.order,t=>t<e.noData?0:1))}},interaction:{kind:`probe`,hint:`probe a footprint`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let{width:o,height:s,scale:c}=S(t,r),{index:l,column:u,row:d}=h({columns:o,rows:s},i,e.x,e.y),f=i.width/o,p=i.height/s,g=a(n.validCount)?.[l],_=a(n.meanLength)?.[l];return{spotlight:null,glyphs:[{shape:`box`,minimum:[u*f,i.height-(d+1)*p],maximum:[(u+1)*f,i.height-d*p]}],readout:`validCount ${g??`-`} of ${c*c} | meanLength ${_===void 0?`-`:m(_,3)}`}}},draw:({inputs:e,outputs:t,values:n})=>{let{width:r,height:i}=S(e,n);return[n.shown===0?{layer:`raster`,values:t.band,columns:r,rows:i,ramp:`diverging`,range:[-1,1]}:{layer:`raster`,values:t.meanLength,columns:r,rows:i,ramp:`sequential`,range:[.3,1]}]}});function S(e,t){let n=b[Math.round(t.scale)];return{scale:n,width:Math.ceil(e.columns/n),height:Math.ceil(e.rows/n)}}export{x as default};