import{n as e}from"./local-operations-parameters-Drm-9OYX.js";import{s as t}from"./raster-algebra-input-BHpCKD9G.js";import{r as n}from"./raster-storage-preflight-7PdhsIKy.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as i,v as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as o,i as s,n as c,o as l,r as u,t as d}from"./raster-algebra-stack-input-BPx2k8cY.js";import{a as f,c as p,i as m,o as h,r as g,s as _}from"./raster-algebra-utils-Dg4-pR1C.js";import{n as v}from"./define-run-CmSjKmXo.js";import{a as y,l as b,p as x}from"./inputs-whB07slW.js";import{uu as S}from"./entry-preview-BpX85BBF.js";import{c as C}from"./pointer-overlay-BrluZLp7.js";import{t as w}from"./bands-B1XJ904f.js";import{i as T,r as E}from"./gestures-1xRYRQUE.js";var D=`GPURasterCellStatistics`,O=64,k=3,A=class{id;estimatedCommandNodeCount;props;constructor(e){this.id=e.id??`raster-cell-statistics`,this.props=e;let{id:t}=this,{layerCount:n,cellCount:r,output:i}=e;if(f(t,`layerCount`,n,1,O),f(t,`cellCount`,r,0,4294967295),n*r>4294967295)throw Error(`${t} layerCount * cellCount must fit in uint32`);_(t,e.noDataValue),l(t,e.stack,e.grid,n,r),this.estimatedCommandNodeCount=k+c(e.stack),a(t,this.estimatedCommandNodeCount),p(t,`mask`,e.mask,`uint32`,r),p(t,`parameters`,e.parameters,`float32`,4);let o=j(i);if(o.length===0)throw Error(`${t} needs at least one output`);for(let[e,n]of o)p(t,`output.${e}`,n,e===`validCount`||e===`variety`?`uint32`:`float32`,r);m(t,Object.fromEntries(o.map(([e,t])=>[`output.${e}`,t])),{...d(e.stack),mask:e.mask,parameters:e.parameters})}getCommandNodes(e){let a=this.props;t(e,this.id,o(a.stack)?a.stack:[a.stack],a.grid),n(e,this.id,[a.mask,a.parameters,...i(a.output)],{"packed band stack":o(a.stack)?a.layerCount*a.cellCount*4:0});let{id:c,props:l}=this,{output:d,layerCount:f,cellCount:p}=l;h(c,e,[...s(l.stack),l.mask,l.parameters,...j(d).map(([,e])=>e)]);let m=u(e,c,l.stack,l.grid,p),_=[{name:`stack`,view:m.values,type:`f32`,access:`read`},...l.mask?[{name:`mask`,view:l.mask,type:`u32`,access:`read`}]:[],{name:`params`,view:l.parameters,type:`f32`,access:`read`}],v=(e,t,n=`f32`)=>t?[{name:e,view:t,type:n,access:`read_write`}]:[],y=`const LAYER_COUNT: u32 = ${f}u;
const CELL_COUNT: u32 = ${p}u;
${g(o(l.stack)?void 0:l.noDataValue)}
fn readLayer(layer: u32, cell: u32, value: ptr<function, f32>) -> bool {
  let sample = stack[stackOffset + layer * CELL_COUNT + cell];
  *value = sample;
  return !isNoDataValue(sample);
}`,b=`let propagateNoData = params[paramsOffset] != 0.0;
  let minimumCountValue = params[paramsOffset + 1u];
  let minimumCount = max(u32(clamp(select(1.0, minimumCountValue, isFiniteValue(minimumCountValue)), 0.0, 4294967040.0)), 1u);
  var count = 0u;
  let isKept = ${l.mask?`mask[maskOffset + index] != 0u`:`true`};`,x=`let isDefined = isKept && count >= minimumCount && (!propagateNoData || count == LAYER_COUNT);
  let nan = getNaN();`,S=e=>`for (var layer = 0u; layer < LAYER_COUNT; layer++) {
    var value = 0.0;
    if (!readLayer(layer, index, &value)) {
      continue;
    }
    ${e}
  }`,C=[...m.nodes];return(d.sum||d.mean||d.standardDeviation||d.validCount)&&C.push(r(e,{id:`${c}-moments`,operation:D,variant:`moments`,bindings:[..._,...v(`sumOut`,d.sum),...v(`meanOut`,d.mean),...v(`deviationOut`,d.standardDeviation),...v(`countOut`,d.validCount,`u32`)],invocationCount:p,declarations:y,body:`${b}
  var sum = 0.0;
  ${S(`sum = sum + value;
    count += 1u;`)}
  ${x}
  let mean = sum / f32(max(count, 1u));
  ${d.sum?`sumOut[sumOutOffset + index] = select(nan, sum, isDefined);`:``}
  ${d.mean?`meanOut[meanOutOffset + index] = select(nan, mean, isDefined);`:``}
  ${d.validCount?`countOut[countOutOffset + index] = select(0u, count, isKept);`:``}
  ${d.standardDeviation?`var squaredDeviationSum = 0.0;
  ${S(`let deviation = value - mean;
    squaredDeviationSum = squaredDeviationSum + deviation * deviation;`)}
  deviationOut[deviationOutOffset + index] = select(nan, sqrt(squaredDeviationSum / f32(max(count, 1u))), isDefined);`:``}`})),(d.minimum||d.maximum||d.range)&&C.push(r(e,{id:`${c}-extremes`,operation:D,variant:`extremes`,bindings:[..._,...v(`minimumOut`,d.minimum),...v(`maximumOut`,d.maximum),...v(`rangeOut`,d.range)],invocationCount:p,declarations:y,body:`${b}
  var minimum = 0.0;
  var maximum = 0.0;
  ${S(`if (count == 0u) {
      minimum = value;
      maximum = value;
    } else {
      minimum = min(minimum, value);
      maximum = max(maximum, value);
    }
    count += 1u;`)}
  ${x}
  ${d.minimum?`minimumOut[minimumOutOffset + index] = select(nan, minimum, isDefined);`:``}
  ${d.maximum?`maximumOut[maximumOutOffset + index] = select(nan, maximum, isDefined);`:``}
  ${d.range?`rangeOut[rangeOutOffset + index] = select(nan, maximum - minimum, isDefined);`:``}`})),(d.majority||d.minority||d.variety)&&C.push(r(e,{id:`${c}-frequencies`,operation:D,variant:`frequencies`,bindings:[..._,...v(`majorityOut`,d.majority),...v(`minorityOut`,d.minority),...v(`varietyOut`,d.variety,`u32`)],invocationCount:p,workgroupSize:64,declarations:y,body:`${b}
  var gathered: array<f32, ${f}>;
  ${S(`gathered[count] = value;
    count += 1u;`)}
  ${x}
  var majority = 0.0;
  var majorityCount = 0u;
  var minority = 0.0;
  var minorityCount = 0xffffffffu;
  var variety = 0u;
  for (var position = 0u; position < count; position++) {
    let value = gathered[position];
    var frequency = 0u;
    var isFirst = true;
    for (var other = 0u; other < count; other++) {
      if (gathered[other] == value) {
        frequency += 1u;
        if (other < position) {
          isFirst = false;
        }
      }
    }
    if (!isFirst) {
      continue;
    }
    variety += 1u;
    if (frequency > majorityCount || (frequency == majorityCount && value < majority)) {
      majority = value;
      majorityCount = frequency;
    }
    if (frequency < minorityCount || (frequency == minorityCount && value < minority)) {
      minority = value;
      minorityCount = frequency;
    }
  }
  ${d.majority?`majorityOut[majorityOutOffset + index] = select(nan, majority, isDefined);`:``}
  ${d.minority?`minorityOut[minorityOutOffset + index] = select(nan, minority, isDefined);`:``}
  ${d.variety?`varietyOut[varietyOutOffset + index] = select(0u, variety, isDefined);`:``}`})),C}};function j(e){return[`minimum`,`maximum`,`range`,`sum`,`mean`,`standardDeviation`,`majority`,`minority`,`variety`,`validCount`].flatMap(t=>{let n=e[t];return n?[[t,n]]:[]})}var M=[`mean`,`maximum`,`range`,`standardDeviation`,`variety`,`validCount`],N=5,P={mean:[0,.25],maximum:[0,.5],range:[0,.3],standardDeviation:[0,.15],variety:[0,5],validCount:[0,5]},F=v({parameters:S,caption:`A stack of five layers in; per-cell statistics of the valid layers out.`,createInputs:async e=>{let{random:t,world:n}=e,r=await y(n,x(e,65536,180)),i=[r.green,r.red,r.nearInfrared,r.shortwaveInfrared,r.shortwaveInfrared2],a=i.map(()=>{let e=b(t,3,4),n=new Float32Array(r.values.length);for(let t=0;t<n.length;t++){let i=Math.floor(t/r.columns),a=t%r.columns;n[t]=e((a+.5)/r.columns,(i+.5)/r.rows)}return n});return{...r,layers:i,clouds:a}},build(t,n){let r=n.values.length,i=t.allocate(`stack`,`float32`,r*N),a=t.allocate(`parameters`,`float32`,4),o={mean:t.allocate(`mean`,`float32`,r),maximum:t.allocate(`maximum`,`float32`,r),range:t.allocate(`range`,`float32`,r),standardDeviation:t.allocate(`standard-deviation`,`float32`,r),variety:t.allocate(`variety`,`uint32`,r),validCount:t.allocate(`counts`,`uint32`,r)};t.graph.add(new A({stack:i.view,layerCount:N,cellCount:r,parameters:a.view,output:{mean:o.mean.view,maximum:o.maximum.view,range:o.range.view,standardDeviation:o.standardDeviation.view,variety:o.variety.view,validCount:o.validCount.view}}));let s=t.upload(`first-layer`,`float32`,n.layers[0]),c=t.allocate(`inset`,`float32`,N);return{outputs:{...o,first:s,inset:c},update:t=>{let o=new Float32Array(r*N),s=1-t.cloudCover;for(let e=0;e<N;e++)for(let t=0;t<r;t++)o[e*r+t]=n.clouds[e][t]>s?NaN:n.layers[e][t];i.write(o),a.write(e({minimumValidCount:t.minimumValidCount}))}}},interaction:{kind:`probe`,hint:`probe a cell`,rest:[.5,.5],resolve:(e,{inputs:t,outputs:n,values:r,world:i})=>{let{column:a,row:o,index:s}=E(t,i,e),c=1-r.cloudCover,l=t.layers.map((e,n)=>t.clouds[n][s]>c?NaN:e[s]),u=l.filter(e=>Number.isFinite(e));n.inset.write(Float32Array.from(l,e=>Number.isFinite(e)?e:0));let d=u.reduce((e,t)=>e+t,0)/(u.length||1),f=u.length>=r.minimumValidCount;return{glyphs:[T(t,i,a,o)],readout:`${u.length} of 5 valid | ${f?`mean ${C(d)}`:`nodata`}`}}},draw:({inputs:e,outputs:t,values:n})=>{let r=M[Math.round(n.statistic)];return[w(e,t.first,{context:!0}),w(e,t[r],{ramp:`sequential`,range:P[r],smoothing:r!==`variety`&&r!==`validCount`}),{layer:`chart`,kind:`bars`,values:t.inset,range:[0,.6],rectangle:[.03,.04,.3,.3]}]}});export{F as default};