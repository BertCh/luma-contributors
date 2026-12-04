import{n as e}from"./construction-snapshot-DoJVhTks.js";import{D as t,v as n,w as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as i,i as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as o,s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as c}from"./wgsl-common-BKrfDSni.js";import{c as l,d as u,h as d,l as f,n as p,r as m,s as h,t as g}from"./column-moment-nodes-BZNHHzdO.js";import{n as _}from"./define-run-CmSjKmXo.js";import{B as v,V as y}from"./pointer-overlay-BrluZLp7.js";import{i as b,o as x}from"./text-fVlFSh6m.js";import{ig as S}from"./entry-preview-BpX85BBF.js";var C=class{id;rowCount;estimatedCommandNodeCount;props;tileCounts;constructor(t){let i=e(t,[`id`,`values`,`columnCount`,`mask`,`output`]),o=i.id??`column-correlation`,s=i.output&&e(i.output,[`correlation`,`pairCounts`,`validity`]);this.id=o,this.props=Object.freeze({...i,output:s}),this.rowCount=m(o,this.props);let c=i.columnCount**2;p(o,`output.correlation`,s?.correlation,[`float32`],c),p(o,`output.pairCounts`,s?.pairCounts,[`uint32`],c),p(o,`output.validity`,s?.validity,[`uint32`],c),a(o,s),r(o,s,{values:i.values,mask:i.mask}),this.tileCounts=this.rowCount===0?[]:d(this.rowCount),this.estimatedCommandNodeCount=2*this.tileCounts.length+1,n(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,rowCount:r,tileCounts:a,props:d}=this,{values:p,mask:m,columnCount:_,output:v}=d,y=`GPUColumnCorrelation`,b=[o(`correlation`,v.correlation,`read_write`),o(`pairCounts`,v.pairCounts,`read_write`),o(`validity`,v.validity,`read_write`)];if(r===0)return t(n,e,[p,m]),i(e,n,v),[s(e,{id:`${n}-correlation`,operation:y,invocationCount:v.correlation.length,bindings:b,declarations:c,body:`
correlation[correlationOffset + index] = getNaN();
pairCounts[pairCountsOffset + index] = 0u;
validity[validityOffset + index] = 0u;`})];i(e,n,{values:p,mask:m,...v});let{nodes:x,moments:S,pairCount:C}=g(e,n,y,d,r,a,!1);return[...x,s(e,{id:`${n}-correlation`,operation:y,invocationCount:C,bindings:[o(`moments`,S),...b],declarations:f(_)+h+l(_,!1)+u(`moments`)+c+`
fn writeCorrelation(index: u32, coefficient: f32, count: u32, valid: u32) {
  correlation[correlationOffset + index] = coefficient;
  pairCounts[pairCountsOffset + index] = count;
  validity[validityOffset + index] = valid;
}`,body:`
let columns = getColumnPair(index);
let moment = readColumnMoment(index);
let valid = moment.count >= 2.0 && moment.scatter.x > 0.0 && moment.scatter.y > 0.0;
var coefficient = getNaN();
if (valid) {
  if (columns.x == columns.y) {
    coefficient = 1.0;
  } else {
    coefficient = clamp(moment.scatter.z / sqrt(moment.scatter.x) / sqrt(moment.scatter.y), -1.0, 1.0);
  }
}
let validWord = select(0u, 1u, valid);
writeCorrelation(columns.x * COLUMN_COUNT + columns.y, coefficient, u32(moment.count), validWord);
if (columns.x != columns.y) {
  writeCorrelation(columns.y * COLUMN_COUNT + columns.x, coefficient, u32(moment.count), validWord);
}`})]}},w=[`A`,`B`,`C`,`Constant`],T=[.25,.22,.92,.81],E=_({parameters:S,caption:`Synthetic observations. Probe a pair for its Pearson coefficient and row count.`,createInputs:()=>({observations:Float32Array.of(0,0,NaN,7,1,1,200,7,0,200,0,7,1,-1/0,1,7,1/0,0,1,7,200,1,0,7),cellMasks:Uint32Array.of(1,1,1,1,1,1,0,1,1,0,1,1,1,1,1,1,1,1,2,1,0,1,1,1)}),rebuildOn:[`columnCount`,`mask`],build(e,{observations:t,cellMasks:n},{columnCount:r,mask:i}){let a=(e,t)=>t%w.length<r,o=e.upload(`values`,`float32`,t.filter(a)),s=i?e.upload(`mask`,`uint32`,n.filter(a)).view:void 0,c=r**2,l=e.allocate(`correlation`,`float32`,c),u=e.allocate(`pair-counts`,`uint32`,c);return e.graph.add(new C({values:o.view,columnCount:r,mask:s,output:{correlation:l.view,pairCounts:u.view,validity:e.allocate(`validity`,`uint32`,c).view}})),{outputs:{columnCount:r,correlation:l,pairCounts:u}}},interaction:{kind:`probe`,hint:`inspect a column pair`,rest:[.5,.26],resolve(e,{outputs:t,world:n,peek:r}){let{columnCount:i,correlation:a,pairCounts:o}=t,s=x(n,T),{row:c,column:l,index:u}=v(i,i,s,e.x,e.y),[d,f]=y(i,i,s,l,c),p=r(a)?.[u],m=r(o)?.[u],h=`…`;return p!==void 0&&(h=Number.isFinite(p)?p.toFixed(2):`undefined`),{glyphs:[{shape:`crosshair`,at:[d,f]}],spotlight:null,readout:`${w[c]} × ${w[l]} · r ${h} · n ${m??`…`}`}}},draw:({outputs:e,world:t})=>{let n=w.slice(0,e.columnCount);return[{layer:`raster`,values:e.correlation,columns:n.length,rows:n.length,ramp:`diverging`,range:[-1,1],panel:T},{layer:`text`,...b({rectangle:x(t,T),rows:n,columns:n})}]}});export{E as default};