import{t as e}from"./spatial-autocorrelation-construction-DBVeTCDY.js";import{i as t}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as n}from"./spatial-statistics-bindings-Du05cp3H.js";import{d as r,v as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./statistics-kernel-node-DbH0yRV-.js";import{D as o,_ as s,j as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as u,t as d}from"./float32-values-tgmhwQkW.js";import{p as f,r as p}from"./wgsl-common-BKrfDSni.js";import{n as m}from"./define-run-CmSjKmXo.js";import{u as h}from"./inputs-whB07slW.js";import{a as g,i as _,n as v,t as y}from"./tract-rates-BoIrwtYg.js";import{Jr as b}from"./entry-preview-BpX85BBF.js";var x=`GPUAssuncaoReisStandardization`,S=4096,C=256,w=2**24,T={count:0,mean:1,variance:2,priorVariance:3,population:4};function E(e,t){let{id:n,variant:i,rows:o,accumulators:s}=t,c=Math.ceil(o/S),l=e=>e===`f32`?`0.0`:`0u`,u=s.map(t=>({...t,view:r(e,`${n}-${i}-${t.name}-partials`,t.type===`f32`?`float32`:`uint32`,c)})),d=s.map(e=>`var<workgroup> shared_${e.name}: array<${e.type}, ${C}>;`).join(`
`),f=`workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      ${s.map(e=>`shared_${e.name}[localInvocationIndex] += shared_${e.name}[localInvocationIndex + stride];`).join(`
      `)}
    }
    workgroupBarrier();
  }`,m=e=>u.map(t=>({name:`${t.name}Partials`,view:t.view,type:t.type,access:e}));return[a(e,{id:`${n}-${i}-blocks`,operation:x,variant:`${i}-blocks`,bindings:[...t.rowBindings,...m(`read_write`)],workgroupSize:C,invocationCount:c*C,guardIndex:!1,declarations:`${t.rowDeclarations}
const ROW_COUNT: u32 = ${o}u;
const BLOCK_ROWS: u32 = ${S}u;
const WORKGROUP_SIZE: u32 = ${C}u;
${d}`,body:`let block = index / WORKGROUP_SIZE;
  let isInRange = index < INVOCATION_COUNT;
  ${s.map(e=>`var local_${e.name} = ${l(e.type)};`).join(`
  `)}
  if (isInRange) {
    let end = min((block + 1u) * BLOCK_ROWS, ROW_COUNT);
    for (var row = block * BLOCK_ROWS + localInvocationIndex; row < end; row += WORKGROUP_SIZE) {
      let isValid = isRowValid(row);
      let isInvalid = isRowIncluded(row) && !isValid;
      ${s.map(e=>`if (${e.rows===`valid`?`isValid`:`isInvalid`}) { local_${e.name} += ${e.term}; }`).join(`
      `)}
    }
  }
  ${s.map(e=>`shared_${e.name}[localInvocationIndex] = local_${e.name};`).join(`
  `)}
  ${f}
  if (isInRange && localInvocationIndex == 0u) {
    ${s.map(e=>`${e.name}Partials[${e.name}PartialsOffset + block] = shared_${e.name}[0];`).join(`
    `)}
  }`}),a(e,{id:`${n}-${i}-reduce`,operation:x,variant:`${i}-reduce`,bindings:[...m(`read`),...t.finalizeBindings],workgroupSize:C,invocationCount:C,guardIndex:!1,declarations:`${p}
const BLOCK_COUNT: u32 = ${c}u;
const WORKGROUP_SIZE: u32 = ${C}u;
${d}`,body:`${s.map(e=>`var local_${e.name} = ${l(e.type)};`).join(`
  `)}
  for (var block = localInvocationIndex; block < BLOCK_COUNT; block += WORKGROUP_SIZE) {
    ${s.map(e=>`local_${e.name} += ${e.name}Partials[${e.name}PartialsOffset + block];`).join(`
    `)}
  }
  ${s.map(e=>`shared_${e.name}[localInvocationIndex] = local_${e.name};`).join(`
  `)}
  ${f}
  if (localInvocationIndex == 0u) {
    ${s.map(e=>`let total_${e.name} = shared_${e.name}[0];`).join(`
    `)}
    ${t.finalize}
  }`})]}var D=class{id;props;constructor(n){n=e(n);let r=n.id??`assuncao-reis-standardization`;this.id=r,this.props=n;let{output:a}=n,o=u(n.events,`${r} events`);u(n.populations,`${r} populations`),c(a.standardizedRates,[`float32`],`${r} output.standardizedRates`),s(r,`events length`,o,0,w-1);for(let[e,t]of[[`populations`,n.populations],[`output.standardizedRates`,a.standardizedRates]])if(t.length!==o)throw Error(`${r} ${e} length must equal the events length`);if(n.mask&&(i(n.mask,`${r} mask`),n.mask.length!==o))throw Error(`${r} mask length must equal the events length`);a.statistics&&(c(a.statistics,[`float32`],`${r} output.statistics`),s(r,`output.statistics length`,a.statistics.length,5));let d=a.status?.invalidCount;d&&(i(d,`${r} output.status.invalidCount`),s(r,`output.status.invalidCount length`,d.length)),t(r,{standardizedRates:a.standardizedRates,statistics:a.statistics,invalidCount:d}),l(r,[a.standardizedRates,a.statistics,d],[n.events,n.populations,n.mask])}getCommandNodes(e){n(e,this.id,this.props,{"row scratch":this.props.events.length*4,"block sums":Math.ceil(this.props.events.length/S)*4});let{id:t,props:i}=this,{mask:s}=i,{standardizedRates:c}=i.output,l=i.output.status?.invalidCount;o(t,e,[i.events,i.populations,s,c,i.output.statistics,l]);let u=d(e,`${t}-events`,i.events),m=d(e,`${t}-populations`,i.populations),h=u.view,g=m.view,_=h.length,v=i.output.statistics??r(e,`${t}-statistics`,`float32`,5),y=[{name:`events`,view:h,type:`f32`,access:`read`},{name:`populations`,view:g,type:`f32`,access:`read`},...s?[{name:`mask`,view:s,type:`u32`,access:`read`}]:[]],b=`${f}
fn getSquare(value: f32) -> f32 { return value * value; }
fn isRowIncluded(row: u32) -> bool {
  return ${s?`mask[maskOffset + row] != 0u`:`true`};
}
fn isRowValid(row: u32) -> bool {
  let event = events[eventsOffset + row];
  let population = populations[populationsOffset + row];
  return isRowIncluded(row) && isFiniteValue(event) && isFiniteValue(population) &&
    event >= 0.0 && population > 0.0;
}`,C=e=>({name:`statistics`,view:v,type:`f32`,access:e}),w=T,D=e=>`statistics[statisticsOffset + ${e}u]`,O=`events[eventsOffset + row]`,k=`populations[populationsOffset + row]`,A=[...u.nodes,...m.nodes];return A.push(...E(e,{id:t,variant:`totals`,rows:_,accumulators:[{name:`events`,type:`f32`,term:O,rows:`valid`},{name:`population`,type:`f32`,term:k,rows:`valid`},{name:`count`,type:`u32`,term:`1u`,rows:`valid`},{name:`invalid`,type:`u32`,term:`1u`,rows:`invalid`}],rowBindings:y,rowDeclarations:b,finalizeBindings:[C(`read_write`),...l?[{name:`invalidCount`,view:l,type:`u32`,access:`read_write`}]:[]],finalize:`let count = f32(total_count);
    ${l?`invalidCount[invalidCountOffset] = total_invalid;`:``}
    ${D(w.count)} = count;
    ${D(w.population)} = total_population;
    if (count >= 1.0) {
      ${D(w.mean)} = total_events / total_population;
    } else {
      ${D(w.mean)} = getNaN();
      ${D(w.population)} = getNaN();
    }
    ${D(w.variance)} = getNaN();
    ${D(w.priorVariance)} = getNaN();`})),A.push(...E(e,{id:t,variant:`mean-correction`,rows:_,accumulators:[{name:`deviation`,type:`f32`,term:`${O} - ${D(w.mean)} * ${k}`,rows:`valid`}],rowBindings:[...y,C(`read`)],rowDeclarations:b,finalizeBindings:[C(`read_write`)],finalize:`if (${D(w.count)} >= 1.0) {
      ${D(w.mean)} = ${D(w.mean)} + total_deviation / ${D(w.population)};
    }`})),A.push(...E(e,{id:t,variant:`variance`,rows:_,accumulators:[{name:`square`,type:`f32`,term:`${k} * getSquare(${O} / ${k} - ${D(w.mean)})`,rows:`valid`}],rowBindings:[...y,C(`read`)],rowDeclarations:b,finalizeBindings:[C(`read_write`)],finalize:`if (${D(w.count)} >= 1.0) {
      let variance = total_square / ${D(w.population)};
      ${D(w.variance)} = variance;
      ${D(w.priorVariance)} = variance - ${D(w.mean)} / (${D(w.population)} / ${D(w.count)});
    }`})),A.push(a(e,{id:`${t}-standardize`,operation:x,variant:`standardize`,bindings:[...y,C(`read`),{name:`standardizedRates`,view:c,type:`f32`,access:`read_write`}],invocationCount:_,declarations:`${p}
${b}`,body:`if (!isRowValid(index)) {
    standardizedRates[standardizedRatesOffset + index] = getNaN();
    return;
  }
  let population = populations[populationsOffset + index];
  let rate = events[eventsOffset + index] / population;
  let mean = ${D(w.mean)};
  let poissonVariance = mean / population;
  let rawVariance = ${D(w.priorVariance)} + poissonVariance;
  let variance = select(rawVariance, poissonVariance, rawVariance < 0.0);
  standardizedRates[standardizedRatesOffset + index] =
    select(getNaN(), (rate - mean) / sqrt(variance), variance > 0.0);`})),A}},O=m({parameters:b,caption:`Standardized shares of residents age 65+ (Census counts with simulated sampling noise).`,createInputs:({random:e,world:t})=>({tracts:h(e,t),focus:{row:-1}}),build(e,{tracts:t}){let n=e.allocate(`events`,`float32`,t.count),r=e.allocate(`populations`,`float32`,t.count),i=e.allocate(`raw-rates`,`float32`,t.count),a=e.allocate(`standardized-rates`,`float32`,t.count);return e.graph.add(new D({events:n.view,populations:r.view,output:{standardizedRates:a.view}})),{outputs:{standardizedRates:a,rawRates:i,...g(e,t)},update:e=>{let a=v(t,e.riskContrast,e.populationScale);n.write(a.events),r.write(a.populations),i.write(Float32Array.from(a.events,(e,t)=>e/a.populations[t]))}}},interaction:{kind:`probe`,hint:`hover a tract`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=_(t.tracts,e,t.focus.row);if(t.focus.row=a,a<0)return{};let o=v(t.tracts,r.riskContrast,r.populationScale),s=i(n.standardizedRates)?.[a],c=o.events[a]/o.populations[a];return{glyphs:[y(t.tracts,a),{shape:`crosshair`,at:[t.tracts.centers[a*2],t.tracts.centers[a*2+1]],size:10}],readout:`${o.events[a]}/${o.populations[a]} · raw ${(c*100).toFixed(1)}% · z ${s===void 0?`…`:(s>=0?`+`:``)+s.toFixed(1)}`}}},draw:({inputs:e,outputs:t})=>[{layer:`polygons`,positions:t.vertices,indices:t.meshIndices,owners:t.owners,values:t.standardizedRates,triangleCount:e.tracts.triangleCount,ramp:`diverging`,range:[-3,3]},{layer:`lines`,context:!0,segments:t.outline,count:e.tracts.outlineCount}]});export{O as default};