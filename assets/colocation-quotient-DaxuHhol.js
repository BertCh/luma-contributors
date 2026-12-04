import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n,t as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as i,D as a,_ as o,j as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,c as u,i as d,r as f,s as p}from"./fixed-point-accumulator-UHrsJ1AF.js";import{m,r as h}from"./wgsl-common-BKrfDSni.js";import{c as g}from"./spatial-weights-PUAK1p6Y.js";import{t as _}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as y,r as b,t as x}from"./categorical-association-contract-BSVbIuOS.js";import{t as S}from"./colocation-weight-scale-wgsl-ChylDCry.js";import{t as C}from"./japan-coast-Btjlj199.js";import{c as w,l as T,t as E}from"./point-observations-CeqP-hIo.js";import{n as D}from"./define-run-CmSjKmXo.js";import{h as O,o as k}from"./inputs-whB07slW.js";import{N as A}from"./pointer-overlay-BrluZLp7.js";import{o as j}from"./tract-map-k_1VjxNf.js";import{a as M,n as N}from"./grid-panel-BAu57jYA.js";import{t as P}from"./readback-cfnHpL6G.js";import{v_ as F}from"./entry-preview-BpX85BBF.js";var I=`GPUColocationQuotient`,L=class{id;props;rowCount;constructor(t){let n=y(t,[`globalQuotients`,`localQuotients`,`categoryRowCounts`]),r=n.id??`colocation-quotient`;this.id=r,this.props=n,this.rowCount=g(r,n.weights),b(r,n.weights),o(r,`categoryCount`,n.categoryCount,1,32),s(n.categories,[`uint32`],`${r} categories`),e(r,n.categories.length===this.rowCount,`categories length must equal the weights row count`),s(n.output.globalQuotients,[`float32`],`${r} output.globalQuotients`),e(r,n.output.globalQuotients.length>=n.categoryCount**2,`output.globalQuotients must hold categoryCount * categoryCount entries`),n.output.localQuotients&&(s(n.output.localQuotients,[`float32`],`${r} output.localQuotients`),e(r,n.output.localQuotients.length>=this.rowCount*n.categoryCount,`output.localQuotients must hold rows * categoryCount entries`)),n.output.categoryRowCounts&&(s(n.output.categoryRowCounts,[`uint32`],`${r} output.categoryRowCounts`),e(r,n.output.categoryRowCounts.length>=n.categoryCount,`output.categoryRowCounts must hold categoryCount entries`)),v(r,n.output),c(r,[n.output.globalQuotients,n.output.localQuotients,n.output.categoryRowCounts],[n.categories,n.weights.offsets,n.weights.neighbors,n.weights.weights,...Object.values(n.weights.status??{})])}getCommandNodes(e){let{id:o,props:s,rowCount:c}=this;_(e,o,s,{"category counters":s.categoryCount*4,"share accumulators":s.categoryCount**2*3*4});let{weights:g,output:v,categoryCount:y}=s;a(o,e,[s.categories,g.offsets,g.neighbors,g.weights,v.globalQuotients,v.localQuotients,v.categoryRowCounts]),v.localQuotients&&i(e.device,o,`output.localQuotients`,c*y*4,`reduce the rows or the categoryCount`);let b=g.neighbors.length,C=y**2,w=v.categoryRowCounts??t(e,`${o}-category-row-counts`,`uint32`,y),T=t(e,`${o}-linked-counts`,`uint32`,y),E=t(e,`${o}-share-words`,`uint32`,C*3),D=t(e,`${o}-share-sums`,`float32`,C),O=t(e,`${o}-share-scale`,`uint32`,1),k=v.localQuotients,A={FIXED_POINT_HEADROOM_BITS:u(c)},j=[r(e,{id:`${o}-clear-rows`,operation:I,view:w,type:`u32`,value:`0u`,componentCount:y}),r(e,{id:`${o}-clear-linked`,operation:I,view:T,type:`u32`,value:`0u`}),r(e,{id:`${o}-scale`,operation:I,view:O,type:`u32`,value:`127u`}),d(e,{id:`${o}-clear-shares`,operation:I,words:E}),n(e,{id:`${o}-shares`,operation:I,variant:k?`shares-local`:`shares`,bindings:[{name:`offsets`,view:g.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:g.neighbors,type:`u32`,access:`read`},{name:`linkWeights`,view:g.weights,type:`f32`,access:`read`},{name:`categories`,view:s.categories,type:`u32`,access:`read`},{name:`rowCounts`,view:w,type:`atomic<u32>`,access:`read_write`},{name:`linkedCounts`,view:T,type:`atomic<u32>`,access:`read_write`},{name:`shareWords`,view:E,type:`atomic<u32>`,access:`read_write`},...k?[{name:`localValues`,view:k,type:`f32`,access:`read_write`}]:[]],invocationCount:c,declarations:`override FIXED_POINT_HEADROOM_BITS: u32;
const ROWS: u32 = ${c}u;
const SLOTS: u32 = ${b}u;
const CATEGORIES: u32 = ${y}u;
${h}
${f}
${p(`shareWords`)}
${S}`,constants:A,body:`let own = categories[categoriesOffset + index];
  if (own >= CATEGORIES) {
    ${k?`for (var b = 0u; b < CATEGORIES; b++) { localValues[localValuesOffset + index * CATEGORIES + b] = getNaN(); }`:``}
    return;
  }
  atomicAdd(&rowCounts[rowCountsOffset + own], 1u);
  var shares: array<f32, ${y}>;
  for (var b = 0u; b < CATEGORIES; b++) {
    shares[b] = 0.0;
  }
  var total = 0.0;
  var maximumWeightBits = 0u;
  let first = min(offsets[offsetsOffset + index], SLOTS);
  let last = min(offsets[offsetsOffset + index + 1u], SLOTS);
  for (var slot = first; slot < last; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let weight = linkWeights[linkWeightsOffset + slot];
    let weightBits = bitcast<u32>(weight);
    if (neighbor < ROWS && neighbor != index && weightBits > 0u && weightBits < 0x7f800000u) {
      let other = categories[categoriesOffset + neighbor];
      if (other < CATEGORIES) {
        maximumWeightBits = max(maximumWeightBits, bitcast<u32>(weight));
      }
    }
  }
  // With at most uint32 slots, a largest weight below 2^64 bounds the sum below
  // 2^96. Otherwise scale all eligible weights by 2^-64 before any accumulation.
  // The large-weight path keeps the sum and its reciprocal normal, even at the
  // largest finite weight, without detecting an already-overflowed float sum.
  let scaleDown = maximumWeightBits >= 0x5f800000u;
  let scaleUp = maximumWeightBits < 0x1f800000u;
  for (var slot = first; slot < last; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let weight = linkWeights[linkWeightsOffset + slot];
    let weightBits = bitcast<u32>(weight);
    if (neighbor < ROWS && neighbor != index && weightBits > 0u && weightBits < 0x7f800000u) {
      let other = categories[categoriesOffset + neighbor];
      if (other < CATEGORIES) {
        var scaledWeight = weight;
        if (scaleDown) { scaledWeight = getScaledColocationWeight(weight); }
        if (scaleUp) { scaledWeight = getRaisedColocationWeight(weight); }
        shares[other] += scaledWeight;
        total += scaledWeight;
      }
    }
  }
  if (!(total > 0.0)) {
    ${k?`for (var b = 0u; b < CATEGORIES; b++) { localValues[localValuesOffset + index * CATEGORIES + b] = getNaN(); }`:``}
    return;
  }
  atomicAdd(&linkedCounts[linkedCountsOffset + own], 1u);
  let unitExponent = getFixedPointUnitExponent(127u, FIXED_POINT_HEADROOM_BITS);
  for (var b = 0u; b < CATEGORIES; b++) {
    let share = shares[b] / total;
    addFixedPointToShareWords(own * CATEGORIES + b, quantizeFixedPoint(share, unitExponent));
    ${k?`localValues[localValuesOffset + index * CATEGORIES + b] = share;`:``}
  }`}),l(e,{id:`${o}-decode-shares`,operation:I,words:E,scale:O,maximumTermCount:c,output:D}),n(e,{id:`${o}-global`,operation:I,variant:`global`,bindings:[{name:`sums`,view:D,type:`f32`,access:`read`},{name:`rowCounts`,view:w,type:`u32`,access:`read`},{name:`linkedCounts`,view:T,type:`u32`,access:`read`},{name:`globalQuotients`,view:v.globalQuotients,type:`f32`,access:`read_write`}],invocationCount:C,declarations:`const CATEGORIES: u32 = ${y}u;
${h}`,body:`let own = index / CATEGORIES;
  let other = index % CATEGORIES;
  var total = 0u;
  for (var b = 0u; b < CATEGORIES; b++) {
    total += rowCounts[rowCountsOffset + b];
  }
  let otherRows = rowCounts[rowCountsOffset + other] - select(0u, 1u, own == other);
  let linked = linkedCounts[linkedCountsOffset + own];
  let valid = linked > 0u && total > 1u && rowCounts[rowCountsOffset + other] >= select(0u, 1u, own == other) && otherRows > 0u;
  let chance = f32(otherRows) / f32(total - 1u);
  globalQuotients[globalQuotientsOffset + index] = select(
    getNaN(),
    sums[sumsOffset + index] / f32(linked) / chance,
    valid
  );`})];k&&j.push(n(e,{id:`${o}-local`,operation:I,variant:`local`,bindings:[{name:`categories`,view:s.categories,type:`u32`,access:`read`},{name:`rowCounts`,view:w,type:`u32`,access:`read`},{name:`localValues`,view:k,type:`f32`,access:`read_write`}],invocationCount:c*y,declarations:`const CATEGORIES: u32 = ${y}u;
${h}${m}`,body:`let row = index / CATEGORIES;
  let other = index % CATEGORIES;
  let own = categories[categoriesOffset + row];
  let share = localValues[localValuesOffset + index];
  if (own >= CATEGORIES || isNanBits(share)) {
    return;
  }
  var total = 0u;
  for (var b = 0u; b < CATEGORIES; b++) {
    total += rowCounts[rowCountsOffset + b];
  }
  let otherRows = rowCounts[rowCountsOffset + other] - select(0u, 1u, own == other);
  let valid = total > 1u && otherRows > 0u && otherRows < 0x80000000u;
  localValues[localValuesOffset + index] = select(getNaN(), share * f32(total - 1u) / f32(otherRows), valid);`}));for(let[t,n]of Object.entries({globalQuotients:v.globalQuotients,localQuotients:v.localQuotients}))n&&j.push(...x(e,`${o}-${t}`,I,g,n,t===`globalQuotients`?C:c*y));return j}},R;function z(){if(R)return R;let e=Uint8Array.from(atob(T.data),e=>e.charCodeAt(0)),t=new DataView(e.buffer),[n,r,i,a]=T.bounds,[o,s,c,l]=E,u=[],d=[],f=[];for(let p=0;p<e.length/8;p++){let e=n+(i-n)*t.getUint16(p*8,!0)/1e4,m=r+(a-r)*t.getUint16(p*8+2,!0)/1e4;e<o||e>c||m<s||m>l||(u.push(e,m),d.push(t.getUint16(p*8+4,!0)/100),f.push(t.getUint16(p*8+6,!0)))}return R={count:d.length,positions:Float32Array.from(u),magnitude:Float32Array.from(d),day:Float32Array.from(f)},R}var B=3,V=[.03,.62,.3,.95],H=D({parameters:F,caption:`Earthquakes off Honshu, 2020-2024, in three eras of equal size; dots show local colocation quotients.`,createInputs:({world:e})=>{let t=z(),n=e=>Array.from({length:e.length/2},(t,n)=>({longitude:e[n*2],latitude:e[n*2+1]})),r=w(n(t.positions),[...E],e);return{...t,positions:r,categories:j(t.day,B),index:A(r),world:e,focus:{event:-1},coastline:w(n(C.flat()),[...E],e)}},build(e,t,n){let r=k(t.positions,n.neighborCount),i=e.allocate(`global-quotients`,`float32`,B**2),a=e.allocate(`local-quotients`,`float32`,t.count*B);return e.graph.add(new L({weights:O(e,r),categories:e.upload(`categories`,`uint32`,t.categories).view,categoryCount:B,output:{globalQuotients:i.view,localQuotients:a.view}})),{outputs:{global:i,local:a,csr:r,panel:M(e,V,t.world),positions:e.upload(`positions`,`float32x2`,t.positions),coast:e.upload(`coast`,`float32x4`,t.coastline),categories:e.upload(`category-colors`,`uint32`,t.categories)}}},rebuildOn:[`neighborCount`],buildCache:4,async afterRun({inputs:e,outputs:t,values:n,upload:r}){let i=await P(t.local);return{selected:r(`selected`,`float32`,Float32Array.from({length:e.count},(t,r)=>e.categories[r]===n.from?i[r*B+n.to]:NaN))}},interaction:{kind:`probe`,hint:`hover an event`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=t.index.nearest(e.x,e.y);o>=0&&(t.focus.event=o);let s=t.focus.event,c=(V[1]+(V[3]-V[1])/2)*i.height,l=[{shape:`line`,from:[V[0]*i.width,c],to:[V[2]*i.width,c],dashed:!0}];if(s<0)return{glyphs:l,spotlight:null};let{csr:u}=n,d=0,f=u.offsets[s+1]-u.offsets[s];for(let e=u.offsets[s];e<u.offsets[s+1];e++){let n=u.neighbors[e];t.categories[n]===r.to&&d++,l.push({shape:`line`,from:[t.positions[s*2],t.positions[s*2+1]],to:[t.positions[n*2],t.positions[n*2+1]]})}let p=a(n.global),m=t.categories[s],h=a(n.local)?.[s*B+r.to];return{glyphs:l,spotlight:null,readout:`category ${m} · ${d} of ${f} neighbours in ${r.to} · local ${h!==void 0&&Number.isFinite(h)?h.toFixed(2):`–`} · CLQ ${p?p[r.from*B+r.to].toFixed(2):`…`}`}}},draw:({outputs:e,extra:t,theme:n})=>[{layer:`lines`,context:!0,segments:e.coast},{layer:`dots`,context:!0,positions:e.positions,radius:2.4},{layer:`dots`,positions:e.positions,values:t.selected,ramp:`diverging`,range:[0,2],radius:4.2},N(e.panel,n.background),{layer:`chart`,kind:`bars`,values:e.global,ramp:`sequential`,range:[0,2],rectangle:V}]});export{H as default};