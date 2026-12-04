import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./sum-overflow-nodes-CulFt17D.js";import{t as n}from"./finite-mean-wgsl-BLGvSKXq.js";import{d as r,n as i,o as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-scan-DYqXBYCv.js";import{t as s}from"./gpu-uint32-gather-BYA6opaB.js";import{t as c}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{r as l,s as u,t as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as f,O as p,_ as m,j as h,v as g,w as _,y as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as y,i as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as x,n as ee,r as te}from"./cell-key-wgsl-ZjNTwhE5.js";import{c as ne,r as re}from"./fixed-point-accumulator-UHrsJ1AF.js";var S=(e,t)=>({name:e,view:t,type:`u32`,access:`read`}),C=(e,t)=>({name:e,view:t,type:`u32`,access:`read_write`});function ie(e,t){let{id:n,column:i,sortedRows:a,rowUnique:o,leftUnique:s,output:l}=t,f=a.length,p=t=>r(e,`${n}-${t}`,`uint32`,f),m=p(`groups`),h=p(`value-keys`),g=p(`indices`),_=p(`counts`),v=[u(e,{id:`${n}-keys`,operation:`GPUKeyLookup`,variant:`distinct-keys`,invocationCount:f,bindings:[S(`column`,i),S(`sortedRows`,a),S(`rowUnique`,o),C(`groups`,m),C(`valueKeys`,h),C(`indices`,g)],body:`let bits = column[columnOffset + sortedRows[sortedRowsOffset + index]];
  let finite = (bits & 0x7fffffffu) < 0x7f800000u;
  groups[groupsOffset + index] = select(0xffffffffu, rowUnique[rowUniqueOffset + index], finite);
  valueKeys[valueKeysOffset + index] = select(bits, 0u, (bits & 0x7fffffffu) == 0u);
  indices[indicesOffset + index] = index;`})],y=c(e,{id:`${n}-sort`,operation:`GPUKeyLookup`,indices:g,indicesAreIdentity:!0,keys:[{view:m},{view:h}]});return v.push(...y.nodes,d(e,{id:`${n}-clear`,operation:`GPUKeyLookup`,view:_,type:`u32`,value:`0u`})),v.push(u(e,{id:`${n}-heads`,operation:`GPUKeyLookup`,variant:`distinct-heads`,invocationCount:f,bindings:[S(`sortedGroups`,y.sortedPrimaryKeys),S(`sortedIndices`,y.sortedIndices),S(`valueKeys`,h),{name:`counts`,view:_,type:`atomic<u32>`,access:`read_write`}],body:`let group = sortedGroups[sortedGroupsOffset + index];
  if (group == 0xffffffffu) { return; }
  let key = valueKeys[valueKeysOffset + sortedIndices[sortedIndicesOffset + index]];
  var head = index == 0u;
  if (index > 0u) {
    head = group != sortedGroups[sortedGroupsOffset + index - 1u] || key != valueKeys[valueKeysOffset + sortedIndices[sortedIndicesOffset + index - 1u]];
  }
  if (head) { atomicAdd(&counts[countsOffset + group], 1u); }`}),u(e,{id:`${n}-finish`,operation:`GPUKeyLookup`,variant:`distinct-finish`,invocationCount:s.length,bindings:[S(`leftUnique`,s),S(`counts`,_),{name:`output`,view:l,type:l.format===`uint32`?`u32`:`f32`,access:`read_write`}],body:`let group = leftUnique[leftUniqueOffset + index];
  var count = 0u;
  if (group != 0xffffffffu) { count = counts[countsOffset + group]; }
  output[outputOffset + index] = ${l.format===`uint32`?`count`:`f32(count)`};`})),v}var w=`GPUKeyLookup`,T=2048,E=1056,D=8,O=2147483648,k=4294967295,A=3,ae=256,j=[`complete`,`candidateOverflow`],M=[`count`,`overflow`,`candidateOverflow`,`requiredCount`],N=[`sumOverflow`];function P(t,n,r,i){let o=new Set;for(let e=r;e&&!a(e);e=Object.getPrototypeOf(e))for(let t of Reflect.ownKeys(e))o.add(t);for(let a of o){if(typeof a==`string`&&i.includes(a))continue;let o=Reflect.get(r,a);e(t,o==null||typeof o==`function`,`${n}.${String(a)} is unsupported; accepted fields are ${i.join(`, `)}`)}}function F(e){let t=i(e,[`id`,`leftKeys`,`rightKeys`,`rightTable`,`leftMask`,`rightMask`,`compactMatchedLeftRows`,`gather`,`aggregates`,`sumScale`,`scaleMode`,`output`]),n=t.id??`key-join`,r=i(t.output,[`rightRows`,`matchCounts`,`matched`,`rightMatched`,`rows`,`status`]),a=r.rows?i(r.rows,[`ids`,`status`]):void 0;return r.status&&P(n,`output.status`,r.status,j),a?.status&&P(n,`output.rows.status`,a.status,M),{id:n,props:Object.freeze({...t,rightTable:t.rightTable?Object.freeze({keys:t.rightTable.keys,status:i(t.rightTable.status,[`overflow`,`candidateOverflow`,`complete`])}):void 0,gather:t.gather?Object.freeze(t.gather.map(e=>i(e,[`column`,`output`,`unmatchedValue`]))):void 0,aggregates:t.aggregates?Object.freeze(t.aggregates.map((e,t)=>{let r=i(e,[`operation`,`column`,`output`,`sums`,`status`]);return r.status&&P(n,`aggregates[${t}].status`,r.status,N),Object.freeze({...r,status:r.status?i(r.status,N):void 0})})):void 0,output:Object.freeze({...r,status:r.status?i(r.status,j):void 0,rows:a?Object.freeze({...a,status:i(a.status,M)}):void 0})})}}var I=class{id;props;compactMatchedLeftRows;sumScale;estimatedCommandNodeCount;constructor(t){let{id:n,props:r}=F(t),{compactMatchedLeftRows:i}=r;e(n,i===void 0||typeof i==`boolean`,`compactMatchedLeftRows must be a boolean; received ${String(i)}`),this.id=n,this.props=r,this.compactMatchedLeftRows=i??!1,this.sumScale=r.sumScale??65536,x(n,this.sumScale),e(n,r.scaleMode===void 0||r.scaleMode===`shared`||r.scaleMode===`per-group`,`scaleMode must be shared or per-group; received ${r.scaleMode}`);let{output:a}=r;if(r.rightTable){e(n,r.rightTable.keys===r.rightKeys,`rightTable.keys must equal rightKeys`),e(n,!!a.status?.complete,`rightTable requires output.status.complete`),e(n,!!r.rightTable.status.overflow,`rightTable.status.overflow is required`);for(let[t,i]of Object.entries(r.rightTable.status))i&&(h(i,[`uint32`],`${n} rightTable.status.${t}`),e(n,i.length===1,`rightTable.status.${t} must hold one row`))}for(let[t,r]of Object.entries(a.status??{}))r&&(h(r,[`uint32`],`${n} output.status.${t}`),e(n,r.length===1,`output.status.${t} must hold one row`));b(n,{...a.status,localOverflow:a.status?a.rows?.status.overflow:void 0});let o=r.gather??[],s=r.aggregates??[],c=r.leftKeys.format;if(c!==`uint32`&&c!==`uint32x2`)throw Error(`${n} leftKeys must be uint32 or uint32x2`);h(r.leftKeys,[c],`${n} leftKeys`),h(r.rightKeys,[c],`${n} rightKeys`);let l=r.leftKeys.length,u=r.rightKeys.length;m(n,`leftKeys length`,l,1,k),m(n,`rightKeys length`,u,1,O);for(let[e,t,i]of[[`leftMask`,r.leftMask,l],[`rightMask`,r.rightMask,u]])if(t&&(h(t,[`uint32`],`${n} ${e}`),t.length!==i))throw Error(`${n} ${e} length must equal the ${e.slice(0,-4)} row count`);for(let[t,r]of o.entries()){let i=`gather[${t}]`,a=r.column.format;if(h(r.column,[`float32`,`uint32`],`${n} ${i}.column`),h(r.output,[a],`${n} ${i}.output`),r.unmatchedValue!==void 0&&e(n,a===`uint32`?Number.isInteger(r.unmatchedValue)&&r.unmatchedValue>=0&&r.unmatchedValue<=4294967295:typeof r.unmatchedValue==`number`&&(!Number.isFinite(r.unmatchedValue)||Number.isFinite(Math.fround(r.unmatchedValue))),`${i}.unmatchedValue must fit ${a}; received ${r.unmatchedValue}`),r.column.length!==u)throw Error(`${n} ${i}.column length must equal the right row count`);if(r.output.length!==l)throw Error(`${n} ${i}.output length must equal the left row count`)}for(let[t,r]of s.entries()){let i=`aggregates[${t}]`;if(![`count`,`sum`,`mean`,`minimum`,`maximum`,`count-distinct`].includes(r.operation))throw Error(`${n} ${i}.operation is not supported`);if(r.operation!==`count`&&!r.column)throw Error(`${n} ${i} needs a column for ${r.operation}`);if(r.column&&(h(r.column,[`float32`],`${n} ${i}.column`),r.column.length!==u))throw Error(`${n} ${i}.column length must equal the right row count`);if(h(r.output,r.operation===`count`||r.operation===`count-distinct`?[`float32`,`uint32`]:[`float32`],`${n} ${i}.output`),r.output.length!==l)throw Error(`${n} ${i}.output length must equal the left row count`);let a=r.status?.sumOverflow;if(a&&(e(n,!!r.sums,`${i}.status.sumOverflow requires sums`),h(a,[`uint32`],`${n} ${i}.status.sumOverflow`),e(n,a.length===1,`${i}.status.sumOverflow must hold one uint32 row`)),r.sums){if(r.operation!==`sum`&&r.operation!==`mean`)throw Error(`${n} ${i}.sums needs the sum or mean operation`);if(h(r.sums,[`uint32x2`],`${n} ${i}.sums`),r.sums.length!==l)throw Error(`${n} ${i}.sums length must equal the left row count`)}}for(let e of[`rightRows`,`matchCounts`,`matched`]){let t=a[e];if(t&&(h(t,[`uint32`],`${n} output.${e}`),t.length!==l))throw Error(`${n} output.${e} length must equal the left row count`)}if(a.rightMatched&&(h(a.rightMatched,[`uint32`],`${n} output.rightMatched`),a.rightMatched.length!==u))throw Error(`${n} output.rightMatched length must equal the right row count`);if(this.compactMatchedLeftRows){if(e(n,a.rows!==void 0,`output.rows is required when compactMatchedLeftRows is true`),v(n,a.rows),a.rows.ids.length<1)throw Error(`${n} output.rows.ids must hold at least one row`)}else e(n,a.rows===void 0,`output.rows is only supported when compactMatchedLeftRows is true`);let d={leftKeys:r.leftKeys,rightKeys:r.rightKeys,leftMask:r.leftMask,rightMask:r.rightMask,"rightTable.status.overflow":r.rightTable?.status.overflow,"rightTable.status.candidateOverflow":r.rightTable?.status.candidateOverflow,"rightTable.status.complete":r.rightTable?.status.complete,...Object.fromEntries(o.map((e,t)=>[`gather[${t}].column`,e.column])),...Object.fromEntries(s.map((e,t)=>[`aggregates[${t}].column`,e.column]))},f=[a.status?.complete,a.status?.candidateOverflow,a.rightRows,a.matchCounts,a.matched,a.rightMatched,a.rows?.ids,a.rows?.status.count,a.rows?.status.overflow,a.rows?.status.candidateOverflow,a.rows?.status.requiredCount,...o.map(e=>e.output),...s.flatMap(e=>[e.output,e.sums,e.status?.sumOverflow])],p=[{"output.rightRows":a.rightRows,"output.matchCounts":a.matchCounts,"output.matched":a.matched},{"output.rows.status.count":a.rows?.status.count,"output.rows.status.overflow":a.rows?.status.overflow,"output.rows.status.candidateOverflow":a.rows?.status.candidateOverflow,"output.rows.status.requiredCount":a.rows?.status.requiredCount},...s.map((e,t)=>({[`aggregates[${t}].output`]:e.output,[`aggregates[${t}].sums`]:e.sums}))];for(let e=0;e<o.length;e+=A)p.push({"output.rightRows":a.rightRows,...Object.fromEntries(o.slice(e,e+A).map((t,n)=>[`gather[${e+n}].output`,t.output]))});a.rows&&p.push({"output.matched":a.matched,"output.rows.ids":a.rows.ids});{let e={"output.status.complete":a.status?.complete,"output.status.candidateOverflow":a.status?.candidateOverflow,"output.rightRows":a.rightRows,"output.matchCounts":a.matchCounts,"output.matched":a.matched,"output.rightMatched":a.rightMatched,"output.rows.ids":a.rows?.ids,"output.rows.status.count":a.rows?.status.count,"output.rows.status.overflow":a.rows?.status.overflow,"output.rows.status.candidateOverflow":a.rows?.status.candidateOverflow,"output.rows.status.requiredCount":a.rows?.status.requiredCount,...Object.fromEntries(o.map((e,t)=>[`gather[${t}].output`,e.output])),...Object.fromEntries(s.flatMap((e,t)=>[[`aggregates[${t}].output`,e.output],[`aggregates[${t}].sums`,e.sums],[`aggregates[${t}].status.sumOverflow`,e.status?.sumOverflow]]))};b(n,e,{separateDispatches:!0});for(let e of p)b(n,e)}this.estimatedCommandNodeCount=T+Math.ceil(o.length/A)+s.reduce((e,t)=>e+(t.operation===`count-distinct`?E:D+(t.status?.sumOverflow?4:0)),0),g(n,this.estimatedCommandNodeCount),_(n,f,d)}getCommandNodes(e){let{id:i,props:a,compactMatchedLeftRows:m}=this,h=a.output,g=a.gather??[],_=a.aggregates??[],v=[a.leftKeys,a.rightKeys,a.leftMask,a.rightMask,h.status?.complete,h.status?.candidateOverflow,...g.flatMap(e=>[e.column,e.output]),..._.flatMap(e=>[e.column,e.output,e.sums,e.status?.sumOverflow]),h.rightRows,h.matchCounts,h.matched,h.rightMatched,h.rows?.ids,h.rows?.status.count,h.rows?.status.overflow,h.rows?.status.candidateOverflow,h.rows?.status.requiredCount];y(e,i,{...Object.fromEntries(v.map((e,t)=>[`view[${t}]`,e])),"rightTable.status.overflow":a.rightTable?.status.overflow,"rightTable.status.candidateOverflow":a.rightTable?.status.candidateOverflow,"rightTable.status.complete":a.rightTable?.status.complete});let b=a.rightKeys.length,x={leftRows:a.leftKeys.length,uniqueStart:b+1,sumWords:_.some(e=>e.operation===`sum`||e.operation===`mean`)?2*b:0};for(let[t,n]of Object.entries(x))n>0&&(p(i,`${t} scratch byteLength`,n*4,e.device.limits.maxBufferSize),f(e.device,i,`${t} scratch`,n*4,`reduce the left or right row count`));let S=a.leftKeys.format===`uint32x2`,C=a.leftKeys.length,T=a.rightKeys.length,E=(t,n)=>r(e,`${i}-${t}`,`uint32`,n),D=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),O=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),k=(e,t)=>({name:e,view:t,type:`atomic<u32>`,access:`read_write`}),j=(t,n,r,a,o=``)=>u(e,{id:`${i}-${t}`,operation:w,variant:t,bindings:n,invocationCount:r,declarations:o,body:a}),M=[],N=`
const NO_KEY: u32 = 0xffffffffu;
fn isNoKey(key: vec2u) -> bool {
  return key.y == NO_KEY && ${S?`key.x == NO_KEY`:`true`};
}
fn isKeyLess(left: vec2u, right: vec2u) -> bool {
  return left.x < right.x || (left.x == right.x && left.y < right.y);
}`,P=(e,t)=>S?`vec2u(${e}[${e}Offset + 2u * (${t}) + 1u], ${e}[${e}Offset + 2u * (${t})])`:`vec2u(0u, ${e}[${e}Offset + (${t})])`,F=E(`key-low`,T),I=S?E(`key-high`,T):void 0,L=E(`row-ids`,T);M.push(j(`right-keys`,[D(`rightKeys`,a.rightKeys),...a.rightMask?[D(`rightMask`,a.rightMask)]:[],O(`keyLow`,F),...I?[O(`keyHigh`,I)]:[],O(`rowIds`,L)],T,`var key = ${P(`rightKeys`,`index`)};
  ${a.rightMask?`if (rightMask[rightMaskOffset + index] == 0u) {
    key = vec2u(NO_KEY, NO_KEY);
  }`:``}
  if (isNoKey(key)) {
    key = vec2u(NO_KEY, NO_KEY);
  }
  keyLow[keyLowOffset + index] = key.y;
  ${I?`keyHigh[keyHighOffset + index] = key.x;`:``}
  rowIds[rowIdsOffset + index] = index;`,N));let R=c(e,{id:`${i}-sort`,operation:w,indices:L,indicesAreIdentity:!0,keys:[...I?[{view:I}]:[],{view:F}]});M.push(...R.nodes);let z=R.sortedIndices,B=I?R.sortedPrimaryKeys:void 0,V=I?E(`sorted-low`,T):R.sortedPrimaryKeys;I&&M.push(...new s({id:`${i}-gather-low`,source:F,indices:z,output:V}).getCommandNodes(e));let H=()=>[D(`sortedLow`,V),...B?[D(`sortedHigh`,B)]:[]],U=e=>S?`vec2u(sortedHigh[sortedHighOffset + ${e}], sortedLow[sortedLowOffset + ${e}])`:`vec2u(0u, sortedLow[sortedLowOffset + ${e}])`,W=E(`heads`,T),G=E(`valid-count`,1);M.push(j(`heads`,[...H(),O(`heads`,W),O(`validCount`,G)],T,`let key = ${U(`index`)};
  let isValid = !isNoKey(key);
  var isHead = isValid;
  if (isValid && index > 0u) {
    isHead = any(key != ${U(`index - 1u`)});
  }
  heads[headsOffset + index] = select(0u, 1u, isHead);
  let isLastValid = isValid && (index + 1u == ROW_COUNT || isNoKey(${U(`index + 1u`)}));
  if (isLastValid) {
    validCount[validCountOffset] = index + 1u;
  } else if (index == 0u && !isValid) {
    validCount[validCountOffset] = 0u;
  }`,`const ROW_COUNT: u32 = ${T}u;\n${N}`));let K=E(`unique-indices`,T);M.push(...new o({id:`${i}-scan`,input:W,output:K,mode:`exclusive`}).getCommandNodes(e));let oe=E(`unique-low`,T),q=S?E(`unique-high`,T):void 0,J=E(`unique-start`,T+1);M.push(j(`unique-keys`,[...H(),D(`heads`,W),D(`uniqueIndices`,K),D(`validCount`,G),O(`uniqueLow`,oe),...q?[O(`uniqueHigh`,q)]:[],O(`uniqueStart`,J)],T,`if (heads[headsOffset + index] != 0u) {
    let unique = uniqueIndices[uniqueIndicesOffset + index];
    let key = ${U(`index`)};
    uniqueLow[uniqueLowOffset + unique] = key.y;
    ${q?`uniqueHigh[uniqueHighOffset + unique] = key.x;`:``}
    uniqueStart[uniqueStartOffset + unique] = index;
  }
  if (index == 0u) {
    let last = ROW_COUNT - 1u;
    let uniqueTotal = uniqueIndices[uniqueIndicesOffset + last] + heads[headsOffset + last];
    uniqueStart[uniqueStartOffset + uniqueTotal] = validCount[validCountOffset];
  }`,`const ROW_COUNT: u32 = ${T}u;`));let se=E(`unique-total`,1),Y=E(`row-unique`,T);M.push(j(`row-unique`,[D(`heads`,W),D(`uniqueIndices`,K),D(`validCount`,G),O(`rowUnique`,Y),O(`uniqueTotal`,se)],T,`let isValid = index < validCount[validCountOffset];
  rowUnique[rowUniqueOffset + index] = select(
    0xffffffffu,
    uniqueIndices[uniqueIndicesOffset + index] + heads[headsOffset + index] - 1u,
    isValid
  );
  if (index == 0u) {
    let last = ROW_COUNT - 1u;
    uniqueTotal[uniqueTotalOffset] =
      uniqueIndices[uniqueIndicesOffset + last] + heads[headsOffset + last];
  }`,`const ROW_COUNT: u32 = ${T}u;`));let X=E(`left-unique`,C),Z=h.rightMatched||_.some(e=>e.status?.sumOverflow)?E(`unique-matched`,T):void 0;Z&&M.push(d(e,{id:`${i}-clear-unique-matched`,operation:w,view:Z,type:`u32`,value:`0u`})),M.push(j(`probe`,[D(`leftKeys`,a.leftKeys),...a.leftMask?[D(`leftMask`,a.leftMask)]:[],D(`uniqueLow`,oe),...q?[D(`uniqueHigh`,q)]:[],D(`uniqueTotal`,se),O(`leftUnique`,X),...Z?[k(`uniqueMatched`,Z)]:[]],C,`var key = ${P(`leftKeys`,`index`)};
  ${a.leftMask?`if (leftMask[leftMaskOffset + index] == 0u) {
    key = vec2u(NO_KEY, NO_KEY);
  }`:``}
  var found = 0xffffffffu;
  if (!isNoKey(key)) {
    let total = uniqueTotal[uniqueTotalOffset];
    var low = 0u;
    var high = total;
    while (low < high) {
      let middle = (low + high) >> 1u;
      let candidate = ${S?`vec2u(uniqueHigh[uniqueHighOffset + middle], uniqueLow[uniqueLowOffset + middle])`:`vec2u(0u, uniqueLow[uniqueLowOffset + middle])`};
      if (isKeyLess(candidate, key)) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
    if (low < total) {
      let candidate = ${S?`vec2u(uniqueHigh[uniqueHighOffset + low], uniqueLow[uniqueLowOffset + low])`:`vec2u(0u, uniqueLow[uniqueLowOffset + low])`};
      if (all(candidate == key)) {
        found = low;
      }
    }
  }
  leftUnique[leftUniqueOffset + index] = found;
  ${Z?`if (found != 0xffffffffu) {
    atomicMax(&uniqueMatched[uniqueMatchedOffset + found], 1u);
  }`:``}`,N));let ce=!!h.matched||m,le=!!h.rightRows||g.length>0,Q=h.matched??(ce?E(`matched`,C):void 0),$=h.rightRows??(le?E(`first-rows`,C):void 0);(Q||$||h.matchCounts)&&M.push(j(`left-rows`,[D(`leftUnique`,X),D(`uniqueStart`,J),...$?[D(`sortedRows`,z)]:[],...Q?[O(`matchedOut`,Q)]:[],...$?[O(`firstOut`,$)]:[],...h.matchCounts?[O(`countsOut`,h.matchCounts)]:[]],C,`let unique = leftUnique[leftUniqueOffset + index];
  let isMatched = unique != 0xffffffffu;
  ${Q?`matchedOut[matchedOutOffset + index] = select(0u, 1u, isMatched);`:``}
  var begin = 0u;
  var end = 0u;
  if (isMatched) {
    begin = uniqueStart[uniqueStartOffset + unique];
    end = uniqueStart[uniqueStartOffset + unique + 1u];
  }
  ${$?`firstOut[firstOutOffset + index] = select(0xffffffffu, sortedRows[sortedRowsOffset + begin], isMatched);`:``}
  ${h.matchCounts?`countsOut[countsOutOffset + index] = end - begin;`:``}`));for(let e=0;e<g.length;e+=A){let t=g.slice(e,e+A);M.push(j(`gather-${e}`,[O(`firstRows`,$),...t.flatMap((e,t)=>[D(`column${t}`,e.column),O(`out${t}`,e.output)])],C,`let row = firstRows[firstRowsOffset + index];
  let isMatched = row != 0xffffffffu;
  ${t.map((e,t)=>`out${t}[out${t}Offset + index] = select(${e.unmatchedValue===void 0?e.column.format===`float32`?`0x7fc00000u`:`0xffffffffu`:`${e.column.format===`float32`?new Uint32Array(Float32Array.of(e.unmatchedValue).buffer)[0]:e.unmatchedValue}u`}, column${t}[column${t}Offset + select(0u, row, isMatched)], isMatched);`).join(`
  `)}`))}for(let[o,s]of _.entries()){let c=`aggregate-${o}`,{operation:l,column:d}=s;if(l===`count-distinct`){M.push(...ie(e,{id:`${i}-${c}-distinct`,column:d,sortedRows:z,rowUnique:Y,leftUnique:X,output:s.output}));continue}let f=l===`sum`||l===`mean`,p=l===`mean`||l===`count`&&!!d||f&&a.scaleMode===`per-group`,m=l===`minimum`,h=l===`maximum`,g=f?E(`${c}-sum-words`,2*T):void 0,_=f?E(`${c}-sum-high-words`,T+(a.scaleMode===`per-group`?T:1)):void 0,v=f&&s.sums?r(e,`${i}-${c}-sums`,`uint32x2`,T):void 0,y=p?E(`${c}-counts`,T):void 0,b=m||h?E(`${c}-extremes`,T):void 0,x=`
const SUM_SCALE_INDEX: u32 = ${T}u;
const FIXED_POINT_HEADROOM_BITS: u32 = ${ne(T)}u;
${re}`;(g||v||y||b)&&(M.push(j(`${c}-clear`,[...g?[O(`sumWords`,g)]:[],..._?[O(`sumHighWords`,_)]:[],...v?[O(`sums`,v)]:[],...y?[O(`counts`,y)]:[],...b?[O(`extremes`,b)]:[]],T,`${g?`sumWords[sumWordsOffset + 2u * index] = 0u;
  sumWords[sumWordsOffset + 2u * index + 1u] = 0u;
  sumHighWords[sumHighWordsOffset + index] = 0u;
  ${a.scaleMode===`per-group`?`sumHighWords[sumHighWordsOffset + ${T}u + index] = 0u;`:`if (index == 0u) { sumHighWords[sumHighWordsOffset + ${T}u] = 0u; }`}`:``}
  ${v?`sums[sumsOffset + 2u * index] = 0u;
  sums[sumsOffset + 2u * index + 1u] = 0u;`:``}
  ${y?`counts[countsOffset + index] = 0u;`:``}
  ${b?`extremes[extremesOffset + index] = ${m?`0xffffffffu`:`0u`};`:``}`)),g&&M.push(u(e,{id:`${i}-${c}-sum-scale`,operation:w,variant:`${c}-sum-scale`,bindings:[D(`sortedRows`,z),D(`rowUnique`,Y),D(`values`,d,`f32`),k(`sumHighWords`,_),...a.scaleMode===`per-group`?[k(`counts`,y)]:[]],invocationCount:T,guardIndex:!1,workgroupSize:ae,declarations:`${x}
var<workgroup> workgroupExponentBits: atomic<u32>;`,body:a.scaleMode===`per-group`?`if (index < INVOCATION_COUNT) {
    let group = rowUnique[rowUniqueOffset + index];
    let value = values[valuesOffset + sortedRows[sortedRowsOffset + index]];
    if (group != 0xffffffffu && (bitcast<u32>(value) & 0x7fffffffu) < 0x7f800000u) {
      atomicAdd(&counts[countsOffset + group], 1u);
      atomicMax(&sumHighWords[sumHighWordsOffset + SUM_SCALE_INDEX + group], getFixedPointExponentBits(values[valuesOffset + sortedRows[sortedRowsOffset + index]]));
    }
  }`:`if (localInvocationIndex == 0u) {
    atomicStore(&workgroupExponentBits, 0u);
  }
  workgroupBarrier();
  if (index < INVOCATION_COUNT && rowUnique[rowUniqueOffset + index] != 0xffffffffu) {
    // 0 for zero and for non-finite values, which the accumulate pass skips.
    let exponentBits = getFixedPointExponentBits(
      values[valuesOffset + sortedRows[sortedRowsOffset + index]]
    );
    if (exponentBits != 0u) {
      atomicMax(&workgroupExponentBits, exponentBits);
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    let workgroupMaximum = atomicLoad(&workgroupExponentBits);
    if (workgroupMaximum != 0u) {
      atomicMax(&sumHighWords[sumHighWordsOffset + SUM_SCALE_INDEX], workgroupMaximum);
    }
  }`})),M.push(j(`${c}-accumulate`,[D(`sortedRows`,z),D(`rowUnique`,Y),D(`values`,d,`f32`),...g?[k(`sumWords`,g)]:[],..._?[k(`sumHighWords`,_)]:[],...v?[k(`sums`,v)]:[],...y?[k(`counts`,y)]:[],...b?[k(`extremes`,b)]:[]],T,`let unique = rowUnique[rowUniqueOffset + index];
  if (unique == 0xffffffffu) {
    return;
  }
  let value = values[valuesOffset + sortedRows[sortedRowsOffset + index]];
  if ((bitcast<u32>(value) & 0x7fffffffu) >= 0x7f800000u) {
    return;
  }
  ${y&&!(f&&a.scaleMode===`per-group`)?`atomicAdd(&counts[countsOffset + unique], 1u);`:``}
  ${g?`let unitExponent = getFixedPointUnitExponent(
    atomicLoad(&sumHighWords[sumHighWordsOffset + SUM_SCALE_INDEX${a.scaleMode===`per-group`?` + unique`:``}]),
    ${a.scaleMode===`per-group`?`firstLeadingBit(max(atomicLoad(&counts[countsOffset + unique]), 1u)) + 1u`:`FIXED_POINT_HEADROOM_BITS`}
  );
  addFixedPointToSumWords(unique, quantizeFixedPoint(value, unitExponent));`:``}
  ${v?`let scaled = cellScaleValue(value);
  let previous = atomicAdd(&sums[sumsOffset + 2u * unique], scaled.y);
  let carried = scaled.x + select(0u, 1u, previous + scaled.y < previous);
  if (carried != 0u) {
    atomicAdd(&sums[sumsOffset + 2u * unique + 1u], carried);
  }`:``}
  ${m?`atomicMin(&extremes[extremesOffset + unique], getOrderedKey(value));`:``}
  ${h?`atomicMax(&extremes[extremesOffset + unique], getOrderedKey(value));`:``}`,`${te(this.sumScale)}\n${ee}${g?`\n${x}\n
fn addFixedPointToSumWords(cell: u32, value: vec3<u32>) {
  let base = sumWordsOffset + cell * 2u;
  var lowCarry = 0u;
  if (value.x != 0u) {
    let oldLow = atomicAdd(&sumWords[base], value.x);
    lowCarry = select(0u, 1u, oldLow + value.x < oldLow);
  }
  let middleAddend = value.y + lowCarry;
  var middleCarry = select(0u, 1u, middleAddend < value.y);
  if (middleAddend != 0u) {
    let oldMiddle = atomicAdd(&sumWords[base + 1u], middleAddend);
    middleCarry = middleCarry + select(0u, 1u, oldMiddle + middleAddend < oldMiddle);
  }
  let highAddend = value.z + middleCarry;
  if (highAddend != 0u) {
    atomicAdd(&sumHighWords[sumHighWordsOffset + cell], highAddend);
  }
}`:``}`))),s.status?.sumOverflow&&M.push(...t(e,{id:`${i}-${c}-sum-overflow`,capacity:T,sumScale:this.sumScale,retainedGroups:Z,chunks:[{values:d,groups:Y,permutation:z}],output:s.status.sumOverflow}));let S=`let base = sumWordsOffset + 2u * unique;
  let totalWords = vec3<u32>(sumWords[base], sumWords[base + 1u], sumHighWords[sumHighWordsOffset + unique]);
  let unitExponent = getFixedPointUnitExponent(
    sumHighWords[sumHighWordsOffset + SUM_SCALE_INDEX${a.scaleMode===`per-group`?` + unique`:``}],
    ${a.scaleMode===`per-group`?`firstLeadingBit(max(counts[countsOffset + unique], 1u)) + 1u`:`FIXED_POINT_HEADROOM_BITS`}
  );
  let floatTotal = getFixedPointFloat(totalWords, unitExponent);`,A;A=l===`count`?y?`let value = f32(counts[countsOffset + unique]);`:`let value = f32(uniqueStart[uniqueStartOffset + unique + 1u] - uniqueStart[uniqueStartOffset + unique]);`:l===`sum`?`${S}
  let value = floatTotal;`:l===`mean`?`${S}
  let n = counts[countsOffset + unique];
  let value = getFiniteFixedPointMean(totalWords, unitExponent, n);`:`let key = extremes[extremesOffset + unique];
    let value = select(decodeOrderedKey(key), getNaN(), key == ${m?`0xffffffffu`:`0u`});`,l===`count`&&s.output.format===`uint32`&&(A=A.replace(`f32(`,`(`));let N=l===`count`&&!y;M.push(j(`${c}-finish`,[D(`leftUnique`,X),...N?[D(`uniqueStart`,J)]:[],...g?[D(`sumWords`,g)]:[],..._?[D(`sumHighWords`,_)]:[],...v?[D(`sums`,v)]:[],...y?[D(`counts`,y)]:[],...b?[D(`extremes`,b)]:[],O(`valueOut`,s.output,s.output.format===`uint32`?`u32`:`f32`),...s.sums?[O(`sumsOut`,s.sums)]:[]],C,`let unique = leftUnique[leftUniqueOffset + index];
  if (unique == 0xffffffffu) {
    valueOut[valueOutOffset + index] = ${l===`count`?s.output.format===`uint32`?`0u`:`0.0`:`getNaN()`};
    ${s.sums?`sumsOut[sumsOutOffset + 2u * index] = 0u;
    sumsOut[sumsOutOffset + 2u * index + 1u] = 0u;`:``}
    return;
  }
  ${v?`let total = vec2u(sums[sumsOffset + 2u * unique + 1u], sums[sumsOffset + 2u * unique]);`:``}
  ${A}
  valueOut[valueOutOffset + index] = value;
  ${s.sums?`sumsOut[sumsOutOffset + 2u * index] = total.y;
  sumsOut[sumsOutOffset + 2u * index + 1u] = total.x;`:``}`,`${ee}${g?`\n${x}`:``}${l===`mean`?`\n${n}`:``}`))}if(h.rightMatched&&Z&&M.push(j(`right-matched`,[D(`sortedRows`,z),D(`rowUnique`,Y),D(`uniqueMatched`,Z),O(`rightMatchedOut`,h.rightMatched)],T,`let unique = rowUnique[rowUniqueOffset + index];
  let isMatched = unique != 0xffffffffu && uniqueMatched[uniqueMatchedOffset + unique] != 0u;
  rightMatchedOut[rightMatchedOutOffset + sortedRows[sortedRowsOffset + index]] =
    select(0u, 1u, isMatched);`)),m&&h.rows&&Q){let t=E(`positions`,C),n=E(`matched-total`,1),r=h.rows.ids.length;M.push(...new o({id:`${i}-scan-matched`,input:Q,output:t,mode:`exclusive`}).getCommandNodes(e)),M.push(j(`compact`,[O(`matched`,Q),D(`positions`,t),O(`idsOut`,h.rows.ids),O(`totalOut`,n)],Math.max(C,r),`let last = LEFT_COUNT - 1u;
  let total = positions[positionsOffset + last] + matched[matchedOffset + last];
  if (index == 0u) {
    totalOut[totalOutOffset] = total;
  }
  if (index < LEFT_COUNT && matched[matchedOffset + index] != 0u) {
    let position = positions[positionsOffset + index];
    if (position < CAPACITY) {
      idsOut[idsOutOffset + position] = index;
    }
  }
  if (index < CAPACITY && index >= total) {
    idsOut[idsOutOffset + index] = 0xffffffffu;
  }`,`const LEFT_COUNT: u32 = ${C}u;\nconst CAPACITY: u32 = ${r}u;`)),M.push(l(e,{id:`${i}-publish`,operation:w,requiredCount:n,output:h.rows,candidateOverflowSources:h.rows.status.candidateOverflow&&a.rightTable?[a.rightTable.status.overflow,...a.rightTable.status.candidateOverflow?[a.rightTable.status.candidateOverflow]:[]]:[]}))}if(h.status){let e=a.rightTable?.status;M.push(j(`certify`,[...e?[D(`upstreamOverflow`,e.overflow),...e.candidateOverflow?[D(`upstreamCandidateOverflow`,e.candidateOverflow)]:[],...e.complete?[D(`upstreamComplete`,e.complete)]:[]]:[],O(`complete`,h.status.complete),...h.rows?[O(`localOverflow`,h.rows.status.overflow)]:[],...h.status.candidateOverflow?[O(`candidateOverflow`,h.status.candidateOverflow)]:[]],1,`let capacityLoss = ${e?`upstreamOverflow[upstreamOverflowOffset] != 0u${e.candidateOverflow?` || upstreamCandidateOverflow[upstreamCandidateOverflowOffset] != 0u`:``}`:`false`};
  let incomplete = capacityLoss${e?.complete?` || upstreamComplete[upstreamCompleteOffset] != 1u`:``}${h.rows?` || localOverflow[localOverflowOffset] != 0u`:``};
  complete[completeOffset] = select(1u, 0u, incomplete);
  ${h.status.candidateOverflow?`candidateOverflow[candidateOverflowOffset] = select(0u, 1u, capacityLoss);`:``}`))}return M}};export{I as t};