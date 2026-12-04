import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{a as i,i as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as o,D as s,N as c,O as l,_ as u,j as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as m}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{d as h,s as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as _}from"./dggs-DHUGOOTR.js";import{t as v}from"./s2-topology-wgsl-ByzVxuin.js";import{n as y}from"./define-run-CmSjKmXo.js";import{B as b,V as x}from"./pointer-overlay-BrluZLp7.js";import{Eg as S}from"./entry-preview-BpX85BBF.js";import{o as C}from"./kernels-dkC2Ti97.js";var w=65536,T=`
const REQUIRED_COUNT_WORD: u32 = 0u;
const APPROXIMATION_WORD: u32 = 1u;
const INPUT_INCOMPLETE_WORD: u32 = 2u;
const INVALID_COUNT_WORD: u32 = 3u;
`,E=`
${_.source}
${v}
${T}

override INPUT_CAPACITY: u32;
override MAXIMUM_CELL_COUNT: u32;
override MINIMUM_LEVEL: u32;
override EXTERIOR_MODE: u32;

struct S2CoveringQuartetMerge {
  cell: vec2u,
  prefixCount: u32,
  suffixStart: u32,
}

struct S2CoveringNormalization {
  cellCount: u32,
  invalidCount: u32,
}

fn readS2CoveringCell(row: u32) -> vec2u {
  let word = workingCellsOffset + row * 2u;
  return vec2u(workingCells[word + 1u], workingCells[word]);
}

fn writeS2CoveringCell(row: u32, cell: vec2u) {
  let word = workingCellsOffset + row * 2u;
  workingCells[word] = cell.y;
  workingCells[word + 1u] = cell.x;
}

// The half-open interval [cell - marker, cell + marker) contains precisely this cell's
// odd leaf IDs. Adjacent cells (including different faces) have disjoint intervals.
fn getS2CoveringMarker(cell: vec2u) -> vec2u {
  return dggs_u64_shift_left(vec2u(0u, 1u), dggs_u64_count_trailing_zeros(cell));
}

fn getS2CoveringStart(cell: vec2u) -> vec2u {
  return dggs_u64_subtract(cell, getS2CoveringMarker(cell));
}

fn getS2CoveringEnd(cell: vec2u) -> vec2u {
  return dggs_u64_add(cell, getS2CoveringMarker(cell));
}

fn mergeS2CoveringQuartets(
  cell: vec2u, prefixCount: u32, suffixStart: u32, suffixEnd: u32
) -> S2CoveringQuartetMerge {
  var merged = S2CoveringQuartetMerge(cell, prefixCount, suffixStart);
  for (var level = dggs_s2_get_level(cell); level > MINIMUM_LEVEL; level--) {
    let parent = cellTopologyS2GetParent(merged.cell, level - 1u);
    let leftCount = dggs_s2_get_child_position(merged.cell, level);
    let rightCount = 3u - leftCount;
    if (merged.prefixCount < leftCount || suffixEnd - merged.suffixStart < rightCount) { break; }
    var completeQuartet = true;
    for (var slot = 0u; slot < 4u; slot++) {
      if (slot == leftCount) { continue; }
      var sibling: vec2u;
      if (slot < leftCount) {
        sibling = readS2CoveringCell(merged.prefixCount - leftCount + slot);
      } else {
        sibling = readS2CoveringCell(merged.suffixStart + slot - leftCount - 1u);
      }
      if (!dggs_u64_equal(sibling, cellTopologyS2GetChild(parent, level, 1u, slot))) {
        completeQuartet = false;
        break;
      }
    }
    if (!completeQuartet) { break; }
    merged = S2CoveringQuartetMerge(
      parent, merged.prefixCount - leftCount, merged.suffixStart + rightCount
    );
  }
  return merged;
}

fn normalizeS2Covering(written: u32) -> S2CoveringNormalization {
  var cellCount = 0u;
  var invalidCount = 0u;
  for (var row = 0u; row < written; row++) {
    let inputRow = sortedRows[sortedRowsOffset + row];
    let word = inputCellsOffset + inputRow * 2u;
    let cell = vec2u(inputCells[word + 1u], inputCells[word]);
    if (!dggs_s2_is_valid_cell_id(cell) || dggs_s2_get_level(cell) < MINIMUM_LEVEL) {
      invalidCount++;
      continue;
    }

    // Center-ID order can place an ancestor after its left descendants. Pop that
    // covered suffix, or skip the new cell if the surviving top already contains it.
    let firstBoundary = getS2CoveringStart(cell);
    let lastBoundary = getS2CoveringEnd(cell);
    var covered = false;
    while (cellCount > 0u) {
      let previous = readS2CoveringCell(cellCount - 1u);
      let previousEnd = getS2CoveringEnd(previous);
      if (!dggs_u64_less(firstBoundary, previousEnd)) { break; }
      if (!dggs_u64_less(firstBoundary, getS2CoveringStart(previous)) &&
          !dggs_u64_less(previousEnd, lastBoundary)) {
        covered = true;
        break;
      }
      cellCount--;
    }
    if (covered) { continue; }

    let merged = mergeS2CoveringQuartets(cell, cellCount, 0u, 0u);
    writeS2CoveringCell(merged.prefixCount, merged.cell);
    cellCount = merged.prefixCount + 1u;
  }
  return S2CoveringNormalization(cellCount, invalidCount);
}

fn coarsenS2Covering(normalizedCount: u32) -> u32 {
  var cellCount = normalizedCount;
  for (var level = DGGS_S2_MAX_LEVEL; level > MINIMUM_LEVEL && cellCount > MAXIMUM_CELL_COUNT; level--) {
    let parentLevel = level - 1u;
    var readRow = 0u;
    var writeRow = 0u;
    while (readRow < cellCount) {
      let first = readS2CoveringCell(readRow);
      // [0, writeRow) and [readRow, cellCount) together are the current union.
      let liveCount = writeRow + (cellCount - readRow);
      if (liveCount > MAXIMUM_CELL_COUNT && dggs_s2_get_level(first) > parentLevel) {
        let parent = cellTopologyS2GetParent(first, parentLevel);
        let parentEnd = getS2CoveringEnd(parent);
        var groupEnd = readRow + 1u;
        while (groupEnd < cellCount) {
          if (dggs_u64_less(parentEnd, getS2CoveringEnd(readS2CoveringCell(groupEnd)))) { break; }
          groupEnd++;
        }
        if (groupEnd - readRow > 1u) {
          let merged = mergeS2CoveringQuartets(parent, writeRow, groupEnd, cellCount);
          readRow = merged.suffixStart;
          writeS2CoveringCell(merged.prefixCount, merged.cell);
          writeRow = merged.prefixCount + 1u;
          continue;
        }
      }
      readRow++;
      writeS2CoveringCell(writeRow, first);
      writeRow++;
    }
    cellCount = writeRow;
  }
  return cellCount;
}

fn writeS2CoveringResult(requiredCount: u32, approximation: u32, inputIncomplete: u32, invalidCount: u32) {
  resultWords[resultWordsOffset + REQUIRED_COUNT_WORD] = requiredCount;
  resultWords[resultWordsOffset + APPROXIMATION_WORD] = approximation;
  resultWords[resultWordsOffset + INPUT_INCOMPLETE_WORD] = inputIncomplete;
  resultWords[resultWordsOffset + INVALID_COUNT_WORD] = invalidCount;
}
`,D=`
  let written = inputCounts[inputCountsOffset];
  let required = inputCounts[inputCountsOffset + 1u];
  if (written > INPUT_CAPACITY || written != required || inputStatus[inputStatusOffset] != 0u) {
    writeS2CoveringResult(0u, 0u, 1u, 0u);
    return;
  }
  let normalized = normalizeS2Covering(written);
  if (normalized.invalidCount != 0u) {
    writeS2CoveringResult(0u, 0u, 0u, normalized.invalidCount);
    return;
  }
  var selectedCount = normalized.cellCount;
  if (EXTERIOR_MODE != 0u) { selectedCount = coarsenS2Covering(selectedCount); }
  writeS2CoveringResult(selectedCount, u32(selectedCount < normalized.cellCount), 0u, 0u);
`,O=4096,k=[`count`,`requiredCount`,`overflow`,`complete`,`approximation`,`inputIncomplete`,`invalidCount`];function A(t){let{id:n=`s2-covering-minimization`,inputCapacity:r,maximumCellCount:i,minimumLevel:a=0,mode:o}=t;return u(n,`inputCapacity`,r,1,O),u(n,`maximumCellCount`,i,0,w),u(n,`minimumLevel`,a,0,30),e(n,o===`interior`||o===`exterior`,`mode must be 'interior' or 'exterior'`),{id:n,inputCapacity:r,maximumCellCount:i,minimumLevel:a,mode:o}}var j=`GPUS2CoveringMinimization`,M=2*Uint32Array.BYTES_PER_ELEMENT;function N(e,t){let n=Math.ceil(Math.log2(e));return 2*(2+n*(n+1)/2)+4+Number(t>0)}function P(e,n){let{id:r,inputCapacity:a,maximumCellCount:c,minimumLevel:u,mode:d,input:f,output:p}=n;s(r,e,[p.cells]),i(e,r,{"input.cells":f.cells,"input.counts":f.counts,"input.status":f.status,"output.cells":c>0?p.cells:void 0,...Object.fromEntries(k.map(e=>[`output.status.${e}`,p.status[e]]))}),l(r,`storage bindings`,1+k.length,e.device.limits.maxStorageBuffersPerShaderStage);let _=Math.max(a*M,4*Uint32Array.BYTES_PER_ELEMENT);o(e.device,r,`minimization scratch`,_,`reduce inputCapacity (at most ${O})`);let v=t(e,`${r}-low-words`,`uint32`,a),y=t(e,`${r}-high-words`,`uint32`,a),b=t(e,`${r}-original-rows`,`uint32`,a),x=t(e,`${r}-working-cells`,`uint32x2`,a),S=t(e,`${r}-result-words`,`uint32`,4),C=g(e,{id:`${r}-prepare`,operation:j,variant:`prepare-sort-keys`,invocationCount:a,bindings:[h(`inputCells`,f.cells,`read`),h(`inputCounts`,f.counts,`read`),h(`lowWords`,v,`read_write`),h(`highWords`,y,`read_write`),h(`originalRows`,b,`read_write`)],body:`
  var lowWord = 0xffffffffu;
  var highWord = 0xffffffffu;
  if (index < inputCounts[inputCountsOffset]) {
    let word = inputCellsOffset + index * 2u;
    lowWord = inputCells[word];
    highWord = inputCells[word + 1u];
  }
  lowWords[lowWordsOffset + index] = lowWord;
  highWords[highWordsOffset + index] = highWord;
  originalRows[originalRowsOffset + index] = index;`}),w=m(e,{id:`${r}-order`,operation:j,indices:b,indicesAreIdentity:!0,keys:[{view:y},{view:v}],algorithm:`bitonic`}),A=g(e,{id:`${r}-minimize`,operation:j,variant:`ordered-minimization`,invocationCount:1,bindings:[h(`inputCells`,f.cells,`read`),h(`inputCounts`,f.counts,`read`),h(`inputStatus`,f.status,`read`),h(`sortedRows`,w.sortedIndices,`read`),h(`workingCells`,x,`read_write`),h(`resultWords`,S,`read_write`)],declarations:E,constants:{INPUT_CAPACITY:a,MAXIMUM_CELL_COUNT:c,MINIMUM_LEVEL:u,EXTERIOR_MODE:Number(d===`exterior`)},body:D}),N=g(e,{id:`${r}-publish-status`,operation:j,variant:`publish-status`,invocationCount:1,bindings:[h(`resultWords`,S,`read`),...k.map(e=>h(`${e}Out`,p.status[e],`read_write`))],declarations:`${T}\noverride MAXIMUM_CELL_COUNT: u32;`,constants:{MAXIMUM_CELL_COUNT:c},body:`
  let required = resultWords[resultWordsOffset + REQUIRED_COUNT_WORD];
  let inputIncomplete = resultWords[resultWordsOffset + INPUT_INCOMPLETE_WORD];
  let invalidCount = resultWords[resultWordsOffset + INVALID_COUNT_WORD];
  let overflow = required > MAXIMUM_CELL_COUNT;
  countOut[countOutOffset] = min(required, MAXIMUM_CELL_COUNT);
  requiredCountOut[requiredCountOutOffset] = required;
  overflowOut[overflowOutOffset] = u32(overflow);
  completeOut[completeOutOffset] = u32(!overflow && inputIncomplete == 0u && invalidCount == 0u);
  approximationOut[approximationOutOffset] = resultWords[resultWordsOffset + APPROXIMATION_WORD];
  inputIncompleteOut[inputIncompleteOutOffset] = inputIncomplete;
  invalidCountOut[invalidCountOutOffset] = invalidCount;`}),P=[C,...w.nodes,A,N];return c>0&&P.push(g(e,{id:`${r}-publish-cells`,operation:j,variant:`publish-cells`,invocationCount:c,bindings:[h(`resultWords`,S,`read`),h(`workingCells`,x,`read`),h(`outputCells`,p.cells,`read_write`)],declarations:T,body:`
  let count = resultWords[resultWordsOffset + REQUIRED_COUNT_WORD];
  let outputWord = outputCellsOffset + index * 2u;
  var words = vec2u(0u);
  if (index < count) {
    let sourceWord = workingCellsOffset + index * 2u;
    words = vec2u(workingCells[sourceWord], workingCells[sourceWord + 1u]);
  }
  outputCells[outputWord] = words.x;
  outputCells[outputWord + 1u] = words.y;`})),P}var F=class{id;estimatedCommandNodeCount;props;constructor(t){let i=n(t,[`id`,`inputCapacity`,`maximumCellCount`,`minimumLevel`,`mode`,`input`,`output`]),o=A(i),{id:s,inputCapacity:l,maximumCellCount:u}=o;e(s,i.input!=null&&typeof i.input==`object`,`input must contain cells, counts and status`),e(s,i.output!=null&&typeof i.output==`object`,`output must contain cells and status`);let m=n(i.input,[`cells`,`counts`,`status`]),h=n(i.output,[`cells`,`status`]);e(s,h.status!=null&&typeof h.status==`object`,`output.status must contain seven scalar views`);let g=r(s,h.status,k);for(let[e,t,n,r]of[[`input.cells`,m.cells,`uint32x2`,l],[`input.counts`,m.counts,`uint32x2`,1],[`input.status`,m.status,`uint32`,1],[`output.cells`,h.cells,`uint32x2`,u]])d(t,[n],`${s} ${e}`),c(s,e,t,r);for(let e of k){let t=`output.status.${e}`;d(g[e],[`uint32`],`${s} ${t}`),c(s,t,g[e],1)}let _=Object.fromEntries(k.map(e=>[`output.status.${e}`,g[e]])),v={"output.cells":u>0?h.cells:void 0,..._};a(s,_,{strictAlignedBindings:!0}),a(s,v,{separateDispatches:!0}),p(s,v,{"input.cells":m.cells,"input.counts":m.counts,"input.status":m.status}),this.id=s,this.estimatedCommandNodeCount=N(l,u),f(s,this.estimatedCommandNodeCount),this.props=Object.freeze({...o,input:m,output:Object.freeze({cells:h.cells,status:g})})}getCommandNodes(e){return P(e,this.props)}},I=16,L=8,R=[0,2,5],z=.08,B=.8;function V(e,t,n){return e*2**29+(2*n+1)*2**(28-2*t)}var H=Uint32Array.of(0,V(5,2,14),0,V(0,1,2),0,V(2,2,2),0,V(0,1,0),0,V(5,2,12),0,V(2,2,0)),U=y({parameters:S,rebuildOn:[`maximumCellCount`,`mode`],caption:`Three S2 faces in Hilbert index order. Blue retains input coverage, gold adds coverage, and muted blue marks omitted input.`,createInputs:({world:e})=>{let t=new Uint32Array(256),n=new Float32Array(512);for(let[e,r]of R.entries())for(let i=0;i<16;i++){let a=2+Math.floor(i/4),o=1+e*5+i%4,s=a*I+o,c=r===0&&(i<4||i>=8&&i<12)||r===2&&(i===0||i===2)||r===5&&(i===12||i===14);t.set([V(r,2,i),Number(c)],s*2),n.set(c?[.12,.19,.25,.7]:[.03,.05,.08,.2],s*4)}return{grid:t,context:n,bounds:[0,0,e.width,e.height]}},build(e,t,n){let r=H.length/2,i=n.maximumCellCount,a=e.allocate(`minimized-cells`,`uint32x2`,i),o=e.allocate(`count`,`uint32`,1),s=e.allocate(`overflow`,`uint32`,1),c=Uint32Array.of(r,r);e.graph.add(new F({mode:n.mode===0?`exterior`:`interior`,inputCapacity:r,maximumCellCount:i,input:{cells:e.upload(`input-cells`,`uint32x2`,H).view,counts:e.upload(`input-counts`,`uint32x2`,c).view,status:e.upload(`producer-status`,`uint32`,Uint32Array.of(0)).view},output:{cells:a.view,status:{count:o.view,requiredCount:e.allocate(`required-count`,`uint32`,1).view,overflow:s.view,complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view,inputIncomplete:e.allocate(`input-incomplete`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view}}}));let l=e.allocate(`coverage-colors`,`float32x4`,128),u=e.upload(`display-cells`,`uint32x2`,t.grid);return C(e,{id:`display-s2-coverage`,invocationCount:128,bindings:[{name:`displayCells`,buffer:u,access:`read`},{name:`minimizedCells`,buffer:a,access:`read`},{name:`publishedCount`,buffer:o,access:`read`},{name:`colors`,buffer:l,access:`read_write`}],body:`
  let displayBase = displayCellsOffset + index * 2u;
  let leafWord = displayCells[displayBase];
  let wasCovered = displayCells[displayBase + 1u] == 1u;
  var color = vec4<f32>(0.0);
  if (leafWord != 0u) {
    for (var cellIndex = 0u; cellIndex < publishedCount[publishedCountOffset]; cellIndex++) {
      let highWord = minimizedCells[minimizedCellsOffset + cellIndex * 2u + 1u];
      let marker = 1u << countTrailingZeros(highWord);
      if (leafWord > highWord - marker && leafWord < highWord + marker) {
        color = select(vec4<f32>(${B}, 0.42, 0.04, 1.0),
                       vec4<f32>(${z}, 0.32, 0.71, 1.0), wasCovered);
        break;
      }
    }
  }
  let colorBase = colorsOffset + index * 4u;
  colors[colorBase] = color.r;
  colors[colorBase + 1u] = color.g;
  colors[colorBase + 2u] = color.b;
  colors[colorBase + 3u] = color.a;`}),{outputs:{colors:l,count:o,overflow:s,context:e.upload(`input-coverage`,`float32x4`,t.context)}}},interaction:{kind:`probe`,hint:`inspect a cell`,rest:[.41,.3125],resolve(e,{inputs:t,outputs:n,peek:r}){let{column:i,row:a,index:o}=b(I,L,t.bounds,e.x,e.y),s=r(n.colors),c=r(n.count)?.[0],l=r(n.overflow)?.[0];if(!t.grid[o*2])return{readout:c===void 0?`Reading cover…`:`${c} cells${l?` · overflow`:``}`};let u=R[Math.floor((i-1)/5)],d=t.grid[o*2+1]===1?[`omitted`,`retained`]:[`empty`,`added`],f=s?d[Number(s[o*4+3]>0)]:`reading cover…`;return{glyphs:[{shape:`crosshair`,at:x(I,L,t.bounds,i,a)}],readout:`Face ${u} · ${f}`}}},draw:({outputs:e})=>[{layer:`image`,context:!0,colors:e.context,columns:I,rows:L},{layer:`image`,colors:e.colors,columns:I,rows:L}]});export{U as default};