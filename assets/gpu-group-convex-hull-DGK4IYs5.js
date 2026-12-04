import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./geometry-output-destinations-D4w2Li4k.js";import{c as n,d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{n as a,t as o}from"./partition-provenance-DvIAbKph.js";import{b as s}from"./spatial-context-DmS4L1rK.js";import{t as c}from"./gpu-reduction-3lRYdrui.js";import{t as l}from"./gpu-scan-DYqXBYCv.js";import{t as u}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{s as d,t as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as p}from"./sorted-segment-sums-CXGMYNg_.js";import{n as m}from"./sorted-segment-offsets-CEdZBaHs.js";import{C as h,_ as g,j as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{o as b}from"./wgsl-common-BKrfDSni.js";var x=`GPUGroupConvexHull`,S=2**24-1,C=29,w=30,T=8192,E=256,D=8,O=65536,k=256,A=16,j=256,M=2**C,N=2;function ee(e,t,n,r,i=n>=T?N:0,a=r<=O){for(let[o,s]of[[`hull row scratch`,n],[`hull offsets`,r+1],[`hull chain scratch`,n+r],[`hull prefilter scratch`,i>0?2*n+2:0],[`hull extreme scratch`,a?16*r:0],[`hull sort scratch`,n<=256?2**Math.ceil(Math.log2(Math.max(n,1))):n]])s!==0&&h(e,t,o,s*4,`reduce positions rows or groupCount`)}var P=1,F=2;function I(e){let t=i(e,[`id`,`spatialContext`,`positions`,`labels`,`labelsComplete`,`groupCount`,`noiseLabel`,`maximumVerticesPerGroup`,`vertexCapacity`,`prefilterLevels`,`extremePointFilter`,`output`]),r=i(t.output,[`labelsComplete`,`precisionLimited`,`vertexIndices`,`vertexPositions`,`offsets`,`counts`,`sizes`,`status`]);return Object.freeze({...t,...t.spatialContext?{spatialContext:n(t.spatialContext)}:{},output:Object.freeze({...r,...r.status?{status:i(r.status,[`overflow`,`groupOverflow`,`vertexOverflow`])}:{}})})}var L=class{id;partitionProvenance;props;spatialContext;groupCount;prefilterLevels;extremePointFilter;constructor(n){let r=I(n);this.id=r.id??`group-convex-hull`,this.props=r,this.partitionProvenance=o(this.id,r.labelsComplete,r.output.labelsComplete),this.spatialContext=s(this.id,r.spatialContext);let{id:i}=this,{output:a}=r;_(r.positions,[`float32x2`],`${i} positions`);let c=r.positions.length;if(c<1)throw Error(`${i} needs at least one row`);if(c>S)throw Error(`${i} supports fewer than 2^24 rows`);if(_(r.labels,[`uint32`],`${i} labels`),r.labels.length!==c)throw Error(`${i} labels length must equal positions length`);if(this.groupCount=r.groupCount,g(i,`groupCount`,this.groupCount,1,S),r.noiseLabel!==void 0&&g(i,`noiseLabel`,r.noiseLabel,0),g(i,`maximumVerticesPerGroup`,r.maximumVerticesPerGroup,3),g(i,`vertexCapacity`,r.vertexCapacity),this.prefilterLevels=r.prefilterLevels??(c>=T?N:0),g(i,`prefilterLevels`,this.prefilterLevels,0,4),this.extremePointFilter=r.extremePointFilter??this.groupCount<=O,this.extremePointFilter&&this.groupCount>O)throw Error(`${i} extremePointFilter supports at most ${O} groups`);let l=this.groupCount,u=[[`labelsComplete`,a.labelsComplete,[`uint32`],1],[`vertexIndices`,a.vertexIndices,[`uint32`],r.vertexCapacity],[`vertexPositions`,a.vertexPositions,[`float32x2`],r.vertexCapacity],[`offsets`,a.offsets,[`uint32`],l+1],[`counts`,a.counts,[`uint32`],l],[`sizes`,a.sizes,[`uint32`],l],[`precisionLimited`,a.precisionLimited,[`uint32`],l],[`status.overflow`,a.status.overflow,[`uint32`],1],[`status.groupOverflow`,a.status.groupOverflow,[`uint32`],1],[`status.vertexOverflow`,a.status.vertexOverflow,[`uint32`],1]];for(let[t,n,r,a]of u)n&&(_(n,r,`${i} output.${t}`),e(i,n.length>=a,`output.${t} must hold at least ${a} rows`));for(let e of[`labelsComplete`,`precisionLimited`])t(i,e,a[e],Object.fromEntries(u.filter(([t])=>t!==e).map(([e,t])=>[e,t])));for(let[t,n]of Object.entries(a.status))if(n)for(let[r,a]of u){if(!a||r===`status.${t}`)continue;let o=n.buffer===a.buffer&&n.byteOffset<a.byteOffset+a.length*a.rowByteLength&&a.byteOffset<n.byteOffset+n.length*n.rowByteLength;e(i,!o,`output.status.${t} must not overlap output.${r}`)}v(i,u.map(([,e])=>e),[r.positions,r.labels,r.labelsComplete])}getCommandNodes(e){let{props:t,id:n,groupCount:i}=this,{output:o,positions:s,labels:h,maximumVerticesPerGroup:g,vertexCapacity:_}=t,{status:v,...S}=o;y(e,n,{positions:s,labels:h,...S,...Object.fromEntries(Object.entries(v).map(([e,t])=>[`status.${e}`,t]))}),ee(e.device,n,s.length,i,this.prefilterLevels,this.extremePointFilter);let C=s.length,T=(t,i)=>r(e,`${n}-${t}`,`float32`,i),D=(t,i)=>r(e,`${n}-${t}`,`uint32`,i),O=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),k=(e,t,n=`f32`)=>({name:e,view:t,type:n,access:`read_write`}),A=(t,r,a,o,s=``)=>d(e,{id:`${n}-${t}`,operation:x,variant:t,bindings:a,invocationCount:r,declarations:`const GROUP_COUNT: u32 = ${i}u;\n${s}`,body:o}),j=a(e,n,t.labelsComplete,o.labelsComplete),M=D(`group-keys`,C),N=D(`valid-flags`,C),I=T(`xs`,C),L=T(`ys`,C),R=D(`row-indices`,C),te=t.noiseLabel!==void 0&&t.noiseLabel<i?`valid = valid && label != ${t.noiseLabel}u;`:``;j.push(A(`keys`,C,[O(`positions`,s,`f32`),O(`labels`,h,`u32`),k(`groupKeys`,M,`u32`),k(`validFlags`,N,`u32`),k(`xs`,I),k(`ys`,L),k(`rowIndices`,R,`u32`)],`let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let label = labels[labelsOffset + index];
  var valid = (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u && (bitcast<u32>(y) & 0x7f800000u) != 0x7f800000u;
  valid = valid && label < GROUP_COUNT;
  ${te}
  groupKeys[groupKeysOffset + index] = select(GROUP_COUNT, label, valid);
  validFlags[validFlagsOffset + index] = select(0u, 1u, valid);
  xs[xsOffset + index] = select(0.0, x, valid);
  ys[ysOffset + index] = select(0.0, y, valid);
  rowIndices[rowIndicesOffset + index] = index;`));let B=T(`extent-x`,2),V=T(`extent-y`,2),H=T(`lattice`,3);j.push(...new c({id:`${n}-extent-x`,input:I,mask:N,output:B,operation:`extent`}).getCommandNodes(e),...new c({id:`${n}-extent-y`,input:L,mask:N,output:V,operation:`extent`}).getCommandNodes(e),A(`lattice`,1,[O(`extentX`,B,`f32`),O(`extentY`,V,`f32`),k(`lattice`,H)],`let width = extentX[extentXOffset + 1u] - extentX[extentXOffset];
  let height = extentY[extentYOffset + 1u] - extentY[extentYOffset];
  let extent = max(width, height);
  var exponent = i32((bitcast<u32>(extent) >> 23u) & 255u) - 127;
  exponent = max(exponent, -99);
  let scale = bitcast<f32>(u32(127 + 28 - exponent) << 23u);
  lattice[latticeOffset] = extentX[extentXOffset];
  lattice[latticeOffset + 1u] = extentY[extentYOffset];
  lattice[latticeOffset + 2u] = select(scale, 1.0, !(extent > 0.0));`));let U=D(`lattice-x`,C),W=D(`lattice-y`,C);j.push(A(`quantize`,C,[O(`xs`,I,`f32`),O(`ys`,L,`f32`),O(`validFlags`,N,`u32`),O(`lattice`,H,`f32`),k(`latticeX`,U,`u32`),k(`latticeY`,W,`u32`)],`let isValid = validFlags[validFlagsOffset + index] != 0u;
  let scale = lattice[latticeOffset + 2u];
  // Nearest lattice point from the exact fraction: d * scale + 0.5 is a tie in f32 for odd
  // values from 2^23, which would move a point that is already on the lattice by one step.
  let scaled = vec2f(
    xs[xsOffset + index] - lattice[latticeOffset],
    ys[ysOffset + index] - lattice[latticeOffset + 1u]
  ) * scale;
  let lower = floor(scaled);
  let nearest = lower + step(vec2f(0.5), scaled - lower);
  latticeX[latticeXOffset + index] = select(0u, u32(nearest.x), isValid);
  latticeY[latticeYOffset + index] = select(0u, u32(nearest.y), isValid);`)),o.precisionLimited&&j.push(f(e,{id:`${n}-clear-precision`,operation:x,view:o.precisionLimited,type:`u32`,value:`0u`}),A(`source-precision`,C,[O(`xs`,I,`f32`),O(`ys`,L,`f32`),O(`validFlags`,N,`u32`),O(`groupKeys`,M,`u32`),O(`lattice`,H,`f32`),k(`precisionLimited`,o.precisionLimited,`atomic<u32>`)],`if (validFlags[validFlagsOffset + index] != 0u) {
  let source = vec2f(xs[xsOffset + index], ys[ysOffset + index]);
  let origin = vec2f(lattice[latticeOffset], lattice[latticeOffset + 1u]);
  let scale = lattice[latticeOffset + 2u];
  let scaled = (source - origin) * scale;
  let lower = floor(scaled);
  let nearest = lower + step(vec2f(0.5), scaled - lower);
  let restored = nearest / scale + origin;
  if (any(restored != source)) {
    atomicOr(&precisionLimited[precisionLimitedOffset + groupKeys[groupKeysOffset + index]], 1u);
  }
}`));let G=M;this.extremePointFilter&&(G=D(`filtered-group-keys`,C),j.push(...this.getExtremePointFilterNodes(e,{rows:C,groupKeys:M,latticeX:U,latticeY:W,filteredGroupKeys:G})));let K=u(e,{id:`${n}-sort`,operation:x,indices:R,indicesAreIdentity:!0,keys:[{view:G,keyBits:p(i)},{view:U,keyBits:w},{view:W,keyBits:w}]});j.push(...K.nodes);let q=K.sortedPrimaryKeys,ne=K.sortedIndices,re=D(`segment-offsets`,i+1);j.push(...m(e,{id:n,operation:x,groupCount:i,sortedGroupKeys:q,segmentOffsets:re}));let ie=D(`sorted-lattice-x`,C),ae=D(`sorted-lattice-y`,C);j.push(A(`gather-lattice`,C,[O(`permutation`,ne,`u32`),O(`latticeX`,U,`u32`),O(`latticeY`,W,`u32`),k(`sortedLatticeX`,ie,`u32`),k(`sortedLatticeY`,ae,`u32`)],`let row = permutation[permutationOffset + index];
  sortedLatticeX[sortedLatticeXOffset + index] = latticeX[latticeXOffset + row];
  sortedLatticeY[sortedLatticeYOffset + index] = latticeY[latticeYOffset + row];`));let J=re,Y=ie,X=ae,Z=ne;for(let t=0;t<this.prefilterLevels;t++){let r=`prefilter${t}`,a=Math.ceil(C/E),o=D(`${r}-survivor-flags`,C),s=D(`${r}-survivor-offsets`,C),c=D(`${r}-scratch`,2*C+2),u=D(`${r}-compact-offsets`,i+1),d=t===0?[O(`groupKeys`,q,`u32`)]:[O(`groupOffsets`,J,`u32`)],f=t===0?`${C}u`:`groupOffsets[groupOffsetsOffset + GROUP_COUNT]`,p=t===0?`let key = groupKeys[groupKeysOffset + runBegin];
    // The excluded-row run is last in sorted order: skip it whole instead of walking it.
    var runEnd = chunkEnd;
    if (key < GROUP_COUNT) {
      runEnd = runBegin + 1u;
      while (runEnd < chunkEnd && groupKeys[groupKeysOffset + runEnd] == key) {
        runEnd++;
      }
    }`:`let key = findGroup(runBegin);
    let runEnd = min(chunkEnd, groupOffsets[groupOffsetsOffset + key + 1u]);`;j.push(A(r,a,[...d,O(`latticeX`,Y,`u32`),O(`latticeY`,X,`u32`),k(`flags`,o,`u32`),k(`scratch`,c,`u32`)],`let chunkStart = index * ${E}u;
  let slotEnd = min(chunkStart + ${E}u, ${C}u);
  for (var row = chunkStart; row < slotEnd; row++) {
    flags[flagsOffset + row] = 0u;
  }
  let chunkEnd = min(slotEnd, ${f});
  var runBegin = chunkStart;
  while (runBegin < chunkEnd) {
    ${p}
    if (key < GROUP_COUNT) {
      let begin = runBegin;
      let base = 2u * begin;
      var lastRep = runEnd - 1u;
      while (!isRepresentative(lastRep, begin)) {
        lastRep = lastRep - 1u;
      }
      if (lastRep == begin) {
        flags[flagsOffset + begin] = 1u;
      } else {
        var count = 0u;
        for (var row = begin; row <= lastRep; row++) {
          if (!isRepresentative(row, begin)) {
            continue;
          }
          while (count >= 2u && orientation(scratch[scratchOffset + base + count - 2u], scratch[scratchOffset + base + count - 1u], row) <= 0) {
            count = count - 1u;
          }
          scratch[scratchOffset + base + count] = row;
          count = count + 1u;
        }
        let lowerCount = count + 1u;
        var back = lastRep;
        while (back > begin) {
          back = back - 1u;
          if (!isRepresentative(back, begin)) {
            continue;
          }
          while (count >= lowerCount && orientation(scratch[scratchOffset + base + count - 2u], scratch[scratchOffset + base + count - 1u], back) <= 0) {
            count = count - 1u;
          }
          scratch[scratchOffset + base + count] = back;
          count = count + 1u;
        }
        for (var vertex = 0u; vertex + 1u < count; vertex++) {
          flags[flagsOffset + scratch[scratchOffset + base + vertex]] = 1u;
        }
      }
    }
    runBegin = runEnd;
  }`,t===0?z:`${z}
// Largest group whose offset is at or before the row (skips empty groups).
fn findGroup(row: u32) -> u32 {
  var low = 0u;
  var high = GROUP_COUNT;
  while (low < high) {
    let middle = (low + high + 1u) >> 1u;
    if (groupOffsets[groupOffsetsOffset + middle] <= row) {
      low = middle;
    } else {
      high = middle - 1u;
    }
  }
  return low;
}`),...new l({id:`${n}-${r}-scan`,input:o,output:s,mode:`exclusive`}).getCommandNodes(e),A(`${r}-offsets`,i+1,[O(`segmentOffsets`,J,`u32`),O(`flags`,o,`u32`),O(`survivorOffsets`,s,`u32`),k(`compactOffsets`,u,`u32`)],`let begin = segmentOffsets[segmentOffsetsOffset + index];
  let total = survivorOffsets[survivorOffsetsOffset + ${C-1}u] + flags[flagsOffset + ${C-1}u];
  compactOffsets[compactOffsetsOffset + index] = select(survivorOffsets[survivorOffsetsOffset + min(begin, ${C-1}u)], total, begin >= ${C}u);`));let m=D(`${r}-lattice-x`,C),h=D(`${r}-lattice-y`,C),g=D(`${r}-permutation`,C);j.push(A(`${r}-compact`,C,[O(`flags`,o,`u32`),O(`survivorOffsets`,s,`u32`),O(`permutation`,Z,`u32`),O(`latticeX`,Y,`u32`),O(`latticeY`,X,`u32`),k(`compactLatticeX`,m,`u32`),k(`compactLatticeY`,h,`u32`),k(`compactPermutation`,g,`u32`)],`if (flags[flagsOffset + index] != 0u) {
    let slot = survivorOffsets[survivorOffsetsOffset + index];
    compactLatticeX[compactLatticeXOffset + slot] = latticeX[latticeXOffset + index];
    compactLatticeY[compactLatticeYOffset + slot] = latticeY[latticeYOffset + index];
    compactPermutation[compactPermutationOffset + slot] = permutation[permutationOffset + index];
  }`)),Y=m,X=h,Z=g,J=u}let oe=D(`chain-scratch`,C+i),se=o.sizes??D(`true-sizes`,i);j.push(A(`chain`,i,[O(`segmentOffsets`,J,`u32`),O(`latticeX`,Y,`u32`),O(`latticeY`,X,`u32`),k(`scratch`,oe,`u32`),k(`sizes`,se,`u32`)],`let begin = segmentOffsets[segmentOffsetsOffset + index];
  let end = segmentOffsets[segmentOffsetsOffset + index + 1u];
  let base = begin + index;
  if (end == begin) {
    sizes[sizesOffset + index] = 0u;
    return;
  }
  var lastRep = end - 1u;
  while (!isRepresentative(lastRep, begin)) {
    lastRep = lastRep - 1u;
  }
  if (lastRep == begin) {
    scratch[scratchOffset + base] = begin;
    sizes[sizesOffset + index] = 1u;
    return;
  }
  var count = 0u;
  for (var row = begin; row <= lastRep; row++) {
    if (!isRepresentative(row, begin)) {
      continue;
    }
    while (count >= 2u && orientation(scratch[scratchOffset + base + count - 2u], scratch[scratchOffset + base + count - 1u], row) <= 0) {
      count = count - 1u;
    }
    scratch[scratchOffset + base + count] = row;
    count = count + 1u;
  }
  let lowerCount = count + 1u;
  var row = lastRep;
  while (row > begin) {
    row = row - 1u;
    if (!isRepresentative(row, begin)) {
      continue;
    }
    while (count >= lowerCount && orientation(scratch[scratchOffset + base + count - 2u], scratch[scratchOffset + base + count - 1u], row) <= 0) {
      count = count - 1u;
    }
    scratch[scratchOffset + base + count] = row;
    count = count + 1u;
  }
  sizes[sizesOffset + index] = count - 1u;`,z));let Q=D(`eligible-sizes`,i),$=D(`overflow-flags`,1);return j.push(f(e,{id:`${n}-zero-overflow`,operation:x,view:$,type:`u32`,value:`0u`,componentCount:1}),A(`eligible`,i,[O(`sizes`,se,`u32`),k(`eligible`,Q,`u32`),k(`overflow`,$,`atomic<u32>`)],`let size = sizes[sizesOffset + index];
  let isEligible = size <= ${g}u;
  eligible[eligibleOffset + index] = select(0u, size, isEligible);
  if (!isEligible) {
    atomicOr(&overflow[overflowOffset], ${P}u);
  }`),...new l({id:`${n}-offset-scan`,input:Q,output:o.offsets,mode:`exclusive`}).getCommandNodes(e),A(`offset-total`,1,[O(`eligible`,Q,`u32`),k(`offsets`,o.offsets,`u32`)],`offsets[offsetsOffset + ${i}u] =
    offsets[offsetsOffset + ${i-1}u] + eligible[eligibleOffset + ${i-1}u];`),f(e,{id:`${n}-fill-indices`,operation:x,view:o.vertexIndices,type:`u32`,value:`0xffffffffu`,componentCount:_}),A(`emit`,i,[O(`segmentOffsets`,J,`u32`),O(`offsets`,o.offsets,`u32`),O(`eligible`,Q,`u32`),O(`scratch`,oe,`u32`),O(`permutation`,Z,`u32`),k(`vertexIndices`,o.vertexIndices,`u32`),k(`counts`,o.counts,`u32`),k(`overflow`,$,`atomic<u32>`)],`let size = eligible[eligibleOffset + index];
  let offset = offsets[offsetsOffset + index];
  let base = segmentOffsets[segmentOffsetsOffset + index] + index;
  var emitted = 0u;
  if (size > 0u) {
    if (offset + size > ${_}u) {
      atomicOr(&overflow[overflowOffset], ${F}u);
    } else {
      emitted = size;
      for (var vertex = 0u; vertex < size; vertex++) {
        vertexIndices[vertexIndicesOffset + offset + vertex] = permutation[permutationOffset + scratch[scratchOffset + base + vertex]];
      }
    }
  }
  counts[countsOffset + index] = emitted;`)),j.push(A(`publish-status`,1,[O(`flags`,$,`u32`),k(`overflow`,o.status.overflow,`u32`),...o.status.groupOverflow?[k(`groupOverflow`,o.status.groupOverflow,`u32`)]:[],...o.status.vertexOverflow?[k(`vertexOverflow`,o.status.vertexOverflow,`u32`)]:[]],`let failures = flags[flagsOffset];
  overflow[overflowOffset] = select(0u, 1u, failures != 0u);
  ${o.status.groupOverflow?`groupOverflow[groupOverflowOffset] = select(0u, 1u, (failures & ${P}u) != 0u);`:``}
  ${o.status.vertexOverflow?`vertexOverflow[vertexOverflowOffset] = select(0u, 1u, (failures & ${F}u) != 0u);`:``}`)),o.vertexPositions&&j.push(A(`vertex-positions`,_,[O(`vertexIndices`,o.vertexIndices,`u32`),O(`positions`,s,`f32`),k(`vertexPositions`,o.vertexPositions)],`let row = vertexIndices[vertexIndicesOffset + index];
  let isEmpty = row == 0xffffffffu;
  let nan = getQuietNaN(index);
  vertexPositions[vertexPositionsOffset + index * 2u] = select(positions[positionsOffset + row * 2u], nan, isEmpty);
  vertexPositions[vertexPositionsOffset + index * 2u + 1u] = select(positions[positionsOffset + row * 2u + 1u], nan, isEmpty);`,b)),j}getExtremePointFilterNodes(e,t){let{id:n,groupCount:i}=this,{rows:a,groupKeys:o,latticeX:s,latticeY:c,filteredGroupKeys:l}=t,u=i*D,p=r(e,`${n}-extreme-values`,`uint32`,u),m=r(e,`${n}-extreme-ties`,`uint32`,u),h=r(e,`${n}-octagon`,`uint32`,2*u),g=(e,t,n=`u32`,r=`read`)=>({name:e,view:t,type:n,access:r}),_=i<=k,v=`const GROUP_COUNT: u32 = ${i}u;
const LATTICE_BIAS: u32 = ${M}u;`,y=(t,r,i,l)=>{let f=`let group = groupKeys[groupKeysOffset + row];
    if (group < GROUP_COUNT) {
      let x = latticeX[latticeXOffset + row];
      let y = latticeY[latticeYOffset + row];
      let sum = x + y;
      let difference = x + LATTICE_BIAS - y;
      let base = group * ${D}u;
      ${l((e,t)=>_?`atomicMin(&localTable[${e}], ${t});`:`atomicMin(&table[tableOffset + ${e}], ${t});`)}
    }`,p=[g(`groupKeys`,o),g(`latticeX`,s),g(`latticeY`,c),...i,g(`table`,r,`atomic<u32>`,`read_write`)];if(!_)return d(e,{id:`${n}-${t}`,operation:x,variant:t,bindings:p,invocationCount:a,declarations:v,body:`let row = index;
  ${f}`});let m=Math.ceil(a/A),h=Math.ceil(m/j)*j;return d(e,{id:`${n}-${t}`,operation:x,variant:t,bindings:p,invocationCount:m,workgroupSize:j,guardIndex:!1,declarations:`${v}
const TABLE_LENGTH: u32 = ${u}u;
var<workgroup> localTable: array<atomic<u32>, ${u}>;`,body:`for (var slot = localInvocationIndex; slot < TABLE_LENGTH; slot += ${j}u) {
    atomicStore(&localTable[slot], 0xffffffffu);
  }
  workgroupBarrier();
  for (var rowStep = 0u; rowStep < ${A}u; rowStep++) {
    let row = index + rowStep * ${h}u;
    if (row < ${a}u) {
    ${f}
    }
  }
  workgroupBarrier();
  for (var slot = localInvocationIndex; slot < TABLE_LENGTH; slot += ${j}u) {
    let value = atomicLoad(&localTable[slot]);
    if (value != 0xffffffffu) {
      atomicMin(&table[tableOffset + slot], value);
    }
  }`})},b=(t,r)=>f(e,{id:`${n}-fill-${t}`,operation:x,view:r,type:`u32`,value:`0xffffffffu`,componentCount:u}),S=`let minX = values[valuesOffset + base];
      let maxX = ~values[valuesOffset + base + 1u];
      let minY = values[valuesOffset + base + 2u];
      let maxY = ~values[valuesOffset + base + 3u];
      let minSum = values[valuesOffset + base + 4u];
      let maxSum = ~values[valuesOffset + base + 5u];
      let minDifference = values[valuesOffset + base + 6u];
      let maxDifference = ~values[valuesOffset + base + 7u];`;return[b(`extreme-values`,p),y(`extreme-values`,p,[],e=>`${e(`base`,`x`)}
      ${e(`base + 1u`,`~x`)}
      ${e(`base + 2u`,`y`)}
      ${e(`base + 3u`,`~y`)}
      ${e(`base + 4u`,`sum`)}
      ${e(`base + 5u`,`~sum`)}
      ${e(`base + 6u`,`difference`)}
      ${e(`base + 7u`,`~difference`)}`),b(`extreme-ties`,m),y(`extreme-ties`,m,[g(`values`,p)],e=>`${S}
      if (x == minX) { ${e(`base`,`y`)} }
      if (x == maxX) { ${e(`base + 1u`,`y`)} }
      if (y == minY) { ${e(`base + 2u`,`x`)} }
      if (y == maxY) { ${e(`base + 3u`,`x`)} }
      if (sum == minSum) { ${e(`base + 4u`,`x`)} }
      if (sum == maxSum) { ${e(`base + 5u`,`x`)} }
      if (difference == minDifference) { ${e(`base + 6u`,`x`)} }
      if (difference == maxDifference) { ${e(`base + 7u`,`x`)} }`),d(e,{id:`${n}-extreme-points`,operation:x,variant:`extreme-points`,bindings:[g(`values`,p),g(`ties`,m),g(`octagon`,h,`u32`,`read_write`)],invocationCount:i,declarations:`const LATTICE_BIAS: u32 = ${M}u;`,body:`let base = index * ${D}u;
  let outputBase = index * 16u;
  ${S.replace(/^ {6}/gm,`  `)}
  // Empty groups decode to arbitrary words; no row ever reads them, and u32 arithmetic wraps.
  var points = array<vec2<u32>, 8>(
    vec2<u32>(ties[tiesOffset + base + 2u], minY),
    vec2<u32>(ties[tiesOffset + base + 7u], ties[tiesOffset + base + 7u] + LATTICE_BIAS - maxDifference),
    vec2<u32>(maxX, ties[tiesOffset + base + 1u]),
    vec2<u32>(ties[tiesOffset + base + 5u], maxSum - ties[tiesOffset + base + 5u]),
    vec2<u32>(ties[tiesOffset + base + 3u], maxY),
    vec2<u32>(ties[tiesOffset + base + 6u], ties[tiesOffset + base + 6u] + LATTICE_BIAS - minDifference),
    vec2<u32>(minX, ties[tiesOffset + base]),
    vec2<u32>(ties[tiesOffset + base + 4u], minSum - ties[tiesOffset + base + 4u])
  );
  for (var vertex = 0u; vertex < 8u; vertex++) {
    octagon[octagonOffset + outputBase + 2u * vertex] = points[vertex].x;
    octagon[octagonOffset + outputBase + 2u * vertex + 1u] = points[vertex].y;
  }`}),d(e,{id:`${n}-filter-rows`,operation:x,variant:`filter-rows`,bindings:[g(`groupKeys`,o),g(`latticeX`,s),g(`latticeY`,c),g(`octagon`,h),g(`filteredKeys`,l,`u32`,`read_write`)],invocationCount:a,declarations:`${v}
${R}`,body:`let group = groupKeys[groupKeysOffset + index];
  var key = group;
  if (group < GROUP_COUNT) {
    let px = i32(latticeX[latticeXOffset + index]);
    let py = i32(latticeY[latticeYOffset + index]);
    var edgeCount = 0u;
    var isInterior = true;
    for (var edge = 0u; edge < 8u; edge++) {
      let startIndex = octagonOffset + group * 16u + edge * 2u;
      let endIndex = octagonOffset + group * 16u + ((edge + 1u) & 7u) * 2u;
      let ax = i32(octagon[startIndex]);
      let ay = i32(octagon[startIndex + 1u]);
      let bx = i32(octagon[endIndex]);
      let by = i32(octagon[endIndex + 1u]);
      if (ax == bx && ay == by) {
        continue;
      }
      edgeCount++;
      if (orientationOfPoints(ax, ay, bx, by, px, py) <= 0) {
        isInterior = false;
        break;
      }
    }
    if (isInterior && edgeCount > 0u) {
      key = GROUP_COUNT;
    }
  }
  filteredKeys[filteredKeysOffset + index] = key;`})]}},R=`
// Exact 32 x 32 -> 64 bit unsigned product as (high, low); operands are below 2^30.
fn multiplyUnsigned(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xffffu;
  let a1 = a >> 16u;
  let b0 = b & 0xffffu;
  let b1 = b >> 16u;
  let middle = a0 * b1 + a1 * b0;
  let low = a0 * b0 + (middle << 16u);
  let carry = select(0u, 1u, low < a0 * b0);
  return vec2<u32>(a1 * b1 + (middle >> 16u) + carry, low);
}

fn getSign(value: i32) -> i32 { return select(select(0, 1, value > 0), -1, value < 0); }

// Sign of the exact value left - right where each side is (sign, 64-bit magnitude).
fn compareProducts(leftSign: i32, left: vec2<u32>, rightSign: i32, right: vec2<u32>) -> i32 {
  if (leftSign != rightSign) {
    return select(-1, 1, leftSign > rightSign);
  }
  if (leftSign == 0) {
    return 0;
  }
  var magnitude = 0;
  if (left.x != right.x) {
    magnitude = select(-1, 1, left.x > right.x);
  } else if (left.y != right.y) {
    magnitude = select(-1, 1, left.y > right.y);
  }
  return magnitude * leftSign;
}

// Exact orientation of points a, b, c: 1 counter-clockwise, -1 clockwise, 0 collinear.
fn orientationOfPoints(ax: i32, ay: i32, bx: i32, by: i32, cx: i32, cy: i32) -> i32 {
  let abx = bx - ax;
  let aby = by - ay;
  let acx = cx - ax;
  let acy = cy - ay;
  let leftSign = getSign(abx) * getSign(acy);
  let rightSign = getSign(aby) * getSign(acx);
  let left = multiplyUnsigned(u32(abs(abx)), u32(abs(acy)));
  let right = multiplyUnsigned(u32(abs(aby)), u32(abs(acx)));
  return compareProducts(leftSign, left, rightSign, right);
}
`,z=`${R}
fn isRepresentative(row: u32, begin: u32) -> bool {
  return row == begin || latticeX[latticeXOffset + row] != latticeX[latticeXOffset + row - 1u] ||
    latticeY[latticeYOffset + row] != latticeY[latticeYOffset + row - 1u];
}

// Exact orientation of sorted rows a, b, c: 1 counter-clockwise, -1 clockwise, 0 collinear.
fn orientation(a: u32, b: u32, c: u32) -> i32 {
  return orientationOfPoints(
    i32(latticeX[latticeXOffset + a]), i32(latticeY[latticeYOffset + a]),
    i32(latticeX[latticeXOffset + b]), i32(latticeY[latticeYOffset + b]),
    i32(latticeX[latticeXOffset + c]), i32(latticeY[latticeYOffset + c])
  );
}
`;export{ee as n,L as t};