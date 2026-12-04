import{d as e}from"./construction-snapshot-DoJVhTks.js";import{t}from"./gpu-flag-offsets-CldO7WWq.js";import{u as n}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as r,l as i,r as a}from"./spatial-join-passes-vQPcJvPO.js";function o(e,t){let o=[],s=t.distances?n(t.distances):[],c=0,l=t.pointFeatureIds??t.pointFeatureRows,u=t.pointFeatureRows?n(t.pointFeatureRows):[];for(let[d,f]of n(l).entries()){if(f.length>0){let n=[{name:`assignment`,view:t.assignment,type:`u32`,access:`read`},{name:`pointFeatureIds`,view:f,type:`u32`,access:`read_write`}],p=t.pointFeatureIds?u[d]:void 0;p&&n.push({name:`pointFeatureRows`,view:p,type:`u32`,access:`read_write`}),t.featureIds&&t.pointFeatureIds&&n.push({name:`featureIds`,view:t.featureIds,type:`u32`,access:`read`}),t.featureCounts&&n.push({name:`featureCounts`,view:t.featureCounts,type:`atomic<u32>`,access:`read_write`}),t.polygonAssignmentCounts&&n.push({name:`assignmentCounts`,view:t.polygonAssignmentCounts,type:`atomic<u32>`,access:`read_write`});let m=s[d];t.bestDistanceBits&&m&&n.push({name:`bestDistanceBits`,view:t.bestDistanceBits,type:`u32`,access:`read`},{name:`distances`,view:m,type:`f32`,access:`read_write`}),o.push(r(e,{id:i(t.id,l,d),operation:t.operation,variant:`assign`,bindings:n,invocationCount:f.length,firstRow:c,declarations:`${a}
${t.distanceRankWGSL??``}`,body:`let row = CHUNK_FIRST_ROW + index;
  let featureRow = assignment[assignmentOffset + row];
  let matched = featureRow != NO_FEATURE;
  var featureId = featureRow;
  ${t.featureIds&&t.pointFeatureIds?`if (matched) { featureId = featureIds[featureIdsOffset + featureRow]; }`:``}
  pointFeatureIds[pointFeatureIdsOffset + index] = featureId;
  ${p?`pointFeatureRows[pointFeatureRowsOffset + index] = featureRow;`:``}
  ${t.featureCounts?`if (matched) { atomicAdd(&featureCounts[featureCountsOffset + featureRow], 1u); }`:``}
  ${t.polygonAssignmentCounts?`if (matched) { atomicAdd(&assignmentCounts[assignmentCountsOffset + featureRow], 1u); }`:``}
  ${t.bestDistanceBits&&m?`let bestDistance = bitcast<f32>(bestDistanceBits[bestDistanceBitsOffset + row]);
  distances[distancesOffset + index] = select(-1.0, ${t.distanceRankWGSL?`decodeNearestDistance(bestDistance)`:t.squaredDistances?`sqrt(bestDistance)`:`bestDistance`}, matched);`:``}`}))}c+=f.length}return o}function s(o,s){let c=[],l=s.sourceIds?n(s.sourceIds):[],u=s.matches.ids.length,d=s.points.length;if(d===0)return c;let f=e(o,`${s.id}-flags`,`uint32`,d),p=e(o,`${s.id}-offsets`,`uint32`,d),m=0;for(let[e,t]of n(s.points).entries())t.length>0&&c.push(r(o,{id:i(s.id,s.points,e),operation:s.operation,variant:`collect-match-flags`,bindings:[{name:`assignment`,view:s.assignment,type:`u32`,access:`read`},{name:`flags`,view:f,type:`u32`,access:`read_write`}],invocationCount:t.length,firstRow:m,declarations:`${a}
`,body:`let row = CHUNK_FIRST_ROW + index;
  flags[flagsOffset + row] = select(0u, 1u, assignment[assignmentOffset + row] != NO_FEATURE);`})),m+=t.length;if(c.push(...new t({id:s.id,flags:f,offsets:p,count:o.createDataView(s.state.buffer,{format:`uint32`,length:1,byteOffset:s.state.byteOffset+2*Uint32Array.BYTES_PER_ELEMENT})}).getCommandNodes(o)),u===0)return c;m=0;for(let[e,t]of n(s.points).entries()){if(t.length>0){let n=l[e],d=[{name:`flags`,view:f,type:`u32`,access:`read`},{name:`offsets`,view:p,type:`u32`,access:`read`},{name:`matchIds`,view:s.matches.ids,type:`u32`,access:`read_write`}];n&&d.push({name:`sourceIds`,view:n,type:`u32`,access:`read`}),c.push(r(o,{id:`${i(s.id,s.points,e)}-write`,operation:s.operation,variant:`collect-match-write`,bindings:d,invocationCount:t.length,firstRow:m,declarations:`${a}

const MATCH_CAPACITY: u32 = ${u}u;`,body:`let row = CHUNK_FIRST_ROW + index;
  if (flags[flagsOffset + row] == 0u) { return; }
  let slot = offsets[offsetsOffset + row];
  if (slot < MATCH_CAPACITY) {
    matchIds[matchIdsOffset + slot] = ${n?`sourceIds[sourceIdsOffset + index]`:`row`};
  }`}))}m+=t.length}return c}export{s as n,o as t};