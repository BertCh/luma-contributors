import{t as e}from"./scaled-quotient-wgsl-UDyhQag6.js";import{r as t,u as n}from"./wgsl-common-BKrfDSni.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";var i=`${n}
${e}
fn getEnsembleWeightedDifference(first: f32, second: f32, weight: f32) -> f32 {
  let difference = first - second;
  if (!isFiniteBits(first) || !isFiniteBits(second)) {
    let firstMagnitudeBits = bitcast<u32>(first) & 0x7fffffffu;
    let secondMagnitudeBits = bitcast<u32>(second) & 0x7fffffffu;
    if (firstMagnitudeBits > 0x7f800000u || secondMagnitudeBits > 0x7f800000u ||
        (firstMagnitudeBits == 0x7f800000u && secondMagnitudeBits == 0x7f800000u)) { return getNaN(); }
    // Publish an infinite observation distance by bits; never ask finite-math arithmetic to
    // manufacture the exceptional value from nonfinite subtraction.
    return bitcast<f32>(max(firstMagnitudeBits, secondMagnitudeBits));
  }
  if (isFiniteBits(difference)) { return abs(difference) * weight; }
  // Keep scaling ahead of subtraction even under reassociation. All score weights are in
  // (0, 1], and a finite overflowing difference needs weight <= 0.5 for a finite score.
  let divisor = 1.0 / weight;
  return abs(getScaledQuotient(first, divisor, 1.0, 0)
    - getScaledQuotient(second, divisor, 1.0, 0));
}`,a=`
fn getEmpiricalScoreInput(word: u32, scaled: bool) -> f32 {
  if (!scaled) { return bitcast<f32>(word); }
  let magnitude = word & 0x7fffffffu;
  if (magnitude >= 0x00800000u) { return bitcast<f32>(word + (64u << 23u)); }
  let value = ldexp(f32(magnitude), -85);
  return select(value, -value, (word & 0x80000000u) != 0u);
}`;function o(e,n){let{id:o,ensemble:s,observations:c,output:l,memberCount:u,dimension:d,fair:f}=n,p=`${u}u`,m=`${d}u`,h=1/(2*u*(f?u-1:u)),g=f?`f32`:`u32`,_=`
  var largestWord = 0u;
  if (site < ${m}) {
    largestWord = observations[observationsOffset + site] & 0x7fffffffu;
    for (var member = lane; member < ${p}; member += 64u) {
      let word = ensemble[ensembleOffset + member * ${m} + site];
      largestWord = max(largestWord, word & 0x7fffffffu);
    }
  }
  invalidMembers[lane] = largestWord;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      invalidMembers[lane] = max(invalidMembers[lane], invalidMembers[lane + stride]);
    }
    workgroupBarrier();
  }
  let scaled = invalidMembers[0] < 0x1f800000u;
  workgroupBarrier();
  `,v=e=>f?e:`getEmpiricalScoreInput(${e}, scaled)`;return r(e,{id:o,operation:`GPUEnsembleScores`,variant:f?`crps-fair`:`crps`,bindings:[{name:`ensemble`,view:s,type:g,access:`read`},{name:`observations`,view:c,type:g,access:`read`},{name:`crps`,view:l,type:`f32`,access:`read_write`}],workgroupSize:64,invocationCount:d*64,guardIndex:!1,declarations:`${i}\n${t}
${f?``:a}
var<workgroup> partials: array<f32, 64>;
var<workgroup> invalidMembers: array<u32, 64>;`,body:`let site = index / 64u;
  let lane = localInvocationIndex;
  ${f?``:_}
  var laneSum = 0.0;
  var laneInvalid = 0u;
  if (site < ${m}) {
    let observed = ${v(`observations[observationsOffset + site]`)};
    for (var member = lane; member < ${p}; member += 64u) {
      let value = ${v(`ensemble[ensembleOffset + member * ${m} + site]`)};
      if (!isFiniteBits(value)) { laneInvalid = 1u; continue; }
      ${f?`
      // Rank ties by member index. Each member owns the interval to its successor;
      // tied intervals have length zero. This avoids subtracting large score means.
      var rank = 0u;
      var nextValue = value;
      var hasNext = false;
      for (var other = 0u; other < ${p}; other++) {
        let otherValue = ensemble[ensembleOffset + other * ${m} + site];
        if (!isFiniteBits(otherValue)) { laneInvalid = 1u; continue; }
        if (otherValue < value || (otherValue == value && other < member)) { rank += 1u; }
        if (otherValue > value || (otherValue == value && other > member)) {
          if (!hasNext || otherValue < nextValue) { nextValue = otherValue; hasNext = true; }
        }
      }
      if (rank == 0u && observed < value) {
        laneSum += getEnsembleWeightedDifference(value, observed, 1.0);
      }
      if (rank == ${u-1}u && observed > value) {
        laneSum += getEnsembleWeightedDifference(observed, value, 1.0);
      }
      if (hasNext) {
        let below = f32(rank + 1u) / f32(${u});
        let above = f32(${u-1}u - rank) / f32(${u});
        if (observed > value && rank > 0u) {
          laneSum += getEnsembleWeightedDifference(min(observed, nextValue), value,
            below * (f32(rank) / f32(${u-1})));
        }
        if (observed < nextValue && rank < ${u-2}u) {
          laneSum += getEnsembleWeightedDifference(nextValue, max(observed, value),
            above * (f32(${u-2}u - rank) / f32(${u-1})));
        }
      }
      // A NaN observation must not silently skip every interval comparison.
      if ((bitcast<u32>(observed) & 0x7fffffffu) > 0x7f800000u) { laneSum = getNaN(); }
      `:`      var pairSum = 0.0;
      for (var other = 0u; other < ${p}; other++) {
        let otherValue = getEmpiricalScoreInput(ensemble[ensembleOffset + other * ${m} + site], scaled);
        pairSum += getEnsembleWeightedDifference(value, otherValue, f32(${h}));
      }
      laneSum += getEnsembleWeightedDifference(value, observed, 1.0 / f32(${u})) - pairSum;`}

    }
  }
  partials[lane] = laneSum;
  invalidMembers[lane] = laneInvalid;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      partials[lane] = partials[lane] + partials[lane + stride];
      invalidMembers[lane] = invalidMembers[lane] | invalidMembers[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u && site < ${m}) {
    if (invalidMembers[0] != 0u) { crps[crpsOffset + site] = getNaN(); }
    ${f?``:`else if (scaled) { crps[crpsOffset + site] = ldexp(partials[0], -64); }`}
    else { crps[crpsOffset + site] = partials[0]; }
  }`})}export{o as n,i as t};