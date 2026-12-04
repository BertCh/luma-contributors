function e(e){return`
    for (var indexRow = rowLow; indexRow <= rowHigh; indexRow++) {
      // Cells of one index row are contiguous in cellOffsets, so the row span is one slot range.
      let start = cellOffsets[cellOffsetsOffset + indexRow * INDEX_WIDTH + columnLow];
      let end = cellOffsets[cellOffsetsOffset + indexRow * INDEX_WIDTH + columnHigh + 1u];
      for (var slot = start; slot < end; slot++) {
        let sample = sortedIds[sortedIdsOffset + slot];
        ${e}
      }
    }`}function t(e){return`
    let cellExtent = (DOMAIN_MAX - DOMAIN_MIN) / vec2f(f32(INDEX_WIDTH), f32(INDEX_HEIGHT));
    let cellSlack = min(cellExtent.x, cellExtent.y);
    let centerPoint = clamp(center, DOMAIN_MIN, DOMAIN_MAX);
    let lowColumn = i32(columnLow);
    let highColumn = i32(columnHigh);
    let lowRow = i32(rowLow);
    let highRow = i32(rowHigh);
    let centerColumn = clamp(i32(getCoordinate(centerPoint.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH)), lowColumn, highColumn);
    let centerRow = clamp(i32(getCoordinate(centerPoint.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT)), lowRow, highRow);
    let lastRing = max(max(centerColumn - lowColumn, highColumn - centerColumn), max(centerRow - lowRow, highRow - centerRow));
    for (var ring = 0; ring <= lastRing; ring++) {
      let ringColumnLow = max(centerColumn - ring, lowColumn);
      let ringColumnHigh = min(centerColumn + ring, highColumn);
      for (var cellRow = max(centerRow - ring, lowRow); cellRow <= min(centerRow + ring, highRow); cellRow++) {
        let isEdgeRow = cellRow == centerRow - ring || cellRow == centerRow + ring;
        for (var side = 0; side < 2; side++) {
          var firstColumn = ringColumnLow;
          var lastColumn = ringColumnHigh;
          if (isEdgeRow) {
            // Top and bottom rows of the ring are one contiguous slot range.
            if (side == 1) { continue; }
          } else {
            // Interior rows of the ring touch only its left and right cells.
            let column = select(centerColumn + ring, centerColumn - ring, side == 0);
            if (column < lowColumn || column > highColumn) { continue; }
            firstColumn = column;
            lastColumn = column;
          }
          let rowBase = u32(cellRow) * INDEX_WIDTH;
          let start = cellOffsets[cellOffsetsOffset + rowBase + u32(firstColumn)];
          let end = cellOffsets[cellOffsetsOffset + rowBase + u32(lastColumn) + 1u];
          for (var slot = start; slot < end; slot++) {
            let sample = sortedIds[sortedIdsOffset + slot];
            ${e}
          }
        }
      }
      if (nearCount >= neighborLimit) {
        // Distance from the center to the nearest border of the visited block that still has
        // unvisited cells behind it.
        var gap = 3.0e38;
        if (centerColumn - ring > lowColumn) {
          gap = min(gap, center.x - (DOMAIN_MIN.x + f32(centerColumn - ring) * cellExtent.x));
        }
        if (centerColumn + ring < highColumn) {
          gap = min(gap, DOMAIN_MIN.x + f32(centerColumn + ring + 1) * cellExtent.x - center.x);
        }
        if (centerRow - ring > lowRow) {
          gap = min(gap, center.y - (DOMAIN_MIN.y + f32(centerRow - ring) * cellExtent.y));
        }
        if (centerRow + ring < highRow) {
          gap = min(gap, DOMAIN_MIN.y + f32(centerRow + ring + 1) * cellExtent.y - center.y);
        }
        gap = gap - cellSlack;
        if (gap > 0.0 && nearDistances[neighborLimit - 1u] < gap * gap) {
          break;
        }
      }
    }`}function n(e){return`
    let rawBox = getUnwrappedQueryBox(center, radius);
    for (var indexRow = rowLow; indexRow <= rowHigh; indexRow++) {
      var nextColumn = columnLow;
      // Shifted intervals are ordered west to east. Coalescing their widened column ranges
      // avoids duplicate samples in a coarse cell and covers a full-longitude polar cap once.
      for (var turn = -1; turn <= 1; turn++) {
        let shift = f32(turn) * 360.0;
        let intervalMinimum = rawBox.minimum.x + shift;
        let intervalMaximum = rawBox.maximum.x + shift;
        if (intervalMaximum < DOMAIN_MIN.x || intervalMinimum > DOMAIN_MAX.x) { continue; }
        let first = getCoordinate(max(intervalMinimum, DOMAIN_MIN.x), DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH);
        let last = getCoordinate(min(intervalMaximum, DOMAIN_MAX.x), DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH);
        let firstColumn = max(nextColumn, first - min(first, 1u));
        let lastColumn = min(columnHigh, min(last + 1u, INDEX_WIDTH - 1u));
        if (firstColumn > lastColumn) { continue; }
        nextColumn = lastColumn + 1u;
        let start = cellOffsets[cellOffsetsOffset + indexRow * INDEX_WIDTH + firstColumn];
        let end = cellOffsets[cellOffsetsOffset + indexRow * INDEX_WIDTH + lastColumn + 1u];
        for (var slot = start; slot < end; slot++) {
          let sample = sortedIds[sortedIdsOffset + slot];
          ${e}
        }
      }
    }`}export{t as n,n as r,e as t};