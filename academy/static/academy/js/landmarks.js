/**
 * MudraLab 126-Feature Hand Landmark Normalizer & Skeleton Visualizer
 *
 * Canonical contract (matches src/landmarks.py & ml/train.py):
 *   - Up to 2 hands x 21 (x, y, z) points = 126 floats
 *   - Hands sorted left-to-right by wrist X coordinate
 *   - Translated relative to wrist (landmark 0 -> 0, 0, 0)
 *   - Scaled by max Euclidean distance from wrist
 *   - Zero-padded to 126 floats when only one hand is present
 */
(function (global) {
  "use strict";

  var HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [0, 9], [9, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15], [15, 16],
    [0, 17], [17, 18], [18, 19], [19, 20],
    [5, 9], [9, 13], [13, 17]
  ];

  function normalizeSingleHand(points) {
    if (!points || points.length !== 21) {
      throw new Error("Expected 21 hand landmarks.");
    }
    var w = points[0];
    var rel = [];
    var maxDist = 0;
    for (var i = 0; i < 21; i++) {
      var dx = Number(points[i].x) - Number(w.x);
      var dy = Number(points[i].y) - Number(w.y);
      var dz = Number(points[i].z || 0) - Number(w.z || 0);
      var d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (d > maxDist) maxDist = d;
      rel.push([dx, dy, dz]);
    }
    var scale = maxDist > 1e-6 ? maxDist : 1.0;
    var out = [];
    for (var j = 0; j < 21; j++) {
      out.push(Number((rel[j][0] / scale).toFixed(6)));
      out.push(Number((rel[j][1] / scale).toFixed(6)));
      out.push(Number((rel[j][2] / scale).toFixed(6)));
    }
    return out;
  }

  function normalizeTwoHandsTo126(hands) {
    var valid = (hands || []).filter(function (h) { return h && h.length === 21; }).slice(0, 2);
    if (!valid.length) return null;
    valid.sort(function (a, b) { return Number(a[0].x) - Number(b[0].x); });
    var vec = [];
    for (var h = 0; h < valid.length; h++) {
      vec = vec.concat(normalizeSingleHand(valid[h]));
    }
    while (vec.length < 126) vec.push(0.0);
    return vec.slice(0, 126);
  }

  function drawVectorOnCanvas(canvas, vec126) {
    if (!canvas || !vec126 || vec126.length !== 126) return;
    var ctx = canvas.getContext("2d");
    var w = canvas.width;
    var h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle dark slate stage
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    var hand2Active = false;
    for (var k = 63; k < 126; k++) {
      if (Math.abs(vec126[k]) > 1e-4) {
        hand2Active = true;
        break;
      }
    }

    var centers = hand2Active ? [[w * 0.32, h * 0.72], [w * 0.68, h * 0.72]] : [[w * 0.5, h * 0.72]];
    var scale = Math.min(w, h) * 0.42;

    for (var hi = 0; hi < centers.length; hi++) {
      var offset = hi * 63;
      var cx = centers[hi][0];
      var cy = centers[hi][1];
      var pts = [];
      for (var p = 0; p < 21; p++) {
        pts.push([
          cx + vec126[offset + p * 3] * scale,
          cy + vec126[offset + p * 3 + 1] * scale
        ]);
      }

      ctx.strokeStyle = hi === 0 ? "#60a5fa" : "#34d399";
      ctx.lineWidth = 2.5;
      for (var c = 0; c < HAND_CONNECTIONS.length; c++) {
        var a = pts[HAND_CONNECTIONS[c][0]];
        var b = pts[HAND_CONNECTIONS[c][1]];
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
      }

      for (var j = 0; j < 21; j++) {
        ctx.fillStyle = j === 0 ? "#f59e0b" : (j % 4 === 0 ? "#ffffff" : "#93c5fd");
        ctx.beginPath();
        ctx.arc(pts[j][0], pts[j][1], j === 0 ? 5 : 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  global.MudraLandmarks = {
    normalizeSingleHand: normalizeSingleHand,
    normalizeTwoHandsTo126: normalizeTwoHandsTo126,
    drawVectorOnCanvas: drawVectorOnCanvas
  };
})(window);
