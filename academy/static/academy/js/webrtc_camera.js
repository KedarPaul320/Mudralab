/**
 * MudraLab Reusable WebRTC Camera Stream Component
 * Manages WebRTC MediaStream acquisition, device hot-swapping, mirroring,
 * centered ROI hand-crop encoding, adaptive backpressure-aware streaming,
 * and 3-frame hold-to-complete verification against Django's TensorFlow API.
 */
(function () {
  "use strict";

  var HOLD_REQUIRED_FRAMES = 3;
  var MIN_ADAPTIVE_MS = 350;
  var MAX_ADAPTIVE_MS = 1100;
  var ROI_RATIO = 0.72;

  function getCookie(name) {
    var cookies = document.cookie ? document.cookie.split(";") : [];
    for (var i = 0; i < cookies.length; i++) {
      var c = cookies[i].trim();
      if (c.indexOf(name + "=") === 0) {
        return decodeURIComponent(c.substring(name.length + 1));
      }
    }
    return "";
  }

  function friendlyMediaError(err) {
    var name = err && err.name ? err.name : "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      return "Camera permission was blocked. Please allow camera access in your browser, then click Start Camera again.";
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError") {
      return "No camera was found on this device. Connect a webcam or try Practice Samples instead.";
    }
    if (name === "NotReadableError" || name === "TrackStartError") {
      return "Your camera is being used by another app or tab. Close the other app and try again.";
    }
    if (name === "OverconstrainedError") {
      return "That camera could not be opened. Try picking another camera from the list.";
    }
    return "Could not open your camera. Please check your device settings and try again.";
  }

  function WebRTCCameraController(root) {
    this.root = root;
    this.targetSlug = (root.getAttribute("data-target-slug") || "").trim();
    this.targetLabel = (root.getAttribute("data-target-label") || "").trim();
    this.passThreshold = parseFloat(root.getAttribute("data-pass-threshold") || "85") || 85;
    this.variant = root.getAttribute("data-variant") || "studio";

    this.video = root.querySelector('[data-role="video"]');
    this.canvas = root.querySelector('[data-role="canvas"]');
    this.ctx = this.canvas ? this.canvas.getContext("2d") : null;
    this.placeholder = root.querySelector('[data-role="placeholder"]');
    this.guideOverlay = root.querySelector('[data-role="guide-overlay"]');
    this.guideHint = root.querySelector('[data-role="guide-hint"]');
    this.topScrim = root.querySelector('[data-role="top-scrim"]');
    this.scrimState = root.querySelector('[data-role="scrim-state"]');
    this.scrimMetric = root.querySelector('[data-role="scrim-metric"]');
    this.errorBox = root.querySelector('[data-role="error-box"]');
    this.streamMeta = root.querySelector('[data-role="stream-meta"]');

    this.deviceSelect = root.querySelector('[data-role="camera-select"]');
    this.mirrorBtn = root.querySelector('[data-role="mirror-btn"]');
    this.startBtn = root.querySelector('[data-role="start-btn"]');
    this.stopBtn = root.querySelector('[data-role="stop-btn"]');
    this.captureBtn = root.querySelector('[data-role="capture-btn"]');
    this.streamBtn = root.querySelector('[data-role="stream-btn"]');
    this.benchFallbackBtn = root.querySelector('[data-role="bench-fallback-btn"]');

    this.holdStatusText = root.querySelector('[data-role="hold-status-text"]');
    this.holdCounter = root.querySelector('[data-role="hold-counter"]');
    this.holdProgressBar = root.querySelector('[data-role="hold-progressbar"]');
    this.holdBarFill = root.querySelector('[data-role="hold-bar-fill"]');
    this.holdCompleteMsg = root.querySelector('[data-role="hold-complete-msg"]');

    this.mediaStream = null;
    this.selectedDeviceId = "";
    this.mirrored = true;
    this.autoStreaming = false;
    this.inFlight = false;
    this.adaptiveTimer = null;
    this.lastLatencyMs = 450;
    this.adaptiveIntervalMs = 650;
    this.resolutionLabel = "";
    this.holdStreak = 0;
    this.completedTargets = {};

    this._bindEvents();
    this._syncHoldUI();
  }

  WebRTCCameraController.prototype._emit = function (eventName, detail) {
    this.root.dispatchEvent(new CustomEvent(eventName, { bubbles: true, detail: detail }));
  };

  WebRTCCameraController.prototype._bindEvents = function () {
    var self = this;

    if (this.startBtn) {
      this.startBtn.addEventListener("click", function () {
        self.start(self.selectedDeviceId || "");
      });
    }

    if (this.stopBtn) {
      this.stopBtn.addEventListener("click", function () {
        self.stop();
      });
    }

    if (this.captureBtn) {
      this.captureBtn.addEventListener("click", function () {
        self.captureAndRecognize();
      });
    }

    if (this.streamBtn) {
      this.streamBtn.addEventListener("click", function () {
        self.toggleAutoStream();
      });
    }

    if (this.mirrorBtn) {
      this.mirrorBtn.addEventListener("click", function () {
        self.setMirrored(!self.mirrored);
      });
    }

    if (this.deviceSelect) {
      this.deviceSelect.addEventListener("change", function () {
        var nextDeviceId = self.deviceSelect.value;
        self.selectedDeviceId = nextDeviceId;
        if (self.mediaStream) {
          var wasStreaming = self.autoStreaming;
          self.start(nextDeviceId, wasStreaming);
        }
      });
    }

    if (this.benchFallbackBtn) {
      this.benchFallbackBtn.addEventListener("click", function () {
        self._emit("isl:switch-bench", {});
      });
    }

    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
      navigator.mediaDevices.addEventListener("devicechange", function () {
        if (self.mediaStream) {
          self.refreshDevices();
        }
      });
    }

    document.addEventListener("visibilitychange", function () {
      if (document.hidden && self.adaptiveTimer) {
        clearTimeout(self.adaptiveTimer);
        self.adaptiveTimer = null;
      } else if (!document.hidden && self.autoStreaming && self.mediaStream && !self.inFlight) {
        self._scheduleNextAdaptiveCapture(250);
      }
    });

    window.addEventListener("pagehide", function () {
      self.stop();
    });
    window.addEventListener("beforeunload", function () {
      self.stop();
    });
  };

  WebRTCCameraController.prototype.setMirrored = function (enabled) {
    this.mirrored = Boolean(enabled);
    if (this.video) {
      this.video.classList.toggle("is-mirrored", this.mirrored);
    }
    if (this.mirrorBtn) {
      this.mirrorBtn.setAttribute("aria-pressed", this.mirrored ? "true" : "false");
      this.mirrorBtn.textContent = this.mirrored ? "Mirror: On" : "Mirror: Off";
    }
    this._emit("isl:camera-state", {
      state: this.mediaStream ? "active" : "idle",
      resolution: this.resolutionLabel,
      mirrored: this.mirrored,
    });
  };

  WebRTCCameraController.prototype.setTarget = function (slug, label) {
    this.targetSlug = (slug || "").trim();
    this.targetLabel = (label || "").trim();
    this.holdStreak = 0;
    this.root.setAttribute("data-target-slug", this.targetSlug);
    this.root.setAttribute("data-target-label", this.targetLabel);
    if (this.holdCompleteMsg && !this.completedTargets[this.targetSlug]) {
      this.holdCompleteMsg.style.display = "none";
    }
    this._setGuideState("idle", this.targetLabel ? "Hold " + this.targetLabel + " inside box" : "Center hand here");
    this._syncHoldUI();
  };

  WebRTCCameraController.prototype._showError = function (msg) {
    if (!this.errorBox) return;
    if (!msg) {
      this.errorBox.style.display = "none";
      this.errorBox.textContent = "";
      return;
    }
    this.errorBox.textContent = msg;
    this.errorBox.style.display = "block";
  };

  WebRTCCameraController.prototype._updateStreamMeta = function (text) {
    if (this.streamMeta) {
      this.streamMeta.textContent = text;
    }
  };

  WebRTCCameraController.prototype._setGuideState = function (state, labelText, metricText) {
    if (this.guideOverlay) {
      this.guideOverlay.classList.remove("is-idle", "is-analyzing", "is-matched", "is-adjust");
      this.guideOverlay.classList.add("is-" + state);
    }
    if (this.scrimState && labelText) {
      this.scrimState.textContent = labelText;
    }
    if (this.scrimMetric && typeof metricText === "string") {
      this.scrimMetric.textContent = metricText;
    }
    if (this.guideHint) {
      this.guideHint.textContent =
        state === "matched"
          ? "Hold steady"
          : state === "adjust"
            ? "Adjust hand posture"
            : this.targetLabel
              ? "Sign: " + this.targetLabel
              : "Center hand here";
    }
  };

  WebRTCCameraController.prototype._syncHoldUI = function (customMessage) {
    var ratio = Math.max(0, Math.min(1, this.holdStreak / HOLD_REQUIRED_FRAMES));
    if (this.holdCounter) {
      this.holdCounter.textContent = this.holdStreak + " / " + HOLD_REQUIRED_FRAMES;
    }
    if (this.holdProgressBar) {
      this.holdProgressBar.setAttribute("aria-valuenow", String(this.holdStreak));
    }
    if (this.holdBarFill) {
      this.holdBarFill.style.transform = "scaleX(" + ratio.toFixed(3) + ")";
      this.holdBarFill.classList.toggle("is-complete", this.holdStreak >= HOLD_REQUIRED_FRAMES);
    }
    if (this.holdStatusText) {
      if (customMessage) {
        this.holdStatusText.textContent = customMessage;
      } else if (this.targetSlug) {
        var name = this.targetLabel || this.targetSlug;
        this.holdStatusText.textContent =
          "Hold " + name + " steady for a moment to complete this sign";
      } else {
        this.holdStatusText.textContent =
          "Choose a sign above to track your hold progress";
      }
    }
  };

  WebRTCCameraController.prototype.refreshDevices = function () {
    var self = this;
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices || !this.deviceSelect) {
      return Promise.resolve();
    }
    return navigator.mediaDevices.enumerateDevices().then(function (devices) {
      var cameras = devices.filter(function (d) {
        return d.kind === "videoinput";
      });
      var currentTrack = self.mediaStream ? self.mediaStream.getVideoTracks()[0] : null;
      var activeId =
        currentTrack && currentTrack.getSettings ? currentTrack.getSettings().deviceId || "" : self.selectedDeviceId;

      self.deviceSelect.innerHTML = "";
      if (!cameras.length) {
        var emptyOpt = document.createElement("option");
        emptyOpt.value = "";
        emptyOpt.textContent = "Default Camera";
        self.deviceSelect.appendChild(emptyOpt);
        self.deviceSelect.disabled = true;
        return;
      }

      cameras.forEach(function (cam, idx) {
        var opt = document.createElement("option");
        opt.value = cam.deviceId;
        opt.textContent = cam.label || "Camera " + (idx + 1);
        if (cam.deviceId === activeId) {
          opt.selected = true;
          self.selectedDeviceId = cam.deviceId;
        }
        self.deviceSelect.appendChild(opt);
      });
      self.deviceSelect.disabled = cameras.length < 1;
    }).catch(function () {});
  };

  WebRTCCameraController.prototype.start = function (deviceId, resumeAutoStream) {
    var self = this;
    this._showError("");

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this._showError(
        "Live camera access is not supported in this browser. Try opening this page in Chrome, Safari, or Edge."
      );
      this._updateStreamMeta("Camera unavailable");
      this._emit("isl:camera-state", { state: "error", resolution: "", mirrored: this.mirrored });
      return Promise.resolve(false);
    }

    // Release any existing tracks cleanly before negotiating a new camera
    this._releaseTracksOnly();
    this._updateStreamMeta("Starting camera...");

    var videoConstraints = deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
      : { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } };

    return navigator.mediaDevices
      .getUserMedia({ video: videoConstraints, audio: false })
      .then(function (stream) {
        self.mediaStream = stream;
        if (self.video) {
          self.video.srcObject = stream;
          self.video.style.display = "block";
        }
        if (self.placeholder) self.placeholder.style.display = "none";
        if (self.guideOverlay) self.guideOverlay.style.display = "flex";
        if (self.topScrim) self.topScrim.style.display = "flex";
        if (self.captureBtn) self.captureBtn.disabled = false;
        if (self.streamBtn) self.streamBtn.disabled = false;
        if (self.stopBtn) self.stopBtn.disabled = false;

        var track = stream.getVideoTracks()[0];
        if (track) {
          var settings = track.getSettings ? track.getSettings() : {};
          var w = settings.width || 640;
          var h = settings.height || 480;
          self.resolutionLabel = w + "×" + h;
          self._updateStreamMeta("Camera ready");
          track.onended = function () {
            self.stop();
          };
        } else {
          self.resolutionLabel = "Live";
          self._updateStreamMeta("Camera ready");
        }

        self._setGuideState("idle", "Camera ready · Place your hand inside the box", "");
        self.refreshDevices();
        self._emit("isl:camera-state", {
          state: "active",
          resolution: self.resolutionLabel,
          mirrored: self.mirrored,
        });

        if (resumeAutoStream) {
          self.setAutoStream(true);
        }
        return true;
      })
      .catch(function (err) {
        self._showError(friendlyMediaError(err));
        self._updateStreamMeta("Camera unavailable");
        self._emit("isl:camera-state", { state: "error", resolution: "", mirrored: self.mirrored });
        return false;
      });
  };

  WebRTCCameraController.prototype._releaseTracksOnly = function () {
    if (this.adaptiveTimer) {
      clearTimeout(this.adaptiveTimer);
      this.adaptiveTimer = null;
    }
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach(function (t) {
        t.stop();
      });
      this.mediaStream = null;
    }
    if (this.video) {
      this.video.srcObject = null;
    }
  };

  WebRTCCameraController.prototype.stop = function () {
    this.autoStreaming = false;
    this._releaseTracksOnly();

    if (this.video) this.video.style.display = "none";
    if (this.guideOverlay) this.guideOverlay.style.display = "none";
    if (this.topScrim) this.topScrim.style.display = "none";
    if (this.placeholder) this.placeholder.style.display = "block";
    if (this.captureBtn) this.captureBtn.disabled = true;
    if (this.streamBtn) {
      this.streamBtn.disabled = true;
      this.streamBtn.textContent = "Auto-Check: Off";
      this.streamBtn.setAttribute("aria-pressed", "false");
    }
    if (this.stopBtn) this.stopBtn.disabled = true;
    if (this.deviceSelect) this.deviceSelect.disabled = true;

    this.holdStreak = 0;
    this._syncHoldUI();
    this._updateStreamMeta("Camera off");
    this._emit("isl:camera-state", { state: "stopped", resolution: "", mirrored: this.mirrored });
  };

  WebRTCCameraController.prototype.setAutoStream = function (enabled) {
    if (!this.mediaStream) return;
    this.autoStreaming = Boolean(enabled);
    if (this.streamBtn) {
      this.streamBtn.textContent = this.autoStreaming ? "Auto-Check: On" : "Auto-Check: Off";
      this.streamBtn.setAttribute("aria-pressed", this.autoStreaming ? "true" : "false");
    }
    if (this.adaptiveTimer) {
      clearTimeout(this.adaptiveTimer);
      this.adaptiveTimer = null;
    }
    if (this.autoStreaming) {
      this.captureAndRecognize();
    } else {
      this._updateStreamMeta("Auto-Check paused");
    }
  };

  WebRTCCameraController.prototype.toggleAutoStream = function () {
    this.setAutoStream(!this.autoStreaming);
  };

  WebRTCCameraController.prototype._scheduleNextAdaptiveCapture = function (delayMs) {
    var self = this;
    if (!this.autoStreaming || !this.mediaStream || document.hidden) return;
    if (this.adaptiveTimer) clearTimeout(this.adaptiveTimer);
    this.adaptiveTimer = setTimeout(function () {
      self.adaptiveTimer = null;
      if (self.autoStreaming && self.mediaStream && !document.hidden) {
        self.captureAndRecognize();
      }
    }, delayMs);
  };

  WebRTCCameraController.prototype._captureROIBase64 = function () {
    if (!this.video || !this.ctx || !this.canvas || this.video.readyState < 2) {
      return null;
    }
    var vw = this.video.videoWidth || 640;
    var vh = this.video.videoHeight || 480;
    var cropSize = Math.round(Math.min(vw, vh) * ROI_RATIO);
    var sx = Math.max(0, Math.round((vw - cropSize) / 2));
    var sy = Math.max(0, Math.round((vh - cropSize) / 2));

    this.ctx.save();
    this.ctx.clearRect(0, 0, 256, 256);
    if (this.mirrored) {
      this.ctx.translate(256, 0);
      this.ctx.scale(-1, 1);
    }
    this.ctx.drawImage(this.video, sx, sy, cropSize, cropSize, 0, 0, 256, 256);
    this.ctx.restore();
    return this.canvas.toDataURL("image/jpeg", 0.84);
  };

  WebRTCCameraController.prototype._handleHoldVerification = function (data) {
    var self = this;
    var confNum = Number(data.confidence || 0);
    var label = data.predicted_label || "";

    if (!this.targetSlug) {
      this._setGuideState("idle", "Detected: " + label, confNum.toFixed(1) + "%");
      return;
    }

    if (data.matched_target && confNum >= this.passThreshold) {
      this.holdStreak = Math.min(HOLD_REQUIRED_FRAMES, this.holdStreak + 1);
      this._setGuideState(
        "matched",
        "Matched " + label + " · Hold steady (" + this.holdStreak + "/" + HOLD_REQUIRED_FRAMES + ")",
        confNum.toFixed(1) + "%"
      );
      this._syncHoldUI(
        this.holdStreak >= HOLD_REQUIRED_FRAMES
          ? "Verified " + label + " (" + confNum.toFixed(1) + "%) — recording completion"
          : "Matched " + label + " (" + confNum.toFixed(1) + "%) — hold steady " + this.holdStreak + " of " + HOLD_REQUIRED_FRAMES
      );

      if (this.holdStreak >= HOLD_REQUIRED_FRAMES && !this.completedTargets[this.targetSlug]) {
        this.completedTargets[this.targetSlug] = true;
        var slugToComplete = this.targetSlug;
        fetch("/api/complete/" + encodeURIComponent(slugToComplete) + "/", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRFToken": getCookie("csrftoken"),
          },
          body: JSON.stringify({ confidence: confNum / 100.0 }),
        })
          .then(function (r) {
            return r.json();
          })
          .then(function (res) {
            if (res && res.ok) {
              var msg =
                res.points_awarded > 0
                  ? "Lesson complete: " + res.label + " (+" + res.points_awarded + " XP synced to your dashboard & leaderboard)"
                  : "Lesson verified: " + res.label + " at " + confNum.toFixed(1) + "% confidence";
              if (self.holdCompleteMsg) {
                self.holdCompleteMsg.textContent = msg;
                self.holdCompleteMsg.style.display = "block";
              }
              self._syncHoldUI("Verified: " + res.label + " (" + confNum.toFixed(1) + "%)");
              self._emit("isl:lesson-completed", {
                slug: slugToComplete,
                label: res.label,
                points_awarded: res.points_awarded,
                already_completed: res.already_completed,
                confidence: confNum,
              });
            }
          })
          .catch(function () {
            delete self.completedTargets[slugToComplete];
          });
      }
    } else {
      // Gentle decay on brief flicker so learners aren't punished for a single blurred frame
      this.holdStreak = Math.max(0, this.holdStreak - 1);
      this._setGuideState(
        "adjust",
        "Saw " + label + " (" + confNum.toFixed(1) + "%) · Adjust posture",
        confNum.toFixed(1) + "%"
      );
      this._syncHoldUI(
        "Detected " + label + " (" + confNum.toFixed(1) + "%) — align hand to match " + (this.targetLabel || this.targetSlug)
      );
    }
  };

  WebRTCCameraController.prototype.captureAndRecognize = function () {
    var self = this;
    if (!this.mediaStream || this.inFlight) return;
    var dataUrl = this._captureROIBase64();
    if (!dataUrl) {
      if (this.autoStreaming) {
        this._scheduleNextAdaptiveCapture(350);
      }
      return;
    }

    this.inFlight = true;
    this._setGuideState("analyzing", "Analyzing hand frame...", "");
    var t0 = performance.now();

    fetch("/api/recognize/", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRFToken": getCookie("csrftoken"),
      },
      body: JSON.stringify({
        frame_data: dataUrl,
        target_slug: this.targetSlug,
        source: "webcam",
      }),
    })
      .then(function (r) {
        return r.json().then(function (j) {
          return { ok: r.ok, body: j };
        });
      })
      .then(function (res) {
        var rttMs = Math.max(50, Math.round(performance.now() - t0));
        self.lastLatencyMs = rttMs;
        self.adaptiveIntervalMs = Math.max(MIN_ADAPTIVE_MS, Math.min(MAX_ADAPTIVE_MS, Math.round(rttMs * 1.8)));

        if (!res.ok) {
          self._showError(res.body && res.body.error ? res.body.error : "Could not check your hand sign. Please try again.");
          self._setGuideState("adjust", "Could not read sign", "");
          return;
        }

        self._showError("");
        self._updateStreamMeta(self.autoStreaming ? "Checking automatically" : "Camera ready");

        self._handleHoldVerification(res.body);
        self._emit("isl:prediction", {
          data: res.body,
          rttMs: rttMs,
          adaptiveIntervalMs: self.adaptiveIntervalMs,
        });
      })
      .catch(function () {
        self._showError("Could not reach the practice service. Please check your connection and try again.");
        self._setGuideState("adjust", "Connection interrupted", "");
      })
      .finally(function () {
        self.inFlight = false;
        if (self.autoStreaming && self.mediaStream) {
          self._scheduleNextAdaptiveCapture(self.adaptiveIntervalMs);
        }
      });
  };

  var instances = {};

  function mountAll() {
    var nodes = document.querySelectorAll("[data-webrtc-camera]");
    nodes.forEach(function (node) {
      if (node.dataset.webrtcMounted === "1") return;
      node.dataset.webrtcMounted = "1";
      var ctrl = new WebRTCCameraController(node);
      if (node.id) {
        instances[node.id] = ctrl;
      }
      node._webrtcController = ctrl;
    });
  }

  window.MudraLabWebRTCCamera = {
    mountAll: mountAll,
    get: function (id) {
      return instances[id] || null;
    },
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountAll);
  } else {
    mountAll();
  }
})();
