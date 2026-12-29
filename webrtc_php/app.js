(() => {
  const $ = (id) => document.getElementById(id);

  const localVideo = $('localVideo');
  const remoteVideo = $('remoteVideo');
  const canvas = $('captureCanvas');
  const ctx = canvas.getContext('2d');

  const wsBadge = $('wsBadge');
  const rtcBadge = $('rtcBadge');
  const localOverlay = $('localOverlay');
  const remoteOverlay = $('remoteOverlay');
  const localLabel = $('localLabel');
  const localConf = $('localConf');
  const localMs = $('localMs');
  const top3Box = $('top3Box');
  const sentenceBox = $('sentenceBox');
  const historyBox = $('historyBox');
  const roomInput = $('roomInput');
  const wsInput = $('wsInput');
  const threshSlider = $('threshSlider');
  const threshVal = $('threshVal');
  const saveDbCheck = $('saveDbCheck');
  const speakCheck = $('speakCheck');
  const speakLocalCheck = $('speakLocalCheck');
  const sentenceModeCheck = $('sentenceModeCheck');
  const preprocessSelect = $('preprocessSelect');

  const defaultWs = `ws://${window.location.hostname || '127.0.0.1'}:8765/ws/recognize`;
  wsInput.value = defaultWs;

  const myId = 'u_' + Math.random().toString(36).slice(2, 10);
  let localStream = null;
  let ws = null;
  let pc = null;
  let dc = null;
  let pollTimer = null;
  let captureTimer = null;
  let lastSignalId = 0;
  let waitingForReply = false;
  let transcriptItems = [];

  // Offline TTS state (deduplication + sentence-level pause flush)
  let lastSpoken = { local: { text: '', ts: 0 }, remote: { text: '', ts: 0 } };
  let phraseBuf = { local: [], remote: [] };
  let phraseTimer = { local: null, remote: null };
  const TTS_REPEAT_COOLDOWN_MS = 2500;
  const TTS_PHRASE_PAUSE_MS = 2000;

  function setBadge(el, text, cls) {
    el.textContent = text;
    el.className = 'badge ' + (cls || '');
  }

  const HAND_CONN = [
    [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
    [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17],
  ];
  const POSE_CONN = [[0,1],[0,2],[2,4],[1,3],[3,5],[0,6],[1,7],[6,7]];
  const lmCanvas = $('landmarkCanvas');
  const lmCtx = lmCanvas ? lmCanvas.getContext('2d') : null;

  function drawLandmarksOverlay(lm) {
    if (!lmCanvas || !lmCtx) return;
    const vw = localVideo.videoWidth || 640;
    const vh = localVideo.videoHeight || 480;
    if (lmCanvas.width !== vw || lmCanvas.height !== vh) {
      lmCanvas.width = vw;
      lmCanvas.height = vh;
    }
    lmCtx.clearRect(0, 0, vw, vh);
    const pill = (id, on) => { const el = $(id); if (el) el.className = on ? 'pill on' : 'pill'; };
    if (!lm) {
      pill('pillPose', false); pill('pillLH', false); pill('pillRH', false); pill('pillFace', false);
      return;
    }
    pill('pillPose', !!lm.pose);
    pill('pillLH', !!lm.lh);
    pill('pillRH', !!lm.rh);
    pill('pillFace', !!lm.face);

    const drawSkel = (pts, conns, lineCol, dotCol, lw) => {
      if (!pts) return;
      lmCtx.strokeStyle = lineCol;
      lmCtx.lineWidth = lw;
      lmCtx.beginPath();
      for (const [a, b] of conns) {
        if (!pts[a] || !pts[b]) continue;
        lmCtx.moveTo(pts[a][0] * vw, pts[a][1] * vh);
        lmCtx.lineTo(pts[b][0] * vw, pts[b][1] * vh);
      }
      lmCtx.stroke();
      lmCtx.fillStyle = dotCol;
      for (const p of pts) {
        lmCtx.beginPath();
        lmCtx.arc(p[0] * vw, p[1] * vh, 3.2, 0, Math.PI * 2);
        lmCtx.fill();
      }
    };
    drawSkel(lm.pose, POSE_CONN, '#f5c542', '#ffd966', 2);
    drawSkel(lm.lh, HAND_CONN, '#b9ffd0', '#22e078', 2);
    drawSkel(lm.rh, HAND_CONN, '#cce0ff', '#3b9eff', 2);
  }

  function cleanLabel(label) {
    return String(label || '').replace(/_/g, ' ').trim();
  }

  let serverTtsReady = false;
  const isLocalHost = ['localhost', '127.0.0.1'].includes(window.location.hostname);

  function speakText(text, source = 'local', force = false) {
    const clean = cleanLabel(text);
    if (!clean) return;
    const now = Date.now();
    const prev = lastSpoken[source] || { text: '', ts: 0 };
    if (!force && prev.text.toLowerCase() === clean.toLowerCase() && (now - prev.ts) < TTS_REPEAT_COOLDOWN_MS) {
      return;
    }
    lastSpoken[source] = { text: clean, ts: now };

    // On localhost, prefer native Windows SAPI5 via server_ws.py (100% reliable, never muted by Chrome!)
    if (isLocalHost && serverTtsReady && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ cmd: 'speak', text: clean }));
      return;
    }

    if (!('speechSynthesis' in window)) return;
    try {
      if (window.speechSynthesis.paused) window.speechSynthesis.resume();
      const u = new SpeechSynthesisUtterance(clean);
      const voices = window.speechSynthesis.getVoices() || [];
      const localVoice =
        voices.find((v) => v.localService && /en-IN/i.test(v.lang)) ||
        voices.find((v) => v.localService && /^en/i.test(v.lang)) ||
        voices.find((v) => /^en/i.test(v.lang));
      if (localVoice) u.voice = localVoice;
      u.rate = 1.02;
      window.speechSynthesis.speak(u);
    } catch (_) {}
  }

  function stopSpeech() {
    if (ws && ws.readyState === WebSocket.OPEN && serverTtsReady) {
      ws.send(JSON.stringify({ cmd: 'stop_speak' }));
    }
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    if (phraseTimer.local) { clearTimeout(phraseTimer.local); phraseTimer.local = null; }
    if (phraseTimer.remote) { clearTimeout(phraseTimer.remote); phraseTimer.remote = null; }
  }

  function queueSpeechForSign(label, source) {
    const clean = cleanLabel(label);
    if (!clean) return;
    const buf = phraseBuf[source];
    if (!buf.length || buf[buf.length - 1].toLowerCase() !== clean.toLowerCase()) {
      buf.push(clean);
    }
    const enabled = source === 'remote' ? speakCheck.checked : speakLocalCheck.checked;
    if (!enabled) return;

    if (sentenceModeCheck.checked) {
      if (phraseTimer[source]) clearTimeout(phraseTimer[source]);
      phraseTimer[source] = setTimeout(() => {
        const phrase = buf.splice(0, buf.length).join(' ');
        if (phrase) speakText(phrase, source, true);
      }, TTS_PHRASE_PAUSE_MS);
    } else {
      speakText(clean, source, false);
    }
  }

  function renderTranscript() {
    const sentence = transcriptItems.map((t) => t.label).join(' ');
    sentenceBox.textContent = sentence || 'Recognized signs will build a live sentence here...';
    historyBox.innerHTML = '';
    for (const item of transcriptItems.slice(-25)) {
      const chip = document.createElement('span');
      chip.className = item.source === 'remote' ? 'chip remote' : 'chip local';
      chip.textContent = `${item.source === 'remote' ? 'Peer' : 'You'}: ${item.label}`;
      historyBox.appendChild(chip);
    }
  }

  const isPythonMode = window.location.port === '8765';

  async function saveCaptionDb(senderId, label, confidence) {
    if (!saveDbCheck.checked || isPythonMode) return;
    try {
      await fetch('signaling.php?action=save_caption', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          room_id: roomInput.value.trim() || 'room-1',
          sender_id: senderId,
          sign_label: label,
          confidence: confidence,
        }),
      });
    } catch (_) {
      // Non-fatal if MySQL table isn't imported yet
    }
  }

  async function startCamera() {
    if (localStream) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Browser blocked camera API — open http://127.0.0.1:8765/ directly.');
    }
    try {
      localStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: true,
      });
    } catch (e) {
      // Fallback to video-only if microphone permission/device caused the failure
      try {
        localStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
          audio: false,
        });
      } catch (e2) {
        if (e2.name === 'NotReadableError' || e2.name === 'AbortError') {
          throw new Error('Camera is in use by another app (close app_standalone.py / Zoom / Camera Settings), then click retry.');
        }
        if (e2.name === 'NotAllowedError') {
          throw new Error('Camera permission denied — allow Camera in Chrome site settings.');
        }
        throw new Error(`Camera error (${e2.name}): ${e2.message}`);
      }
    }
    localVideo.srcObject = localStream;
    await localVideo.play();
  }

  let frameLoopActive = false;
  let lastSendTs = 0;

  function connectAI() {
    if (ws && ws.readyState === WebSocket.OPEN) return;
    ws = new WebSocket(wsInput.value.trim() || defaultWs);
    ws.binaryType = 'arraybuffer';
    setBadge(wsBadge, 'AI: Connecting...', 'warn');

    ws.onopen = () => {
      setBadge(wsBadge, 'AI: Ready', 'ok');
      waitingForReply = false;
      // Only send set_preprocess if user explicitly selected non-default mode
      if (preprocessSelect && preprocessSelect.value !== 'normal') {
        ws.send(JSON.stringify({ cmd: 'set_preprocess', value: preprocessSelect.value }));
      }
      // Sync slider value only if user adjusted it from default
      if (threshSlider && parseFloat(threshSlider.value) !== 0.35) {
        ws.send(JSON.stringify({ cmd: 'set_threshold', value: parseFloat(threshSlider.value) }));
      }
      startFrameLoop();
    };

    ws.onmessage = (evt) => {
      let data;
      try { data = JSON.parse(evt.data); } catch { return; }

      if (data.type === 'ready') {
        serverTtsReady = !!data.server_tts;
        setBadge(wsBadge, `AI: Ready (${data.num_classes} signs)`, 'ok');
        if (threshSlider && typeof data.threshold === 'number') {
          threshSlider.value = data.threshold.toFixed(2);
          threshVal.textContent = data.threshold.toFixed(2);
        }
        return;
      }
      if (data.type === 'ack') {
        if (data.cmd === 'clear') {
          transcriptItems = transcriptItems.filter((t) => t.source === 'remote');
          phraseBuf.local = [];
          renderTranscript();
        }
        return;
      }
      if (data.type !== 'prediction') return;

      // Immediately pipeline next frame as soon as this prediction finishes (zero polling lag!)
      waitingForReply = false;
      drawLandmarksOverlay(data.landmarks);

      localMs.textContent = `${data.infer_ms || 0} ms`;

      if (data.guidance && data.guidance.text) {
        top3Box.innerHTML = `<span class="t3" style="color:#fcd34d;border-color:#f59e0b">${data.guidance.text}</span>`;
        if (speakLocalCheck.checked) speakText(data.guidance.text, 'guide', true);
      }

      if (data.state === 'idle') {
        localLabel.textContent = '—';
        localConf.textContent = 'Ready';
        localOverlay.textContent = data.guidance ? data.guidance.text : 'Raise hands to sign...';
        localOverlay.className = 'caption-overlay';
      } else if (data.state === 'detected') {
        const nice = cleanLabel(data.current_label);
        localLabel.textContent = nice;
        localConf.textContent = 'Locked';
        localOverlay.textContent = nice;
        localOverlay.className = 'caption-overlay active';
        top3Box.innerHTML = '';
      } else {
        localLabel.textContent = 'Signing...';
        localConf.textContent = 'Active';
        localOverlay.textContent = data.guidance ? data.guidance.text : 'Recognizing sign...';
        localOverlay.className = 'caption-overlay';
      }

      if (data.emitted_label) {
        transcriptItems.push({ source: 'local', label: cleanLabel(data.emitted_label), prob: data.confidence });
        renderTranscript();
        queueSpeechForSign(data.emitted_label, 'local');
        saveCaptionDb(myId, data.emitted_label, data.confidence);
        if (dc && dc.readyState === 'open') {
          dc.send(JSON.stringify({
            type: 'caption',
            label: data.emitted_label,
            confidence: data.confidence,
            sentence: data.sentence,
          }));
        }
      }

      if (frameLoopActive) sendNextFrame();
    };

    ws.onerror = () => setBadge(wsBadge, 'AI: Error (is server_ws running?)', 'err');
    ws.onclose = () => {
      setBadge(wsBadge, 'AI: Disconnected', '');
      stopFrameLoop();
    };
  }

  function sendNextFrame() {
    if (!frameLoopActive || !ws || ws.readyState !== WebSocket.OPEN || waitingForReply) return;
    if (!localVideo.videoWidth || localVideo.readyState < 2) return;
    const targetW = 480; // Exact match to training extraction & standalone SignRecognizer default!
    const targetH = Math.round(targetW * (localVideo.videoHeight / localVideo.videoWidth));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.drawImage(localVideo, 0, 0, canvas.width, canvas.height);
    waitingForReply = true;
    lastSendTs = Date.now();
    canvas.toBlob(
      (blob) => {
        if (!blob || !ws || ws.readyState !== WebSocket.OPEN) {
          waitingForReply = false;
          return;
        }
        blob.arrayBuffer().then((buf) => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(buf);
          } else {
            waitingForReply = false;
          }
        }).catch(() => { waitingForReply = false; });
      },
      'image/jpeg',
      0.82
    );
  }

  function startFrameLoop() {
    stopFrameLoop();
    frameLoopActive = true;
    sendNextFrame();
    // Lightweight watchdog restarts capture if video wasn't ready initially or a frame stalled
    captureTimer = setInterval(() => {
      if (!frameLoopActive || !ws || ws.readyState !== WebSocket.OPEN) return;
      if (waitingForReply && (Date.now() - lastSendTs) > 800) {
        waitingForReply = false;
      }
      if (!waitingForReply) sendNextFrame();
    }, 100);
  }

  function stopFrameLoop() {
    frameLoopActive = false;
    if (captureTimer) { clearInterval(captureTimer); captureTimer = null; }
    waitingForReply = false;
  }

  let signalWs = null;

  // ── Offline WebRTC signaling (auto: Python WS relay on :8765, PHP/MySQL on XAMPP) ─
  async function sendSignal(msgType, payload) {
    if (isPythonMode && signalWs && signalWs.readyState === WebSocket.OPEN) {
      signalWs.send(JSON.stringify({ sender_id: myId, msg_type: msgType, payload }));
      return;
    }
    await fetch('signaling.php?action=send', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        room_id: roomInput.value.trim() || 'room-1',
        sender_id: myId,
        msg_type: msgType,
        payload,
      }),
    });
  }

  function setupDataChannel(channel) {
    dc = channel;
    dc.onopen = () => setBadge(rtcBadge, 'WebRTC: Connected (Captions Live)', 'ok');
    dc.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === 'caption' && msg.label) {
          remoteOverlay.textContent = cleanLabel(msg.label);
          remoteOverlay.className = 'caption-overlay active';
          transcriptItems.push({ source: 'remote', label: msg.label, prob: msg.confidence });
          renderTranscript();
          queueSpeechForSign(msg.label, 'remote');
        }
      } catch (_) {}
    };
  }

  async function handleSignalMessage(m) {
    if (m.msg_type === 'offer') {
      await pc.setRemoteDescription(new RTCSessionDescription(m.payload));
      const answer = await pc.createAnswer();
      await pc.setLocalDescription(answer);
      await sendSignal('answer', answer);
    } else if (m.msg_type === 'answer') {
      await pc.setRemoteDescription(new RTCSessionDescription(m.payload));
    } else if (m.msg_type === 'candidate') {
      try { await pc.addIceCandidate(new RTCIceCandidate(m.payload)); } catch (_) {}
    }
  }

  async function startWebRTC() {
    await startCamera();
    connectAI();
    const room = roomInput.value.trim() || 'room-1';
    lastSignalId = 0;

    // Empty iceServers works 100% offline on localhost & same-LAN Wi-Fi!
    pc = new RTCPeerConnection({ iceServers: [] });
    localStream.getTracks().forEach((t) => pc.addTrack(t, localStream));

    pc.ontrack = (evt) => {
      if (remoteVideo.srcObject !== evt.streams[0]) {
        remoteVideo.srcObject = evt.streams[0];
      }
    };
    pc.onicecandidate = (evt) => {
      if (evt.candidate) sendSignal('candidate', evt.candidate);
    };
    pc.onconnectionstatechange = () => {
      setBadge(rtcBadge, `WebRTC: ${pc.connectionState}`, pc.connectionState === 'connected' ? 'ok' : 'warn');
    };
    pc.ondatachannel = (evt) => setupDataChannel(evt.channel);

    setBadge(rtcBadge, 'WebRTC: Joining...', 'warn');

    if (isPythonMode) {
      // Zero-XAMPP offline signaling via built-in FastAPI WebSocket relay
      const sigUrl = `ws://${window.location.host}/ws/signal/${encodeURIComponent(room)}`;
      signalWs = new WebSocket(sigUrl);
      signalWs.onmessage = async (evt) => {
        let m;
        try { m = JSON.parse(evt.data); } catch { return; }
        if (m.type === 'peer_joined') {
          // Existing peer creates offer when newcomer arrives
          if (!dc) setupDataChannel(pc.createDataChannel('isl-captions'));
          const offer = await pc.createOffer();
          await pc.setLocalDescription(offer);
          await sendSignal('offer', offer);
          return;
        }
        if (m.msg_type && m.sender_id !== myId) {
          await handleSignalMessage(m);
        }
      };
      return;
    }

    // XAMPP PHP/MySQL signaling mode
    const pollResp = await fetch(
      `signaling.php?action=poll&room_id=${encodeURIComponent(room)}&sender_id=${encodeURIComponent(myId)}&after_id=0`
    ).then((r) => r.json());

    const existingOffer = (pollResp.messages || []).find((m) => m.msg_type === 'offer');
    if (existingOffer) {
      for (const m of pollResp.messages) {
        lastSignalId = Math.max(lastSignalId, m.id);
        await handleSignalMessage(m);
      }
    } else {
      setupDataChannel(pc.createDataChannel('isl-captions'));
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      await sendSignal('offer', offer);
    }

    pollTimer = setInterval(async () => {
      if (!pc) return;
      try {
        const res = await fetch(
          `signaling.php?action=poll&room_id=${encodeURIComponent(room)}&sender_id=${encodeURIComponent(myId)}&after_id=${lastSignalId}`
        ).then((r) => r.json());
        for (const m of res.messages || []) {
          lastSignalId = Math.max(lastSignalId, m.id);
          await handleSignalMessage(m);
        }
      } catch (_) {}
    }, 600);
  }

  function stopAll() {
    stopFrameLoop();
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    if (signalWs) { try { signalWs.close(); } catch (_) {} signalWs = null; }
    if (dc) { try { dc.close(); } catch (_) {} dc = null; }
    if (pc) { try { pc.close(); } catch (_) {} pc = null; }
    if (ws) { try { ws.close(); } catch (_) {} ws = null; }
    if (localStream) { localStream.getTracks().forEach((t) => t.stop()); localStream = null; }
    localVideo.srcObject = null;
    remoteVideo.srcObject = null;
    setBadge(rtcBadge, 'WebRTC: Idle', '');
    $('btnSolo').disabled = false;
    $('btnCall').disabled = false;
    $('btnHangup').disabled = true;
  }

  $('btnSolo').onclick = async () => {
    try {
      localOverlay.textContent = 'Opening camera...';
      await startCamera();
      connectAI();
      $('btnSolo').disabled = true;
      $('btnHangup').disabled = false;
    } catch (err) {
      localOverlay.textContent = err.message || String(err);
      localOverlay.className = 'caption-overlay';
      setBadge(wsBadge, 'Camera Error', 'err');
    }
  };
  $('btnCall').onclick = async () => {
    try {
      localOverlay.textContent = 'Opening camera...';
      await startWebRTC();
      $('btnSolo').disabled = true;
      $('btnCall').disabled = true;
      $('btnHangup').disabled = false;
    } catch (err) {
      localOverlay.textContent = err.message || String(err);
      localOverlay.className = 'caption-overlay';
      setBadge(rtcBadge, 'Camera Error', 'err');
    }
  };
  $('btnHangup').onclick = stopAll;

  $('btnClear').onclick = () => {
    transcriptItems = [];
    phraseBuf.local = [];
    phraseBuf.remote = [];
    stopSpeech();
    renderTranscript();
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ cmd: 'clear' }));
  };
  $('btnUndo').onclick = () => {
    transcriptItems.pop();
    renderTranscript();
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ cmd: 'undo' }));
  };
  $('btnSpeakSentence').onclick = () => {
    const full = transcriptItems.map((t) => cleanLabel(t.label)).join(' ').trim();
    if (full) speakText(full, 'local', true);
  };
  $('btnStopSpeech').onclick = stopSpeech;
  if (preprocessSelect) {
    preprocessSelect.onchange = () => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ cmd: 'set_preprocess', value: preprocessSelect.value }));
      }
    };
  }
  threshSlider.oninput = () => {
    const v = parseFloat(threshSlider.value);
    threshVal.textContent = v.toFixed(2);
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ cmd: 'set_threshold', value: v }));
    }
  };
})();
