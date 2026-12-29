<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sambhav — Offline ISL WebRTC + Sign Recognition</title>
  <link rel="stylesheet" href="style.css?v=6" />
</head>
<body>
  <header class="topbar">
    <div class="brand">Sambhav <span>ISL Real-Time (Offline)</span></div>
    <div class="controls">
      <input id="roomInput" type="text" value="room-1" placeholder="Room ID" />
      <input id="wsInput" type="text" placeholder="ws://127.0.0.1:8765/ws/recognize" />
      <select id="preprocessSelect" title="Optional background / edge mode (Normal RGB is fastest & most accurate)">
        <option value="normal" selected>Normal RGB (Best Accuracy)</option>
        <option value="bg_isolate">BG Isolate (Crowded Env)</option>
        <option value="gray_edge">Grayscale + Edge Boost</option>
        <option value="edge_view">Edge Preview + BG Isolate</option>
      </select>
      <button id="btnSolo" class="btn primary">Start Solo Recognition</button>
      <button id="btnCall" class="btn accent">Join WebRTC Call</button>
      <button id="btnHangup" class="btn danger" disabled>Stop</button>
    </div>
  </header>

  <main class="grid">
    <section class="video-card">
      <div class="card-head">
        <span>Your Camera (Local)</span>
        <span id="trackPills" class="pills">
          <span id="pillPose" class="pill">Pose</span>
          <span id="pillLH" class="pill">LH</span>
          <span id="pillRH" class="pill">RH</span>
          <span id="pillFace" class="pill">Face</span>
        </span>
        <span id="wsBadge" class="badge">AI: Disconnected</span>
      </div>
      <div class="video-wrap">
        <video id="localVideo" autoplay playsinline muted></video>
        <canvas id="landmarkCanvas" class="landmark-overlay"></canvas>
        <div id="localOverlay" class="caption-overlay">Start camera to recognize ISL signs</div>
      </div>
      <div class="stats-row">
        <div>Detected: <strong id="localLabel">—</strong></div>
        <div>Status: <strong id="localConf">Ready</strong></div>
        <div>Latency: <strong id="localMs">0 ms</strong></div>
        <div>
          <label>Threshold
            <input id="threshSlider" type="range" min="0.20" max="0.85" step="0.01" value="0.35" />
            <span id="threshVal">0.35</span>
          </label>
        </div>
      </div>
      <div id="top3Box" class="top3"></div>
    </section>

    <section class="video-card">
      <div class="card-head">
        <span>Remote Peer (WebRTC)</span>
        <span id="rtcBadge" class="badge">WebRTC: Idle</span>
      </div>
      <div class="video-wrap">
        <video id="remoteVideo" autoplay playsinline></video>
        <div id="remoteOverlay" class="caption-overlay">Waiting for peer captions...</div>
      </div>
      <div class="stats-row">
        <label class="inline-check">
          <input id="saveDbCheck" type="checkbox" checked /> Save to MySQL
        </label>
        <label class="inline-check">
          <input id="speakLocalCheck" type="checkbox" checked /> Speak my signs
        </label>
        <label class="inline-check">
          <input id="speakCheck" type="checkbox" checked /> Speak peer signs
        </label>
        <label class="inline-check">
          <input id="sentenceModeCheck" type="checkbox" /> Sentence mode (pause)
        </label>
      </div>
    </section>
  </main>

  <section class="transcript-panel">
    <div class="transcript-head">
      <h3>Live Transcript &amp; Speech (Offline TTS)</h3>
      <div class="t-actions">
        <button id="btnSpeakSentence" class="btn small accent">Speak Sentence</button>
        <button id="btnStopSpeech" class="btn small danger">Stop Speech</button>
        <button id="btnUndo" class="btn small">Undo</button>
        <button id="btnClear" class="btn small">Clear</button>
      </div>
    </div>
    <div id="sentenceBox" class="sentence-box">Recognized signs will build a live sentence here...</div>
    <div id="historyBox" class="history-box"></div>
  </section>

  <canvas id="captureCanvas" width="480" height="360" hidden></canvas>
  <script src="app.js?v=11"></script>
</body>
</html>
