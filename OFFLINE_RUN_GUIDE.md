# 100% Offline Run Guide (Zero Internet Required)

## Short Answer: Can everything run without internet?
**YES — 100% offline on your localhost.**
- **Zero external URLs / CDNs** in the web app (verified clean).
- **WebRTC works completely offline** because `RTCPeerConnection` uses `iceServers: []` (direct `localhost` / local network candidates — no Google STUN server needed).
- **All AI models are already saved locally:**
  - `models/sign_model.onnx`, `models/labels.json`, `models/model_meta.json`
  - MediaPipe Holistic `complexity=1` models (already cached inside Python packages)
- **All servers are already installed locally:**
  - Python 3.10 + OpenCV + MediaPipe + ONNX Runtime + FastAPI + Uvicorn
  - XAMPP 8.2.12 at `C:\xampp` (Apache + PHP 8.2 + MySQL/MariaDB + phpMyAdmin)
  - Database `sambhav_isl` already created (`webrtc_signals` + `sign_captions`)
  - Web app already deployed to `C:\xampp\htdocs\sambhav_isl\`

> **Important:** You can even turn **Wi-Fi / Airplane Mode ON** and both Standalone and WebRTC (2 tabs on the same laptop) will still work!

---

## Before Running (Checklist)
1. **Only ONE camera app at a time** — close Zoom, Teams, Windows Camera Settings, and Chrome WebRTC tabs before starting Standalone (and close Standalone before starting WebRTC).
2. **Keep your laptop plugged in** for full CPU speed and smooth real-time FPS.
3. **Good lighting + framing** — keep your **face, both shoulders, and both hands** clearly visible.
4. **Do NOT delete or rename** `models/` or `C:\xampp`.

---

## Mode 1: Standalone Webcam App (Offline)
1. Double-click **`start_standalone.bat`** in `c:\Users\LENOVO\Desktop\sign_recog\`
2. Wait 3–5 seconds for the camera window to open.
3. Controls:
   - `C` — Clear transcript
   - `U` — Undo last sign
   - `R` — Reset rolling buffer
   - `M` — Toggle mirror preview
   - `Q` / `ESC` — Quit

---

## Mode 2: WebRTC + PHP + MySQL + Python AI (Full XAMPP Offline Stack)
1. Double-click **`start_xampp_full.bat`** in `c:\Users\LENOVO\Desktop\sign_recog\`  
   *(Automatically starts **Apache**, **MySQL**, the **Python AI Server**, and opens Chrome to `http://localhost/sambhav_isl/`.)*
2. Keep the terminal window open while using the app.
3. **Test Solo:** Click **Start Solo Recognition** → allow camera → sign.
4. **Test 2-Tab WebRTC Call (same laptop, no internet):**
   - **Tab 1:** `http://localhost/sambhav_isl/` → Room ID `room-1` → click **Join WebRTC Call**.
   - **Tab 2:** `http://localhost/sambhav_isl/` → same Room ID `room-1` → click **Join WebRTC Call**.
   - Mute mic/speakers on one tab to prevent echo.
   - Recognized signs appear locally, stream to the other tab over the **WebRTC DataChannel**, and save to **MySQL (`sambhav_isl.sign_captions`)**.
5. **View saved captions in MySQL (optional):** Open `http://localhost/phpmyadmin/` → `sambhav_isl` → `sign_captions`.
6. **Stop when finished:** Close the Python terminal window, and (if desired) stop Apache/MySQL from `C:\xampp\xampp-control.exe`.

---

## Mode 3: WebRTC + Python Only (No XAMPP Needed)
1. Double-click **`start_webrtc.bat`** in `c:\Users\LENOVO\Desktop\sign_recog\`
2. Chrome opens automatically to **`http://127.0.0.1:8765/`** (uses built-in WebSocket signaling relay instead of PHP/MySQL).
3. Use **Start Solo Recognition** or open **2 tabs** with the same Room ID and click **Join WebRTC Call**.

---

## Quick Troubleshooting
| Problem | Fix |
|---|---|
| **Camera light on, black video / "Camera is in use"** | Close `start_standalone.bat`, Zoom, Camera Settings, or extra camera tabs, then retry. |
| **`AI: Error (is server_ws running?)`** | Make sure the black `start_webrtc.bat` / `start_xampp_full.bat` window is still open. |
| **Old UI / code showing in Chrome** | Press **`Ctrl + Shift + R`** to hard-refresh. |
| **WebRTC misses fast signs or adds extra words** | Adjust the **Threshold** slider (`0.50–0.58` for faster detection, `0.65` for stricter). |
| **2 different laptops on local Wi-Fi (no internet)** | Browsers require `https://` for webcam access on non-localhost IPs; on the **same laptop** (`localhost` / `127.0.0.1`), HTTP works directly! |
| **Want to re-check XAMPP services manually** | Run `C:\xampp\xampp-control.exe`. |
