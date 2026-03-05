/* ════════════════════════════════════════════════════════════
   TimeLapseCam — Frontend JavaScript
   Tab switching, AJAX controls, MJPEG preview, polling
   ════════════════════════════════════════════════════════════ */

// ── Globals ──────────────────────────────────────────────────

let selectedRecordingPath = "";
let statusPollTimer = null;

// ── Tab Navigation ───────────────────────────────────────────

document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById("tab-" + btn.dataset.tab).classList.add("active");

        // Load data for tab
        if (btn.dataset.tab === "review") refreshRecordings();
        if (btn.dataset.tab === "settings") loadSettings();
    });
});

// ── Clock ────────────────────────────────────────────────────

function updateClock() {
    const now = new Date();
    document.getElementById("clock").textContent = now.toLocaleTimeString();
}
setInterval(updateClock, 1000);
updateClock();

// ── Camera ───────────────────────────────────────────────────

async function loadCameras() {
    try {
        const res = await fetch("/api/cameras");
        const cameras = await res.json();
        const select = document.getElementById("camera-select");
        select.innerHTML = "";
        if (cameras.length === 0) {
            select.innerHTML = '<option value="">No cameras detected</option>';
            return;
        }
        cameras.forEach(cam => {
            const opt = document.createElement("option");
            opt.value = cam.index;
            opt.textContent = cam.name;
            select.appendChild(opt);
        });
    } catch (e) {
        console.error("Failed to load cameras:", e);
    }
}

document.getElementById("camera-select").addEventListener("change", async function () {
    const idx = parseInt(this.value);
    if (isNaN(idx)) return;
    try {
        await fetch("/api/cameras/select", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ index: idx }),
        });
        // Refresh the MJPEG stream
        const img = document.getElementById("preview-img");
        img.src = "/video_feed?" + Date.now();
    } catch (e) {
        console.error("Camera switch error:", e);
    }
});

// ── Recording ────────────────────────────────────────────────

async function toggleRecording() {
    const btn = document.getElementById("btn-record");
    const isRecording = btn.classList.contains("recording");

    try {
        if (isRecording) {
            btn.disabled = true;
            btn.innerHTML = '<span class="btn-icon">⏳</span> Stopping...';
            const res = await fetch("/api/recording/stop", { method: "POST" });
            const data = await res.json();
            btn.classList.remove("recording");
            btn.innerHTML = '<span class="btn-icon">⏺</span> Start Recording';
            btn.disabled = false;
            document.getElementById("recording-indicator").classList.add("hidden");
            document.getElementById("elapsed-time").classList.add("hidden");
            stopStatusPoll();
            updateStatus(data.message || "Stopped");
        } else {
            btn.disabled = true;
            const res = await fetch("/api/recording/start", { method: "POST" });
            const data = await res.json();
            if (data.status === "ok") {
                btn.classList.add("recording");
                btn.innerHTML = '<span class="btn-icon">⏹</span> Stop Recording';
                document.getElementById("recording-indicator").classList.remove("hidden");
                document.getElementById("elapsed-time").classList.remove("hidden");
                startStatusPoll();
            } else {
                updateStatus("Error: " + data.message);
            }
            btn.disabled = false;
        }
    } catch (e) {
        btn.disabled = false;
        updateStatus("Error: " + e.message);
    }
}

function startStatusPoll() {
    stopStatusPoll();
    statusPollTimer = setInterval(pollStatus, 1000);
}

function stopStatusPoll() {
    if (statusPollTimer) {
        clearInterval(statusPollTimer);
        statusPollTimer = null;
    }
}

async function pollStatus() {
    try {
        const res = await fetch("/api/recording/status");
        const data = await res.json();
        updateStatus(data.status);
        document.getElementById("gdrive-status").textContent = data.gdrive_status;

        if (data.is_recording) {
            const btn = document.getElementById("btn-record");
            if (!btn.classList.contains("recording")) {
                // Sync button state — server is recording but UI doesn't show it
                btn.classList.add("recording");
                btn.innerHTML = '<span class="btn-icon">⏹</span> Stop Recording';
                document.getElementById("recording-indicator").classList.remove("hidden");
                document.getElementById("elapsed-time").classList.remove("hidden");
                startStatusPoll();
            }
            if (data.elapsed_sec !== undefined) {
                const h = Math.floor(data.elapsed_sec / 3600);
                const m = Math.floor((data.elapsed_sec % 3600) / 60);
                const s = data.elapsed_sec % 60;
                document.getElementById("elapsed-time").textContent =
                    `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
            }
        }

        if (!data.is_recording) {
            const btn = document.getElementById("btn-record");
            if (btn.classList.contains("recording")) {
                btn.classList.remove("recording");
                btn.innerHTML = '<span class="btn-icon">⏺</span> Start Recording';
                document.getElementById("recording-indicator").classList.add("hidden");
                document.getElementById("elapsed-time").classList.add("hidden");
                stopStatusPoll();
            }
        }
    } catch (e) {
        // Ignore poll errors
    }
}

function updateStatus(msg) {
    document.getElementById("status-message").textContent = msg;
}

// ── Review ───────────────────────────────────────────────────

async function refreshRecordings() {
    const list = document.getElementById("recordings-list");
    list.innerHTML = '<div class="empty-state">Loading...</div>';

    try {
        const res = await fetch("/api/recordings");
        const recordings = await res.json();

        if (recordings.length === 0) {
            list.innerHTML = '<div class="empty-state">No recordings found</div>';
            return;
        }

        list.innerHTML = recordings.map(r => `
            <div class="file-item ${r.path === selectedRecordingPath ? 'active' : ''}"
                 onclick="selectRecording('${r.path}', '${r.name}')"
                 title="${r.name}">
                <span>${r.has_transcript ? '📝' : '🎬'}</span>
                <span class="file-name">${r.name}</span>
                <span class="file-meta">${r.size_mb}MB</span>
            </div>
        `).join("");
    } catch (e) {
        list.innerHTML = '<div class="empty-state">Error loading recordings</div>';
    }
}

async function selectRecording(path, name) {
    selectedRecordingPath = path;

    // Highlight active
    document.querySelectorAll(".file-item").forEach(el => el.classList.remove("active"));
    event.currentTarget.classList.add("active");

    // Show player
    const player = document.getElementById("video-player");
    const container = document.getElementById("player-container");
    const placeholder = document.getElementById("player-placeholder");
    player.src = "/api/recordings/play/" + encodeURIComponent(name);
    container.classList.remove("hidden");
    placeholder.classList.add("hidden");

    // Enable buttons
    document.getElementById("btn-analyze").disabled = false;
    document.getElementById("btn-transcribe").disabled = false;

    // Load events
    await loadEvents(path);

    // Load transcripts
    await loadTranscripts(path);
}

async function loadEvents(path) {
    const list = document.getElementById("events-list");
    try {
        const res = await fetch("/api/recordings/events?path=" + encodeURIComponent(path));
        const events = await res.json();
        if (events.length === 0) {
            list.innerHTML = '<div class="empty-state">No events — click Detect to analyze</div>';
            return;
        }
        list.innerHTML = events.map(e => `
            <div class="event-item" onclick="seekTo(${e.timestamp_sec})">
                <span class="event-time">${e.timestamp_display}</span>
                <span class="event-desc"><span class="event-type">${e.type}</span>${e.description}</span>
            </div>
        `).join("");
    } catch (e) {
        list.innerHTML = '<div class="empty-state">Error loading events</div>';
    }
}

async function loadTranscripts(path) {
    const listEl = document.getElementById("transcript-list");
    const contentEl = document.getElementById("transcript-content");

    try {
        const res = await fetch("/api/transcripts?path=" + encodeURIComponent(path));
        const transcripts = await res.json();

        if (transcripts.length === 0) {
            listEl.classList.add("hidden");
            contentEl.innerHTML = '<div class="empty-state">No transcript — click Transcribe</div>';
            return;
        }

        listEl.classList.remove("hidden");
        listEl.innerHTML = transcripts.map((t, i) => `
            <span class="transcript-chip ${i === 0 ? 'active' : ''}"
                  onclick="loadTranscriptContent('${t.file_path}', this)">
                ${t.model_name} · ${t.created_date}
            </span>
        `).join("");

        // Load first transcript
        await loadTranscriptContent(transcripts[0].file_path);
    } catch (e) {
        contentEl.innerHTML = '<div class="empty-state">Error loading transcripts</div>';
    }
}

async function loadTranscriptContent(path, chipEl) {
    // Update active chip
    if (chipEl) {
        document.querySelectorAll(".transcript-chip").forEach(c => c.classList.remove("active"));
        chipEl.classList.add("active");
    }

    const contentEl = document.getElementById("transcript-content");
    try {
        const res = await fetch("/api/transcript/content?path=" + encodeURIComponent(path));
        const data = await res.json();

        if (data.segments && data.segments.length > 0) {
            contentEl.innerHTML = data.segments.map(s => `
                <div class="segment-line" onclick="seekTo(${s.start})">
                    <span class="segment-time">${s.time_label}</span>
                    ${s.text}
                </div>
            `).join("");
        } else if (data.text) {
            contentEl.textContent = data.text;
        } else {
            contentEl.innerHTML = '<div class="empty-state">Empty transcript</div>';
        }
    } catch (e) {
        contentEl.innerHTML = '<div class="empty-state">Error loading transcript</div>';
    }
}

function seekTo(seconds) {
    const player = document.getElementById("video-player");
    if (player) {
        player.currentTime = Math.max(0, seconds - 5);
        player.play();
    }
}

async function analyzeRecording() {
    if (!selectedRecordingPath) return;
    const btn = document.getElementById("btn-analyze");
    btn.disabled = true;
    btn.textContent = "⏳ Analyzing...";

    try {
        await fetch("/api/recordings/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: selectedRecordingPath }),
        });
        // Poll for results after a delay
        setTimeout(() => loadEvents(selectedRecordingPath), 3000);
        btn.textContent = "🔍 Detect Objects";
        btn.disabled = false;
    } catch (e) {
        btn.textContent = "❌ Error";
        btn.disabled = false;
    }
}

async function transcribeRecording() {
    if (!selectedRecordingPath) return;
    const model = document.getElementById("whisper-model").value;
    const btn = document.getElementById("btn-transcribe");
    const statusEl = document.getElementById("transcription-status");

    btn.disabled = true;
    btn.textContent = "⏳ Transcribing...";
    statusEl.textContent = `Transcribing with '${model}'... This may take a while.`;
    statusEl.classList.remove("hidden");

    try {
        await fetch("/api/transcribe", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: selectedRecordingPath, model }),
        });
        // Poll for completion
        const pollInterval = setInterval(async () => {
            const transcripts = await (await fetch("/api/transcripts?path=" + encodeURIComponent(selectedRecordingPath))).json();
            if (transcripts.some(t => t.model_name === model)) {
                clearInterval(pollInterval);
                statusEl.textContent = "✅ Transcription complete!";
                btn.textContent = "🎤 Transcribe";
                btn.disabled = false;
                await loadTranscripts(selectedRecordingPath);
            }
        }, 5000);
    } catch (e) {
        statusEl.textContent = "❌ Error: " + e.message;
        btn.textContent = "🎤 Transcribe";
        btn.disabled = false;
    }
}

async function importFiles(input) {
    const files = input.files;
    if (!files || files.length === 0) return;

    const formData = new FormData();
    for (let i = 0; i < files.length; i++) {
        formData.append("file", files[i]);
    }

    try {
        const res = await fetch("/api/import", { method: "POST", body: formData });
        const data = await res.json();
        refreshRecordings();
    } catch (e) {
        console.error("Import error:", e);
    }

    input.value = ""; // Reset
}

// ── Settings ─────────────────────────────────────────────────

async function loadSettings() {
    try {
        const res = await fetch("/api/settings");
        const s = await res.json();

        document.getElementById("set-preview").checked = s.preview_enabled;
        document.getElementById("set-delay").value = s.delay_minutes;
        updateDelay(s.delay_minutes);
        document.getElementById("set-debuglog").checked = s.debug_log;

        // Whisper model
        const modelSel = document.getElementById("set-whisper-model");
        modelSel.value = s.whisper_model;

        // ffmpeg
        document.getElementById("ffmpeg-status").textContent =
            s.ffmpeg_available ? `✅ ${s.ffmpeg_path}` : "❌ Not installed — Run: sudo apt install ffmpeg";

        // rclone
        if (s.rclone_installed && s.rclone_configured) {
            document.getElementById("rclone-status").textContent = "✅ Configured";
        } else if (s.rclone_installed) {
            document.getElementById("rclone-status").textContent = "⚠️ Installed but not configured";
        } else {
            document.getElementById("rclone-status").textContent = "❌ Not installed";
        }
    } catch (e) {
        console.error("Settings load error:", e);
    }
}

async function saveSetting(key, value) {
    try {
        await fetch("/api/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ [key]: value }),
        });
    } catch (e) {
        console.error("Settings save error:", e);
    }
}

function updateDelay(value) {
    const v = parseInt(value);
    document.getElementById("delay-value").textContent = v === 0 ? "Instant" : v + " min";
    saveSetting("DelayStartMinutes", v);
}

function showRcloneSetup() {
    const guide = document.getElementById("rclone-guide");
    guide.classList.toggle("hidden");
}

function installDep(name) {
    loadSettings(); // Just refresh status
}

// ── Init ─────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
    loadCameras();
    pollStatus(); // Initial status check
});
