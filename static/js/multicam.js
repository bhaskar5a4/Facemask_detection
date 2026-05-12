// ===== multicam.js — Multi-camera management =====

function toggleCamera(camId) {
    const btn = document.getElementById('toggle-' + camId);
    const feed = document.getElementById('feed-' + camId);
    const status = document.getElementById('status-' + camId);
    const img = document.getElementById('img-' + camId);

    if (img) {
        // Camera is running → stop it
        fetch(`/api/camera/stop/${camId}`, { method: 'POST' })
            .then(r => r.json()).then(() => {
                feed.innerHTML = `<div class="feed-placeholder"><span class="placeholder-icon">📷</span><p>Camera is offline</p><button class="btn btn-sm btn-primary" onclick="toggleCamera('${camId}')">Start Camera</button></div>`;
                btn.textContent = '▶️';
                status.className = 'camera-status status-inactive';
                showToast('Camera stopped', 'warning');
            });
    } else {
        // Camera is stopped → start it
        fetch(`/api/camera/start/${camId}`, { method: 'POST' })
            .then(r => r.json()).then(data => {
                if (data.success) {
                    feed.innerHTML = `<img src="/video_feed/${camId}?t=${Date.now()}" alt="Camera Feed" class="feed-img" id="img-${camId}">`;
                    btn.textContent = '⏹️';
                    status.className = 'camera-status status-active';
                    showToast('Camera started!', 'success');
                } else {
                    showToast('Failed to start camera', 'error');
                }
            });
    }
}

function startAllCameras() {
    document.querySelectorAll('[id^="tile-"]').forEach(tile => {
        const camId = tile.id.replace('tile-', '');
        if (!document.getElementById('img-' + camId)) toggleCamera(camId);
    });
}

function stopAllCameras() {
    document.querySelectorAll('[id^="tile-"]').forEach(tile => {
        const camId = tile.id.replace('tile-', '');
        if (document.getElementById('img-' + camId)) toggleCamera(camId);
    });
}

function setGrid(cols) {
    const grid = document.getElementById('camera-grid');
    grid.className = `camera-grid grid-${cols}`;
    document.querySelectorAll('.grid-btn').forEach(b => b.classList.remove('active'));
    document.querySelector(`[data-grid="${cols}"]`).classList.add('active');
}

function fullscreenCamera(camId) {
    const tile = document.getElementById('tile-' + camId);
    if (tile.requestFullscreen) tile.requestFullscreen();
}

function openAddCameraModal() { document.getElementById('add-camera-modal').style.display = 'flex'; }
function closeAddCameraModal() { document.getElementById('add-camera-modal').style.display = 'none'; }

function addCamera() {
    const name = document.getElementById('cam-name').value || 'New Camera';
    const source = document.getElementById('cam-source').value || '1';
    fetch('/api/camera/add', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, source })
    }).then(r => r.json()).then(data => {
        if (data.success) {
            showToast('Camera added!', 'success');
            setTimeout(() => location.reload(), 500);
        } else {
            showToast('Failed to add camera', 'error');
        }
        closeAddCameraModal();
    });
}

function removeCamera(camId) {
    if (!confirm('Remove this camera?')) return;
    fetch(`/api/camera/remove/${camId}`, { method: 'DELETE' })
        .then(r => r.json()).then(() => {
            document.getElementById('tile-' + camId)?.remove();
            showToast('Camera removed', 'warning');
        });
}
