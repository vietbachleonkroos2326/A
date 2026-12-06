const video = document.querySelector('#video');
const startButton = document.querySelector('#start');
const stopButton = document.querySelector('#stop');
const statusText = document.querySelector('#status');
const prediction = document.querySelector('#prediction');
const scoreList = document.querySelector('#scores');
const latency = document.querySelector('#latency');
const placeholder = document.querySelector('#placeholder');
const canvas = document.createElement('canvas');
const context = canvas.getContext('2d', { alpha: false });
let stream;
let session = null;

function stopCamera(message = 'Camera đang tắt.') {
  session?.abort();
  session = null;
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  startButton.disabled = false;
  stopButton.disabled = true;
  placeholder.hidden = false;
  statusText.textContent = message;
  prediction.textContent = '—';
  latency.textContent = '';
  scoreList.replaceChildren();
}

function render(result) {
  const top = result.scores[0];
  prediction.textContent = !result.detected ? 'Chưa thấy mặt'
    : top.score < 0.55 ? 'Chưa đủ tự tin' : top.label;
  latency.textContent = `Xử lý: ${result.latency_ms} ms`;
  scoreList.replaceChildren(...result.scores.map(({ label, score }) => {
    const row = document.createElement('li');
    const heading = document.createElement('div');
    heading.className = 'score-label';
    const name = document.createElement('span');
    name.textContent = label;
    const percentage = document.createElement('span');
    percentage.textContent = `${(100 * score).toFixed(1)}%`;
    heading.append(name, percentage);
    const bar = document.createElement('progress');
    bar.max = 1;
    bar.value = score;
    bar.setAttribute('aria-label', label);
    row.append(heading, bar);
    return row;
  }));
}

async function classifyFrames(signal) {
  while (!signal.aborted) {
    if (video.readyState >= 2 && video.videoWidth) {
      const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
      canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
      canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const image = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.84));
      if (signal.aborted) return;
      if (!image) throw new Error('Không chụp được khung hình.');
      let response;
      try {
        response = await fetch('/api/predict', {
          method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: image, signal,
        });
      } catch (error) {
        if (signal.aborted) return;
        throw new Error('Mất kết nối với Python. Kiểm tra cửa sổ PowerShell đang chạy app.py.');
      }
      if (!response.headers.get('content-type')?.includes('application/json')) {
        throw new Error(`API trả về HTTP ${response.status}. Hãy mở đúng URL được app.py in ra.`);
      }
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || `API trả về HTTP ${response.status}.`);
      if (!signal.aborted) render(result);
    }
    await new Promise(resolve => setTimeout(resolve, 160));
  }
}

async function checkBackend(signal) {
  const help = 'Chưa kết nối được Python. Chạy app.py rồi mở đúng địa chỉ được in trong PowerShell.';
  try {
    const response = await fetch('/api/health', { signal, cache: 'no-store' });
    if (!response.ok) throw new Error();
    const result = await response.json();
    if (result.service !== 'webcam-vit' || !result.ready) throw new Error();
  } catch {
    if (!signal.aborted) throw new Error(help);
  }
}

function cameraError(error) {
  switch (error.name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Chưa có quyền camera. Cho phép camera trong trình duyệt và Windows Settings.';
    case 'NotFoundError':
      return 'Windows chưa phát hiện webcam. Kiểm tra kết nối hoặc công tắc che webcam.';
    case 'NotReadableError':
      return 'Không đọc được webcam. Đóng ứng dụng khác đang dùng camera rồi thử lại.';
    default:
      return error.message || 'Không mở được camera.';
  }
}

startButton.addEventListener('click', async () => {
  if (!['localhost', '127.0.0.1'].includes(location.hostname)) {
    statusText.textContent = 'Chạy app.py rồi mở địa chỉ localhost trong PowerShell, ví dụ http://127.0.0.1:8000.';
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    statusText.textContent = 'Hãy mở ứng dụng qua địa chỉ localhost được in trong terminal.';
    return;
  }
  startButton.disabled = true;
  stopButton.disabled = false;
  statusText.textContent = 'Đang kiểm tra kết nối Python…';
  const controller = new AbortController();
  session = controller;

  try {
    await checkBackend(controller.signal);
    if (controller.signal.aborted) return;
    statusText.textContent = 'Đang mở camera…';
    const pending = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
    });
    if (controller.signal.aborted) {
      pending.getTracks().forEach(track => track.stop());
      return;
    }
    stream = pending;
    video.srcObject = stream;
    await video.play();
    if (controller.signal.aborted) return;
    placeholder.hidden = true;
    statusText.textContent = 'Camera đang bật.';
    await classifyFrames(controller.signal);
  } catch (error) {
    if (!controller.signal.aborted) stopCamera(cameraError(error));
  }
});
stopButton.addEventListener('click', () => stopCamera());
window.addEventListener('pagehide', () => stopCamera());
