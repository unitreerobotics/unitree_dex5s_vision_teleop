// Browser-only tab capture. No recording data is sent to the showcase server.
(() => {
  const button = document.getElementById('record');
  const label = document.getElementById('record-label');
  const timer = document.getElementById('record-time');
  const notice = document.getElementById('record-notice');
  const message = document.getElementById('record-message');
  const download = document.getElementById('record-download');
  let recorder;
  let interval;

  function dismiss() {
    notice.hidden = true;
    if (download.href) URL.revokeObjectURL(download.href);
    download.removeAttribute('href');
    download.hidden = true;
  }
  document.getElementById('record-dismiss').onclick = dismiss;

  function notify(text) {
    setLabel(message, text);
    notice.hidden = false;
  }

  function warnOnLeave(event) {
    event.preventDefault();
    event.returnValue = true;
  }

  function reset(stream) {
    clearInterval(interval);
    stream?.getTracks().forEach(track => track.stop());
    window.removeEventListener('beforeunload', warnOnLeave);
    recorder = null;
    timer.hidden = true;
    button.disabled = false;
    button.setAttribute('aria-pressed', 'false');
    setLabel(label, '录屏');
  }

  function stop() {
    if (!recorder || recorder.state === 'inactive') return;
    button.disabled = true;
    setLabel(label, '正在保存…');
    recorder.stop();
  }

  button.onclick = async () => {
    if (recorder) return stop();
    dismiss();
    if (!navigator.mediaDevices?.getDisplayMedia || !window.MediaRecorder) {
      notify('当前环境不支持录屏，请使用新版 Chrome 或 Edge 通过 localhost、127.0.0.1 或 HTTPS 访问。');
      return;
    }

    button.disabled = true;
    setLabel(label, '选择画面…');
    let stream;
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({
        video: {displaySurface: 'browser', frameRate: {ideal: 30, max: 30}},
        audio: false,
        preferCurrentTab: true,
        selfBrowserSurface: 'include',
        monitorTypeSurfaces: 'exclude',
        surfaceSwitching: 'exclude',
      });
      const mimeType = ['video/mp4;codecs=avc1.42E01E', 'video/webm;codecs=vp8', 'video/webm']
        .find(type => MediaRecorder.isTypeSupported(type));
      recorder = new MediaRecorder(stream, mimeType ? {mimeType} : {});
      const chunks = [];
      let interrupted = false;
      recorder.ondataavailable = event => {
        if (event.data.size) chunks.push(event.data);
      };
      recorder.onerror = () => { interrupted = true; };
      recorder.onstop = () => {
        // The final dataavailable event precedes stop, including browser-initiated stops.
        const type = chunks[0]?.type || recorder.mimeType;
        reset(stream);
        if (!chunks.length) return notify('未能录制视频，请重试。');
        const extension = type.startsWith('video/mp4') ? 'mp4' : 'webm';
        download.href = URL.createObjectURL(new Blob(chunks, {type}));
        download.download = 'Dex5-S-' + new Date().toISOString().replace(/[:.]/g, '-') + '.' + extension;
        download.hidden = false;
        notify(interrupted ? '录屏中断，已保留可用片段。' : '录屏已结束，若未自动下载，请点击下载视频。');
        download.click();
      };
      stream.getVideoTracks()[0].addEventListener('ended', stop, {once: true});
      recorder.start(1000);
      window.addEventListener('beforeunload', warnOnLeave);
      button.disabled = false;
      button.setAttribute('aria-pressed', 'true');
      setLabel(label, '停止录屏');
      const started = performance.now();
      timer.hidden = false;
      timer.textContent = '00:00';
      interval = setInterval(() => {
        const seconds = Math.floor((performance.now() - started) / 1000);
        timer.textContent = [Math.floor(seconds / 60), seconds % 60]
          .map(n => String(n).padStart(2, '0')).join(':');
      }, 1000);
    } catch (error) {
      reset(stream);
      notify(['NotAllowedError', 'AbortError'].includes(error.name)
        ? '已取消录屏或未授予共享权限。' : '未能录制视频，请重试。');
    }
  };
})();
