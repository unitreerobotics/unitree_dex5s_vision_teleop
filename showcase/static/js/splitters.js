// The two-card and stacked layouts each keep their own proportions.
(() => {
  const grid = document.getElementById('views');
  const [start, end, rows] = grid.querySelectorAll('.splitter');
  let key, columns, stacked, drag;
  const sizes = new Map();
  const clamp = (n, lo, hi) => Math.max(lo, Math.min(n, hi));

  function measure() {
    const css = getComputedStyle(grid);
    const widths = css.gridTemplateColumns.split(' ').map(parseFloat);
    const heights = css.gridTemplateRows.split(' ').map(parseFloat);
    const width = widths.reduce((a, b) => a + b);
    const height = heights.reduce((a, b) => a + b);
    return {
      width, height, left: widths[0] / width,
      right: columns === 3 ? widths[2] / width : 0,
      top: heights[0] / height,
    };
  }

  function updateValues() {
    const {left, right, top} = measure();
    start.setAttribute('aria-valuenow', Math.round(left * 100));
    end.setAttribute('aria-valuenow', Math.round((1 - right) * 100));
    rows.setAttribute('aria-valuenow', Math.round(top * 100));
  }

  function apply(size) {
    grid.classList.toggle('resized', !!size);
    if (size) {
      const {left, right, top} = size;
      const tracks = [left, 1 - left - right];
      if (columns === 3) tracks.push(right);
      grid.style.setProperty('grid-template-columns',
        tracks.map(f => 'minmax(0,' + f + 'fr)').join(' '), 'important');
      if (stacked) grid.style.gridTemplateRows = 'minmax(0,' + top + 'fr) minmax(0,' + (1 - top) + 'fr)';
    } else {
      grid.style.removeProperty('grid-template-columns');
      grid.style.removeProperty('grid-template-rows');
    }
    updateValues();
  }

  function sync() {
    // Read the active CSS areas so breakpoints stay in one place.
    const css = getComputedStyle(grid);
    const areas = css.gridTemplateAreas.split('"').filter((_, i) => i % 2);
    columns = areas[0].trim().split(/\s+/).length;
    stacked = columns === 2 && areas.length === 2;
    grid.style.setProperty('--split-gap', css.columnGap);
    start.hidden = columns < 2;
    end.hidden = columns !== 3;
    rows.hidden = !stacked;
    const next = 'dex5s.views.default.' + (stacked ? 'stacked' : columns);
    if (next !== key) {
      key = next;
      if (!sizes.has(key)) {
        try {
          const value = JSON.parse(localStorage.getItem(key));
          if (value && [value.left, value.right, value.top].every(Number.isFinite)
              && value.left > 0 && value.right >= 0 && value.left + value.right < 1
              && value.top > 0 && value.top <= 1) sizes.set(key, value);
        } catch { /* Storage is optional. */ }
      }
      apply(null);
    }
    if (columns < 2) return;
    const saved = sizes.get(key);
    if (!saved) return updateValues();
    const {width, height} = measure();
    const min = 240 / width;
    const left = clamp(saved.left, min, 1 - min * (columns - 1));
    const right = columns === 3 ? clamp(saved.right, min, 1 - left - min) : 0;
    const minRow = Math.min(.5, 155 / height);
    apply({left, right, top: stacked ? clamp(saved.top, minRow, 1 - minRow) : 1});
  }

  function save(value) {
    if (value) value = {left: value.left, right: value.right, top: value.top};
    sizes.set(key, value);
    try {
      if (value) localStorage.setItem(key, JSON.stringify(value));
      else localStorage.removeItem(key);
    } catch { /* Keep the in-memory layout. */ }
  }

  function move(handle, initial, delta) {
    const {width, height} = initial;
    let {left, right, top} = initial;
    const min = 240 / width;
    if (handle === rows) {
      const minRow = Math.min(.5, 155 / height);
      top = clamp(top + delta / height, minRow, 1 - minRow);
    } else if (handle === start) {
      left = clamp(left + delta / width, min, 1 - right - min);
    } else {
      right = clamp(right - delta / width, min, 1 - left - min);
    }
    apply({left, right, top});
  }

  for (const handle of [start, end, rows]) {
    const axis = handle === rows ? 'clientY' : 'clientX';
    handle.onpointerdown = event => {
      if (event.button !== 0 || drag) return;
      handle.setPointerCapture(event.pointerId);
      handle.classList.add('dragging');
      drag = {id: event.pointerId, origin: event[axis], initial: measure(), key};
    };
    handle.onpointermove = event => {
      if (drag?.id === event.pointerId && drag.key === key) {
        move(handle, drag.initial, event[axis] - drag.origin);
      }
    };
    handle.onlostpointercapture = event => {
      if (event.pointerId !== drag?.id) return;
      handle.classList.remove('dragging');
      if (drag.key === key && grid.classList.contains('resized')) save(measure());
      drag = null;
    };
    handle.ondblclick = () => { save(null); apply(null); };
    handle.onkeydown = event => {
      if (event.key === 'Home') {
        event.preventDefault();
        handle.ondblclick();
        return;
      }
      const keys = handle === rows ? ['ArrowUp', 'ArrowDown'] : ['ArrowLeft', 'ArrowRight'];
      if (!keys.includes(event.key)) return;
      event.preventDefault();
      move(handle, measure(), event.key === keys[0] ? -16 : 16);
      save(measure());
    };
  }
  new MutationObserver(sync).observe(grid, {attributes: true, attributeFilter: ['class']});
  new ResizeObserver(sync).observe(grid);
  const redrawCards = new ResizeObserver(redraw);
  grid.querySelectorAll('.viewport').forEach(card => redrawCards.observe(card));
  sync();
})();
