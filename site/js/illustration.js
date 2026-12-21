// Shared artwork and playback for the paper and benchmark. Each page has
// one SVG, with its own storyboard and wide/narrow layout.
window.PreferenceIllustration = (() => {
  // Original spot illustrations. The reader and the model reappear in both
  // halves of the story. Coordinates are local to each drawing.
  const reader = `
  <g class="hiw-ink">
    <g fill="var(--cat-on)" stroke="none">
      <path d="M56 77q1 14 13 15-12 1-13 15-1-14-13-15 12-1 13-15M230 43q1 13 11 14-10 1-11 14-1-13-11-14 10-1 11-14"/>
      <circle cx="56" cy="59" r="3"/><circle cx="246" cy="80" r="3"/>
    </g>
    <!-- Chair, sweater and collar -->
    <path fill="#37546a" stroke="#9eb4bd" d="M56 284 40 206q-3-15 13-15h57l24 93Z"/>
    <path fill="var(--cat-on)" d="M67 284q9-67 23-92 10-20 41-26l33-1q22 1 36 23l42 79v17Z"/>
    <path fill="url(#hiw-dots)" stroke="none" d="M76 274q9-62 24-85l20-10q19 15 34 14l-20 47 20 24Z"/>
    <path fill="#f3b288" d="M124 138l-2 28q25 29 44 12l-9-33Z"/>
    <path fill="var(--cat-on)" d="M120 159q19 23 43 12l8 13q-27 17-57-12Z"/>
    <path stroke-width="2" d="M122 171l3-4m4 10 3-5m5 10 2-6m7 8v-6m9 6-1-6m9 3-2-5"/>
    <g data-art="head">
      <!-- Hair, ribbon and stray curls -->
      <path stroke="var(--paper)" stroke-width="2.4" fill="var(--pen)" d="M97 104Q65 86 82 62 61 48 78 27 81 7 110 9q28-6 34 24 48-10 57 29 14 12 4 25-22 8-29 30l-53 40q-25 16-42-5-13-19 2-28-12-16 14-20Z"/>
      <path fill="var(--int-on)" d="M90 69q3-28 48-37l7 15q-33 10-40 29Z"/>
      <path stroke="var(--paper)" stroke-width="2" d="M82 42q0-20 20-23m7 0 6 1M81 63Q60 60 65 47m22 92q-16 7-20-6m35-40q-2-24 13-33m9-7 6-3"/>
      <path fill="#ffd1a5" d="M124 96q28-5 41-33 8 15 32 19 6 12 6 28l9 12-9 5q-5 39-41 38-28-1-43-32-14 5-21-9-8-22 15-17l8 6Z"/>
      <path d="M106 115q6-1 7 7m34-32q6-6 15-2m24 1q7-4 12 1"/>
      <path data-art="smile" d="M170 139q10 9 19-1"/>
      <ellipse fill="var(--txt-on)" stroke="none" cx="147" cy="129" rx="10" ry="5"/>
      <ellipse cx="197" cy="106" rx="15" ry="17" stroke="var(--paper)" stroke-width="6" fill="#ffd1a5"/>
      <path fill="#ffd1a5" stroke="none" d="M179 100h12v17h-9Z"/>
      <g data-art="eyes" fill="var(--pen)" stroke="none">
        <ellipse cx="161" cy="108" rx="3.6" ry="5.6"/><ellipse cx="198" cy="106" rx="3.2" ry="5.2"/>
      </g>
      <g stroke-width="3.6">
        <circle cx="155" cy="108" r="18"/><ellipse cx="197" cy="106" rx="15" ry="17"/>
        <path d="M173 105q4-5 9-1m-45 0-22 3"/>
      </g>
      <circle fill="var(--cat-on)" cx="109" cy="135" r="6"/>
      <path stroke="var(--paper)" stroke-width="2.5" d="M144 106q0-5 6-8m39 5 3-5"/>
    </g>
    <!-- Bent sleeve, ribbed cuff and fingers on the keyboard -->
    <path fill="var(--cat-on)" d="M113 194q-18-1-24 19l-15 44q-7 22 17 26h76l5-34-50-5 7-24"/>
    <path d="M121 244l-12 1m56 2-4 35m10-64 4 13"/>
    <g data-art="hand">
      <path fill="#ffd1a5" d="M169 257q10-2 21-8 9-4 17 2l16 16-2 10h-54Z"/>
      <path d="m202 258 13 11m-23-8 10 9" stroke-width="2.3"/>
    </g>
    <path fill="var(--cat-on)" d="M151 245l22 2-4 36h-22Z"/>
    <path stroke-width="2" d="M157 253l9 1m-10 6 9 1m-10 6 9 1m-10 6 9 1"/>
    <!-- A laptop with the site's mark, then the top recommendation -->
    <g data-art="computer">
    <path fill="#b5c8cb" d="M178 271h116v13H186q-8 0-8-8Z"/>
    <path fill="#dbe5e1" d="M196 272q-3 0-2-5l19-76q1-6 8-6h106q6 0 4 6l-20 81Z"/>
    <path fill="#96aeb8" d="M192 272h120q0 12-9 12H192Z"/>
    <g transform="translate(249 214) skewX(-14)">
      <rect width="29" height="29" rx="7" fill="var(--pen)"/>
      <path stroke="var(--txt-on)" d="M6 8h17"/><path stroke="var(--cat-on)" d="M6 14h10"/><path stroke="var(--int-on)" d="M6 20h6"/>
    </g>
    </g>
    <g data-art="openBook">
      <path fill="var(--paper)" d="M195 169q32-3 57 16 31-20 67-17l-15 90-59 15-58-12Z"/>
      <path fill="#447879" d="M183 178q41-3 68 13l75-16-18 91-67 15-61-12Z"/>
      <path d="M251 191l-10 90m3-91-9 88" stroke="#92b9b3" stroke-width="2"/>
      <g transform="translate(251 191) skewY(-12) skewX(-5)">
        <use href="#hiw-moon"/>
        <path stroke="#ffda82" d="M16 65h37m-30 7h21" stroke-width="2.5"/>
      </g>
      <path fill="#ffd1a5" d="M170 256q6-8 9-22 3-9 8-7t1 11l16-4q9-2 6 6 7 4 0 9 5 5-2 8-2 11-36 16m138-36q8-10 14-1 5 9-2 18-8 9-21 2-7-5-1-9-5-6 1-10Z"/>
      <path stroke-width="2" d="M209 240l-12 3m13 6-12 2m10 6-11 2m103-12 11 2m-11-12 15 4"/>
      <path d="M269 123q2 15 14 16-12 1-14 16-1-15-13-16 12-1 13-16M300 110q2 11 10 12-8 1-10 12-1-11-10-12 9-1 10-12" fill="var(--cat-on)" stroke="none"/>
    </g>
    <!-- Desk, paperbacks, hot tea -->
    <path fill="var(--int-on)" d="M2 260h67v23H2Z"/>
    <path fill="var(--paper)" d="M8 265h49v13H8m5-7h29"/>
    <path fill="var(--txt-on)" d="M8 242h67v18H8Z"/>
    <path stroke="var(--paper)" stroke-width="2" d="M20 247v8m5-8v8m35-8v8"/>
    <path stroke="var(--paper)" stroke-width="5" d="M22 210H11q-13 17 12 17"/>
    <path fill="var(--paper)" d="M17 203h42l-4 31q-1 8-10 8H31q-10 0-10-10Z"/>
    <path fill="var(--txt-on)" stroke="none" d="M38 218c-7-9-15 2 0 10 15-8 7-19 0-10"/>
    <g stroke="var(--paper)"><path d="M1 285h341m-318 9h70m151 0h80"/>
      <path data-art="steam" opacity=".8" d="M30 193q-9-9-2-17t-1-18m17 34q-6-6 0-12t-1-11" stroke-width="2"/>
    </g>
  </g>`;

  const robot = `
    <g class="hiw-ink">
      <path stroke="var(--paper)" d="M50 24V9"/>
      <circle cx="50" cy="8" r="6" fill="var(--txt-on)" stroke="var(--paper)" stroke-width="2"/>
      <rect x="1" y="40" width="98" height="25" rx="7" fill="var(--cat-on)"/>
      <rect x="21" y="66" width="58" height="38" rx="10" fill="#acc0c6"/>
      <rect x="9" y="21" width="82" height="58" rx="17" fill="var(--paper)"/>
      <rect x="17" y="30" width="66" height="39" rx="13" fill="var(--pen)"/>
      <g data-art="lights" stroke="var(--int-on)" stroke-width="5">
        <path d="M35 44v8m30-8v8"/><path stroke-width="2.5" d="M44 56q6 6 12 0"/>
      </g>
      <text x="50" y="97" fill="var(--pen)" text-anchor="middle" stroke="none" font-size="16" font-weight="600">LLM</text>
    </g>`;

  const inks = ['#447879','#ac694d','#626589','#486693','#9c543e',
                '#846494','#447b63','#4e7894','#81614a','#935269'];
  // The same mark identifies a recorded read in the history and in the results.
  const readCheck = `<circle r="16" fill="var(--int-on)" stroke="var(--navy)" stroke-width="2.5"/>
    <path class="hiw-ink" d="M-7 0l5 5L7-5"/>`;
  const readLabel = `<g transform="translate(10 0) scale(.63)">${readCheck}</g>
    <text x="27" y="6" font-size="19" font-weight="600" fill="#205e5c">Read</text>`;

  // Small jacket illustrations repeat in the ranking.
  function jacket(index) {
    const motif = {
      '-1': '<path d="M22 33h20l-3 23H25Z" fill="#ffda82"/><path d="M22 31h20l-9-9v-9h-2v9Z" fill="#f3f3ef"/><path d="M30 50l2-11 3 11Z" fill="#fff"/>',
      0: '<use href="#hiw-moon"/>',
      1: '<path fill="#ffe2a5" d="M14 15 32 25 50 15v20q0 12-18 20-18-8-18-20Z"/><path stroke="#283445" stroke-width="8" stroke-linecap="round" d="M24 33h.1M40 33h.1"/>',
      2: '<path fill="#fff" d="M32 10 38 29 55 35 38 40 32 58 26 40 9 35 26 29Z"/>',
      3: '<path d="m16 44 14-22 8 16 13-7" fill="none" stroke="#fff"/><path d="M16 44h.1M30 22h.1M38 38h.1M51 31h.1" stroke="#ffda82" stroke-width="5" stroke-linecap="round"/>',
      4: '<path d="M32 20 53 24 32 28 11 24Z" fill="#ffda82"/><path d="M29 20h6l6 46H23Z" fill="#f3f3ef"/><path d="M24 18h16l-8-7Zm3 17h10v7H27Z" fill="#283445"/>',
      5: '<path fill="#deebe9" d="M15 49 21 24q11-12 22 0l6 25Z"/><path d="M14 48h36" stroke="#ffda82" stroke-width="6"/>',
      6: '<circle cx="32" cy="33" r="16" fill="#ffda82"/>',
      7: '<path fill="#fff" d="M29 12v26H13ZM33 19v19h15ZM12 42h40l-9 10H20Z"/>',
      8: '<path fill="#b5d3c7" d="M32 13 14 51H50Z"/><path fill="#fff" d="M32 13v38h18Z"/>',
      9: '<circle cx="32" cy="33" r="15" fill="#ffda82"/><ellipse cx="32" cy="33" rx="25" ry="5" transform="rotate(-25 32 33)" fill="none" stroke="#fff" stroke-width="2"/>',
    }[index];
    return `<g id="hiw-cover${index}">
      <rect width="64" height="90" rx="3" fill="currentColor"/>
      <path fill="#fff" opacity=".85" d="M13 18h2v2h-2zM51 11h2v2h-2zM20 28h2v2h-2zM49 49h2v2h-2zM22 10h2v2h-2z"/>
      ${motif}
      <path fill="#132c37" d="M0 54 19 66 44 59 64 47V90H0Z"/>
      <path fill="#0c1e2b" d="M4 74 14 42 23 72 49 76 57 37 64 68V90H0V74Z"/>
      <path fill="#fff" opacity=".24" d="M4 0h2v90H4z"/><path stroke="#ffda82" stroke-width="2" d="M22 73h24m-20 5h16"/>
    </g>`;
  }

  function cover(i, x, y, scale, color = inks[i] || '#275369') {
    return `<use href="#hiw-cover${i}" transform="translate(${x} ${y}) scale(${scale})" color="${color}"/>`;
  }

  // The same word shapes link the review to the profile without asking
  // visitors to read a passage of text during the animation.
  const lines = 'M0 0h46m14 0h79m14 0h36m14 0h65M0 18h80m14 0h51m14 0h91M0 36h27m14 0h88m14 0h21';
  const clamp = n => Math.max(0, Math.min(n, 1));
  const ease = n => n*n*(3-2*n);
  const mix = (a,b,t) => a+(b-a)*t;
  function place(el, x, y, scale = 1, opacity = 1) {
    if (el.getAttribute('opacity') !== String(opacity)) el.setAttribute('opacity', opacity);
    if (!opacity) return;
    const transform = `translate(${x} ${y}) scale(${scale})`;
    if (el.getAttribute('transform') !== transform) el.setAttribute('transform', transform);
  }
  function move(el, from, to, p, opacity = 1) {
    place(el, ...from.map((n,i) => mix(n,to[i],p)), opacity);
  }
  function mount(host, {steps, duration, content, layout: arrange, draw: paint, poster = 1}) {
    const end = steps.at(-1)[1];
    let chapter = -1, small;
    const icons = {
      Play: 'M6 3v18l15-9Z', Pause: 'M6 4h4v16H6zM14 4h4v16h-4z',
      Replay: 'M4 10V3m0 7h7m-7 0a8.5 8.5 0 1 1 1 7',
    };
    const scene = document.createElement('div');
    scene.className = 'hiw';
    scene.innerHTML = `
      <svg class="hiw-stage" aria-hidden="true" focusable="false" fill="var(--pen)" font-size="19">
        <defs>
          <pattern id="hiw-dots" width="6" height="6" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1" opacity=".25"/></pattern>
          <g id="hiw-moon" stroke="none">
            <path d="M38 15a19 19 0 1 0 14 29Q27 46 38 15Z" fill="#ffda82"/>
            <path d="M46 19q1 8 7 9-6 1-7 9-1-8-7-9 6-1 7-9" fill="#fff"/>
          </g>
          ${[-1,...inks.keys()].map(jacket).join('')}
        </defs>
        ${content}
      </svg>
      <div class="hiw-controls" role="group" aria-label="Illustrated example">
        <button type="button" class="hiw-play"><svg viewBox="0 0 24 24" aria-hidden="true"><path/></svg></button>
        ${steps.map(([, , label]) => `<button type="button" class="hiw-chapter">${label}</button>`).join('')}
      </div>`;
    const svg = scene.querySelector('.hiw-stage');
    const art = Object.fromEntries([...svg.querySelectorAll('[data-art]')].map(el => [el.dataset.art, el]));
    const chapters = [...scene.querySelectorAll('.hiw-chapter')];
    const toggle = scene.querySelector('.hiw-play');

    function layout() {
      small = host.clientWidth < 770;
      scene.classList.toggle('hiw-small',small);
      arrange(art, svg, small);
    }

    function draw(t) {
      const step = steps.findLastIndex(([start]) => t >= start);
      if (chapter !== step) {
        chapter = step;
        chapters.forEach((button,i) => button.setAttribute('aria-pressed', i === step));
      }
      const start = steps[step][0], next = steps[step+1]?.[0] ?? end;
      chapters.forEach((button,i) => button.style.setProperty('--played', i===step ? (t-start)/(next-start) : +(i<step)));

      paint(t);
    }

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    let time = reduced.matches ? steps[poster][1] : 0;
    let playing = !reduced.matches, visible = !('IntersectionObserver' in window);
    let frame, last, stopAt = end;
    function tick(now) {
      if (last != null) time = Math.min(stopAt, time+(now-last)/1000*(end/duration));
      last = now;
      draw(time);
      if (time === stopAt) {
        playing = false;
        sync();
      } else frame = requestAnimationFrame(tick);
    }
    function sync() {
      cancelAnimationFrame(frame);
      last = null;
      const action = playing ? 'Pause' : time===end ? 'Replay' : 'Play';
      toggle.setAttribute('aria-label', action+' animation');
      toggle.title = action;
      toggle.querySelector('path').setAttribute('d',icons[action]);
      toggle.classList.toggle('hiw-replay',action==='Replay');
      if (visible && playing && !document.hidden) frame = requestAnimationFrame(tick);
    }
    toggle.addEventListener('click', () => {
      if (time===end) time = 0;
      stopAt = end;
      playing = !playing;
      sync();
    });
    // Replay just the selected chapter, then hold its finished illustration.
    chapters.forEach((button,i) => button.addEventListener('click', () => {
      playing = !reduced.matches;
      stopAt = steps[i][1];
      time = playing ? steps[i][0] : stopAt;
      draw(time);
      sync();
    }));
    reduced.addEventListener('change', () => {
      if (reduced.matches) {
        playing = false;
        time = steps[chapter][1];
        draw(time);
        sync();
      }
    });
    document.addEventListener('visibilitychange',sync);
    host.append(scene);
    layout();
    draw(time);
    host.classList.add('hiw-ready');
    sync();
    new ResizeObserver(() => {
      if ((host.clientWidth < 770) !== small) { layout(); draw(time); }
    }).observe(host);
    // The page holds the illustration in the middle of the window for a short scroll (.hiw-hold in the CSS).
    // Not when it is taller than the window: its controls would be out of reach.
    function hold() {
      const height = scene.offsetHeight;
      host.style.setProperty('--scene', height+'px');
      host.classList.toggle('hiw-hold', height > 0 && height < window.innerHeight);
    }
    new ResizeObserver(hold).observe(scene);
    window.addEventListener('resize',hold);
    if ('IntersectionObserver' in window) {
      // Wait until most of the illustration is in view. Once it starts, allow
      // a little scrolling before pausing. Account for short landscape windows.
      let observer;
      function watchStage() {
        if (observer) observer.disconnect();
        const available = Math.min(1, window.innerHeight / svg.getBoundingClientRect().height);
        const start = .75 * available, pause = .45 * available;
        observer = new IntersectionObserver(entries => {
          // A jump to a section can batch the initial offscreen measurement
          // and the visible one. Apply the thresholds in observation order.
          let inView = visible;
          for (const entry of entries) {
            inView = entry.intersectionRatio >= (inView ? pause : start);
          }
          if (inView === visible) return;
          visible = inView;
          sync();
        }, {threshold:[pause,start]});
        observer.observe(svg);
      }
      watchStage();
      window.addEventListener('resize',watchStage);
    }
  }

  return {mount, reader, robot, cover, lines, readCheck, readLabel, clamp, ease, mix, place, move};
})();
