// The data cube: a hollow lattice of small rounded pieces, tumbling on diagonal axes,
// drawn on a 2D canvas along with the embers rising behind it.
window.Cube = (() => {
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const cube = document.querySelector("#cube");
  const embers = document.querySelector("#embers");
  const c = cube.getContext("2d");
  const ec = embers.getContext("2d");

  function size() {
    for (const canvas of [cube, embers]) {
      canvas.width = innerWidth * devicePixelRatio;
      canvas.height = innerHeight * devicePixelRatio;
      canvas.getContext("2d").setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    }
  }

  const pieces = [];
  for (let x = 0; x < 5; x++) for (let y = 0; y < 5; y++) for (let z = 0; z < 5; z++) {
    if ([x, y, z].every((v) => v > 0 && v < 4)) continue; // hollow inside
    pieces.push({ at: [x - 2, y - 2, z - 2], heat: 0, goal: 0, dim: 1 });
  }
  const dust = Array.from({ length: 70 }, () => ({ x: Math.random(), y: Math.random(), r: Math.random() * 1.8 + .4, s: Math.random() * .5 + .2 }));

  let M = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const mul = (a, b) => a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
  const apply = (m, v) => [0, 1, 2].map((i) => m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]);
  const unitVector = (v) => { const length = Math.hypot(...v); return v.map((n) => n / length); };
  function turn(axis, angle) {
    const [x, y, z] = unitVector(axis);
    const C = Math.cos(angle), S = Math.sin(angle), t = 1 - C;
    return [[t*x*x+C, t*x*y-S*z, t*x*z+S*y], [t*x*y+S*z, t*y*y+C, t*y*z-S*x], [t*x*z-S*y, t*y*z+S*x, t*z*z+C]];
  }
  function tidy() { // stop rounding errors from skewing the cube
    const a = unitVector(M[0]);
    const d = a[0]*M[1][0] + a[1]*M[1][1] + a[2]*M[1][2];
    const b = unitVector(M[1].map((v, i) => v - d * a[i]));
    M = [a, b, [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]];
  }
  M = mul(turn([1, 1, 0], .7), M);

  // normal and the two edge directions of each face
  const FACES = [[[1,0,0],[0,1,0],[0,0,1]], [[-1,0,0],[0,0,1],[0,1,0]], [[0,1,0],[0,0,1],[1,0,0]],
                 [[0,-1,0],[1,0,0],[0,0,1]], [[0,0,1],[1,0,0],[0,1,0]], [[0,0,-1],[0,1,0],[1,0,0]]];
  function rounded(points) {
    const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    c.beginPath();
    for (let i = 0; i < 4; i++) {
      const here = points[i], a = mix(here, points[(i + 3) % 4], .3), b = mix(here, points[(i + 1) % 4], .3);
      if (i) c.lineTo(...a); else c.moveTo(...a);
      c.quadraticCurveTo(...here, ...b);
    }
    c.closePath();
  }

  const state = { focused: false, ready: false, cooking: false };
  const mouse = { x: 0, y: 0 }, eased = { x: 0, y: 0 };
  const position = { x: 0, y: -55, s: 1 };
  let home = { y: -55, unit: 34 };
  let speed = .32, flickerUntil = 0, last = performance.now(), frames = 0;
  addEventListener("pointermove", (event) => { mouse.x = event.clientX / innerWidth - .5; mouse.y = event.clientY / innerHeight - .5; });
  addEventListener("resize", size);

  function draw(now) {
    const dt = Math.min(.05, (now - last) / 1000);
    last = now;
    const still = calm.matches;
    const t = still ? 0 : now / 1000;
    const { focused, ready, cooking } = state;
    const dark = document.documentElement.dataset.theme === "dark";
    const accent = dark ? [255, 122, 10] : [15, 159, 140];

    eased.x += (mouse.x - eased.x) * .045;
    eased.y += (mouse.y - eased.y) * .045;
    const sway = focused || still ? 0 : 1;
    document.querySelector("#rig").style.transform = `perspective(1700px) rotateY(${eased.x * 8 * sway}deg) rotateX(${-eased.y * 6 * sway}deg)`;

    speed += ((cooking ? 2.6 : ready ? .55 : .32) - speed) * .03;
    if (!still) M = mul(turn([1 + .5 * Math.sin(t * .31), .9 + .5 * Math.cos(t * .23), .6 * Math.sin(t * .17)], speed * dt), M);
    if (++frames % 120 === 0) tidy();

    // rest in the middle, or wait in the top right corner while a section is open
    const goal = focused
      ? { x: innerWidth / 2 - 56, y: -innerHeight / 2 + 130, s: innerWidth < 1200 ? 0 : .22 }
      : { x: still ? 0 : eased.x * 26, y: home.y + (still ? 0 : eased.y * 18 + Math.sin(t * .8) * 7), s: 1 };
    for (const key in position) position[key] += (goal[key] - position[key]) * (still ? 1 : .07);
    const cx = innerWidth / 2 + position.x, cy = innerHeight / 2 + position.y, unit = home.unit * position.s;

    c.clearRect(0, 0, innerWidth, innerHeight);
    if (unit > .5) {
      const glow = c.createRadialGradient(cx, cy, 0, cx, cy, unit * (ready ? 6 : 4.4));
      glow.addColorStop(0, `rgba(${accent},${cooking ? .5 : ready ? .34 + .08 * Math.sin(t * 2.8) : .1})`);
      glow.addColorStop(1, `rgba(${accent},0)`);
      c.fillStyle = glow;
      c.fillRect(0, 0, innerWidth, innerHeight);
    }

    const faces = [];
    for (const piece of pieces) {
      if (now < flickerUntil) {
        if (Math.random() < .12) { piece.goal = Math.random() < .25 ? 1 : 0; piece.dim = Math.random() < .3 ? .3 : 1; }
      } else {
        piece.dim = 1;
        // blank at rest; a slow wave of light when there is something to cook
        if (!cooking) piece.goal = ready ? Math.max(0, Math.sin(t * 1.7 + piece.at[0] + piece.at[1] + piece.at[2])) : 0;
      }
      piece.heat += (piece.goal - piece.heat) * .12;
      const half = .27 + piece.heat * .04;
      for (const [n, u, v] of FACES) {
        const normal = apply(M, n);
        if (normal[2] <= 0) continue;
        const points = [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([a, b]) => apply(M, [0, 1, 2].map((i) => piece.at[i] + half * (n[i] + a * u[i] + b * v[i]))));
        faces.push({ piece, normal, points, z: points.reduce((sum, p) => sum + p[2], 0) / 4 });
      }
    }
    faces.sort((a, b) => a.z - b.z);
    for (const face of faces) {
      const light = Math.max(0, -.35 * face.normal[0] + .65 * face.normal[1] + .68 * face.normal[2]);
      const near = Math.min(1, Math.max(0, (face.z + 3.4) / 6.8)); // farther pieces fade
      const base = dark ? [42 + 80 * light, 38 + 74 * light, 36 + 70 * light] : [176 + 70 * light, 183 + 66 * light, 196 + 56 * light];
      const colour = base.map((v, i) => Math.round(v + (accent[i] * (.62 + .5 * light) - v) * face.piece.heat));
      rounded(face.points.map((p) => { const depth = 11 / (11 - p[2]); return [cx + p[0] * unit * depth, cy - p[1] * unit * depth]; }));
      c.globalAlpha = (.3 + .68 * near) * face.piece.dim;
      c.fillStyle = `rgb(${colour})`;
      c.fill();
      c.strokeStyle = `rgba(255,255,255,${dark ? .1 + .22 * light : .75})`;
      c.lineWidth = 1;
      c.stroke();
    }
    c.globalAlpha = 1;

    ec.clearRect(0, 0, innerWidth, innerHeight);
    for (const d of dust) { // slow embers rising
      if (!still) d.y -= d.s * dt * (cooking ? .12 : .018);
      if (d.y < 0) { d.y = 1; d.x = Math.random(); }
      const x = d.x * innerWidth + Math.sin(t * d.s + d.x * 9) * 14 - eased.x * 60 * d.s;
      const y = d.y * innerHeight - eased.y * 40 * d.s;
      ec.fillStyle = `rgba(${accent},${.12 + .25 * Math.abs(Math.sin(t * d.s * 2 + d.x * 7))})`;
      ec.beginPath();
      ec.arc(x, y, d.r, 0, 7);
      ec.fill();
    }
    requestAnimationFrame(draw);
  }

  size();
  requestAnimationFrame(draw);

  return {
    set(next) { Object.assign(state, next); },
    place(next) { home = next; },
    flicker() { flickerUntil = performance.now() + 1800; },
    // while cooking: light a share of the pieces, fewer as the steps go by
    light(share) { pieces.forEach((piece, i) => { piece.goal = (i * 37) % pieces.length < share * pieces.length ? 1 : 0; }); },
  };
})();
