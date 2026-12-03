"""Chrome Dino environment driven through Playwright.

The game is the real ``wayou/t-rex-runner`` page (the public GitHub Pages build
of the Chrome offline game). Nothing in this module calls ``startJump``,
``setDuck`` or ``setSpeedDrop`` directly: every decision is delivered as a
synthetic ``keydown``/``keyup`` event, exactly like a player pressing Space or
ArrowDown.

Two clocks are supported:

* Training uses a *virtual clock*: ``performance.now()`` is replaced by a
  counter we advance ourselves, ``scheduleNextUpdate`` is stubbed and the game
  is stepped by calling ``Runner.instance_.update()``. This lets a one-minute
  wall-clock budget cover millions of game frames.
* ``play.py`` uses the game's own ``requestAnimationFrame`` loop in real time
  and only dispatches keys from a 60 Hz Python loop.

The training path is batched: the Q-table lookup, the ε-greedy choice and the
whole rollout loop run in JavaScript, so the page can collect a batch of
transitions before returning to Python. Python only performs the table updates.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from playwright.sync_api import Page

from dino_table import NUM_ACTIONS, STATE_DIM

# ---------------------------------------------------------------------------
# Game constants (from wayou's Runner / Trex / Obstacle configs)
# ---------------------------------------------------------------------------
GAME_WIDTH = 600            # Runner.defaultDimensions.WIDTH
GAME_HEIGHT = 150           # Runner.defaultDimensions.HEIGHT
MAX_SPEED = 13.0            # Runner.config.MAX_SPEED
INITIAL_SPEED = 6.0         # Runner.config.SPEED
DINO_HEIGHT = 47            # Trex.config.HEIGHT
DINO_WIDTH = 44             # Trex.config.WIDTH
DINO_GROUND_Y = GAME_HEIGHT - DINO_HEIGHT - 10  # 93 (BOTTOM_PAD = 10)
MAX_DINO_HEIGHT = 96.0      # clamp for the dino's height above the ground
DISTANCE_SCALE = 20000.0    # clamp for the "distance ran" feature

ACTIONS = ("nothing", "jump", "duck")

STATE_FEATURES = (
    "obstacle_present", "time_to_contact", "obstacle_width", "obstacle_height",
    "obstacle_is_bird", "obstacle_y_norm", "speed", "dino_airborne",
    "dino_ducking", "dino_height_frac", "second_dist", "second_is_bird",
    "obstacle_count", "distance_ran", "clearance", "jump_velocity",
)


# ---------------------------------------------------------------------------
# JavaScript: shared helpers (keyboard, featurize, reset, metrics)
# ---------------------------------------------------------------------------
_HELPERS_JS = r"""
function __clamp01(v){ return v < 0 ? 0 : (v > 1 ? 1 : v); }

// Dispatch a synthetic keyboard event. The game listens on document and reads
// e.keyCode, so the read-only property is redefined on the event instance.
function __key(code, type){
    const e = new KeyboardEvent(type, {bubbles: true, cancelable: true});
    Object.defineProperty(e, 'keyCode', {get: () => code});
    Object.defineProperty(e, 'which', {get: () => code});
    document.dispatchEvent(e);
}

function __releaseKeys(){
    __key(32, 'keyup');   // Space
    __key(40, 'keyup');   // ArrowDown
    window.__duckHeld = false;
}

function __isBird(o){
    return !!(o && o.typeConfig && o.typeConfig.type === 'PTERODACTYL');
}

// Birds at yPos 75/100 overlap the running dino and must be ducked under.
// Birds at yPos 50 (the high lane) pass over its head: no duck, no jump.
function __birdNeedsDuck(o){
    return __isBird(o) && o.yPos >= 75;
}

function __obstacleDist(o){
    const r = window.Runner.instance_;
    return o ? (o.xPos - r.tRex.xPos) : Infinity;
}

// True when the nearest obstacle is a bird close enough that crouching is a
// sensible response (not a cactus far away, not a bird long gone).
function __duckUseful(o){
    if (!__isBird(o)) { return false; }
    const dx = __obstacleDist(o);
    return dx > -60 && dx <= 300;
}

// True when an obstacle is close ahead, or currently under/just behind the
// dino. Used to decide whether a jump is still "useful" (no empty-air jumps).
function __obstacleNear(dist, behind){
    const r = window.Runner.instance_;
    const o = (r.horizon.obstacles || [])[0];
    if (!o) { return false; }
    const front = r.tRex.xPos + r.tRex.config.WIDTH;
    return (o.xPos - front) < dist && (o.xPos + o.width) > (r.tRex.xPos - behind);
}

function __birdNear(dist, behind){
    const r = window.Runner.instance_;
    const o = (r.horizon.obstacles || [])[0];
    if (!__birdNeedsDuck(o)) { return false; }
    const front = r.tRex.xPos + r.tRex.config.WIDTH;
    return (o.xPos - front) < dist && (o.xPos + o.width) > (r.tRex.xPos - behind);
}

function __featurize(){
    const r = window.Runner.instance_;
    const dino = r.tRex;
    const obs = r.horizon.obstacles || [];
    const o0 = obs[0] || null;
    const o1 = obs[1] || null;
    const dinoX = dino.xPos;
    const groundY = dino.groundYPos;
    const F = new Array(16).fill(0.0);

    F[0] = o0 ? 1.0 : 0.0;
    if (o0) {
        // Seconds until the obstacle reaches the dino's x position.
        F[1] = __clamp01(((o0.xPos - dinoX) / r.currentSpeed) / 60.0);
        F[2] = __clamp01(o0.width / 75.0);
        F[3] = __clamp01((o0.typeConfig.height || 0) / 50.0);
        F[4] = __isBird(o0) ? 1.0 : 0.0;
        F[5] = __clamp01((150.0 - o0.yPos) / 150.0);
    } else {
        F[1] = 1.0;
    }
    F[6] = __clamp01((r.currentSpeed - 6.0) / 7.0);
    F[7] = dino.jumping ? 1.0 : 0.0;
    F[8] = dino.ducking ? 1.0 : 0.0;
    F[9] = __clamp01((groundY - dino.yPos) / 96.0);
    if (o1) {
        F[10] = __clamp01((o1.xPos - dinoX) / 600.0);
        F[11] = __isBird(o1) ? 1.0 : 0.0;
    } else {
        F[10] = 1.0;
    }
    F[12] = __clamp01(obs.length / 3.0);
    F[13] = __clamp01(r.distanceRan / 20000.0);

    // Vertical clearance: positive when the dino's feet are above the top of
    // the nearest obstacle. 0.5 is "exactly level"; 1.0 is safely above.
    if (o0) {
        const obTop = groundY - (o0.yPos + (o0.typeConfig.height || 0));
        const dinoTop = groundY - dino.yPos - dino.config.HEIGHT;
        F[14] = __clamp01((dinoTop - obTop) / 100.0 + 0.5);
    } else {
        F[14] = 0.5;
    }
    F[15] = dino.jumping ? __clamp01((dino.jumpVelocity + 12.0) / 24.0) : 0.5;
    return F;
}

// Actions are delivered only as keys. The game itself decides what a key
// means: Space starts a jump, ArrowDown ducks on the ground or speed-drops in
// the air.
//
// The subtlety is ArrowDown: the game's key-up handler does
// `speedDrop = false; setDuck(false)`, so releasing the key while airborne
// would also cancel a speed-drop that we still want. To reproduce the plain
// game-API semantics exactly, the key is only released when the dino is
// actually crouched on the ground (`ducking && a !== 2`) — exactly the case
// where the API path would call `setDuck(false)`. While airborne the key stays
// held, so an in-flight speed-drop survives a switch to "nothing".
function __applyAction(a){
    const r = window.Runner.instance_;
    const dino = r.tRex;

    if (window.__duckHeld && a !== 2 && !dino.jumping) {
        // Stand up: covers ending a deliberate ground crouch *and* the
        // one-frame auto-crouch the game performs when a held speed-drop
        // lands. This is exactly when the API path calls setDuck(false).
        __key(40, 'keyup');
        window.__duckHeld = false;
    }
    if (a === 1) {                          // jump
        if (!dino.jumping && !dino.ducking) {
            __key(32, 'keydown');
            __key(32, 'keyup');
        }
    } else if (a === 2) {                   // duck / speed-drop (held down)
        if (!window.__duckHeld) {
            __key(40, 'keydown');
            window.__duckHeld = true;
        }
    }
}

// Clean episode reset. Runner.restart() is the game's own reset path; we only
// skip the intro (headless training has no one to watch it) and let the
// caller choose a start speed. No container width or tRex field is patched
// beyond the intro's own end position: the intro slides the dino from x=0 to
// START_X_POS and leaves it there, and restart() does not move xPos back, so
// an intro-less reset must place it at START_X_POS to match a live game.
function __resetEpisode(){
    const r = window.Runner.instance_;
    __releaseKeys();
    window.__vt = 0;
    r.restart();
    r.playing = true;
    r.activated = true;
    r.playingIntro = false;
    r.tRex.playingIntro = false;
    r.crashed = false;
    r.paused = false;
    r.runningTime = 4e7;      // past CLEAR_TIME: obstacles are live at once
    r.distanceRan = 0;
    if (window.__startSpeedMin != null) {
        r.currentSpeed = window.__startSpeedMin +
            Math.random() * (window.__startSpeedMax - window.__startSpeedMin);
    } else {
        r.currentSpeed = (window.__startSpeed != null)
            ? window.__startSpeed : r.config.SPEED;
    }
    r.time = window.__vt;
    r.horizon.reset();
    r.tRex.reset();
    r.tRex.xPos = r.tRex.config.START_X_POS;
    if (r.invert) { r.invert(true); }
    return true;
}

function __install(stubPaint){
    const r = window.Runner.instance_;
    if (!r) { return {ok: false, reason: 'NO_RUNNER'}; }
    window.__vt = 0;
    performance.now = function(){ return window.__vt; };
    r.scheduleNextUpdate = function(){ this.updatePending = false; };
    if (r.raqId) { cancelAnimationFrame(r.raqId); r.raqId = 0; }
    // Every restart() plays a sound, and a training run restarts thousands of
    // times per minute. Headless Chrome has no audio device, so those source
    // nodes never finish and accumulate until the renderer stalls (observed as
    // a page.evaluate that never returns). The run is muted anyway: drop audio.
    r.playSound = function(){};
    if (r.audioContext && r.audioContext.state !== 'closed') {
        try { r.audioContext.close(); } catch (e) {}
    }
    if (stubPaint) {
        const ctx = r.canvasCtx;
        if (ctx) { ctx.drawImage = function(){}; ctx.clearRect = function(){}; }
    }
    // Reward defaults; train.py overrides them explicitly.
    window.__deathPenalty = -1.0;
    window.__aliveReward = 0.1;
    window.__wastePenalty = -0.05;
    window.__duckWaste = -0.5;
    window.__jumpWaste = -0.5;
    window.__airWaste = -0.03;
    window.__duckHoldWaste = -0.03;
    window.__jumpWasteDist = 200.0;
    window.__duckWasteDist = 300.0;
    window.__airWasteDist = 300.0;
    window.__duckHoldDist = 300.0;
    window.__gamma = 0.99;
    window.__nstep = 3;
    window.__startSpeed = null;
    window.__startSpeedMin = null;
    window.__startSpeedMax = null;
    __resetEpisode();
    return {ok: true};
}

// Live mode: keep the game's own rAF loop and paint. Only install the policy
// helpers; do not touch performance.now, scheduleNextUpdate or the canvas.
function __installLive(){
    const r = window.Runner.instance_;
    if (!r) { return {ok: false, reason: 'NO_RUNNER'}; }
    window.__duckHeld = false;
    return {ok: true};
}
"""


# ---------------------------------------------------------------------------
# JavaScript: in-page Q table and policy (shared by training and live play)
# ---------------------------------------------------------------------------
# The discrete state is a compact binning of the 16 features. The exact same
# formula lives in dino_table.py; the two are asserted equal in the tests.
_TABLE_JS = r"""
const TTB = 12, TYPB = 6, DINOB = 4, SPB = 4;
const NSTATES = TTB * TYPB * DINOB * SPB;   // 1152
const IN = 16, OUT = 3;

function __binIndex(x){
    let t = (x[1] < 0 ? 0 : (x[1] > 1 ? 1 : x[1])) * TTB | 0;
    if (t >= TTB) { t = TTB - 1; }
    let typ;
    if (x[0] < 0.5) { typ = 0; }
    else if (x[4] >= 0.5) { typ = (x[5] <= 0.55) ? 4 : 5; }
    else { typ = (x[2] >= 0.28) ? 2 : 1; }
    let dino;
    if (x[8] >= 0.5) { dino = 3; }
    else if (x[7] >= 0.5) { dino = (x[15] >= 0.5) ? 1 : 2; }
    else { dino = 0; }
    let sp = (x[6] < 0 ? 0 : (x[6] > 1 ? 1 : x[6])) * SPB | 0;
    if (sp >= SPB) { sp = SPB - 1; }
    return ((t * TYPB + typ) * DINOB + dino) * SPB + sp;
}

window.__binIndex = __binIndex;

window.__fast = {
    Q:null,
    cur:null, hold:0, margin:0.05, minHold:8, smooth:false, duckOnlyBird:false,
    lazy:1.0,
    // Live-mode counters, also useful when a caller wants behaviour stats.
    ticks:0, airborneTicks:0, duckTicks:0, jumps:0, ducks:0, speedDrops:0,
    unnecessaryJumps:0, unnecessaryDucks:0,

    set(q){ this.Q = Float32Array.from(q); },
    setPolicy(minHold, margin, smooth, duckOnlyBird, lazy){
        this.minHold = minHold; this.margin = margin;
        this.smooth = !!smooth; this.duckOnlyBird = !!duckOnlyBird;
        this.lazy = (lazy == null) ? 0.0 : +lazy;
    },
    _resetPolicy(){ this.cur = null; this.hold = 0; },
    _qrow(x){
        const b = __binIndex(x) * OUT;
        return [this.Q[b], this.Q[b + 1], this.Q[b + 2]];
    },
    argmax(x){
        const q = this._qrow(x);
        if (q[0] >= q[1]) { return q[0] >= q[2] ? 0 : 2; }
        return q[1] >= q[2] ? 1 : 2;
    },
    // Smoothed greedy action for inference. The table still makes every
    // timing-critical decision; smoothing only removes low-value flicker when
    // an action does not clearly beat "nothing".
    greedy(x){
        const q = this._qrow(x);
        let raw = 0, rq = q[0];
        if (q[1] > rq) { raw = 1; rq = q[1]; }
        if (q[2] > rq) { raw = 2; rq = q[2]; }

        const o = (window.Runner.instance_.horizon.obstacles || [])[0];
        const isBird = __isBird(o);

        if (this.duckOnlyBird && raw === 2 && !isBird) { raw = 0; rq = q[0]; }
        if (this.lazy > 0 && raw !== 0 && rq < q[0] + this.lazy) { raw = 0; rq = q[0]; }
        // On the ground a crouch is only useful against a bird that has to be
        // ducked. While airborne the same key is the fast-fall control, so it
        // stays available there.
        if (raw === 2 && !window.Runner.instance_.tRex.jumping) {
            if (!__duckUseful(o)) { raw = 0; rq = q[0]; }
        }

        if (!this.smooth) { this.cur = raw; return raw; }

        if (o || this.cur === null || this.cur === 1) {
            this.cur = raw; this.hold = this.minHold; return raw;
        }
        if (this.hold > 0) { this.hold--; return this.cur; }
        if (raw !== this.cur && rq > q[this.cur] + this.margin) {
            this.cur = raw; this.hold = this.minHold;
        }
        return this.cur;
    },
    qrow(x){
        return this._qrow(x);
    },

    // ------------------------------------------------------------------
    // Training: batched rollout with a per-decision frame-skip schedule.
    // ------------------------------------------------------------------
    rollout(Ks, epsilon){
        const r = window.Runner.instance_;
        if (r.crashed || !r.playing) { __resetEpisode(); }
        const DEATH = window.__deathPenalty != null ? window.__deathPenalty : -1.0;
        const ALIVE = window.__aliveReward != null ? window.__aliveReward : 0.1;
        const WASTE = window.__wastePenalty != null ? window.__wastePenalty : 0.0;
        const DUCKW = window.__duckWaste != null ? window.__duckWaste : 0.0;
        const JUMPW = window.__jumpWaste != null ? window.__jumpWaste : 0.0;
        const AIRW  = window.__airWaste != null ? window.__airWaste : 0.0;
        const DUCKH = window.__duckHoldWaste != null ? window.__duckHoldWaste : 0.0;
        const JUMPD = window.__jumpWasteDist != null ? window.__jumpWasteDist : 200.0;
        const DUCKD = window.__duckWasteDist != null ? window.__duckWasteDist : 300.0;
        const AIRD  = window.__airWasteDist != null ? window.__airWasteDist : 300.0;
        const DUCKDIST = window.__duckHoldDist != null ? window.__duckHoldDist : 300.0;
        const nDec = Ks.length;
        const GAMMA = window.__gamma != null ? window.__gamma : 0.99;
        const NSTEP = window.__nstep != null ? window.__nstep : 3;
        const dS = [], dA = [], dR = [], dS2 = [], dD = [];
        let frames = 0, episodes = 0, best = 0, sumDist = 0;
        let jumps = 0, ducks = 0, noth = 0, speedDrops = 0;
        let badJumps = 0, badDucks = 0, airborne = 0, duckFrames = 0;

        for (let k = 0; k < nDec; k++) {
            const K = Ks[k];
            const s = __featurize();
            let a;
            if (Math.random() < epsilon) { a = (Math.random() * 3) | 0; }
            else { a = this.argmax(s); }

            const wasAir = r.tRex.jumping;
            const wasDuck = r.tRex.ducking;
            const o0 = (r.horizon.obstacles || [])[0];
            const dx = __obstacleDist(o0);
            const birdDuck = __birdNeedsDuck(o0);
            let rsum = 0, dead = false;

            for (let f = 0; f < K; f++) {
                __applyAction(a);
                window.__vt += 1000 / 60;
                r.update();
                frames++;
                if (r.crashed) { dead = true; rsum += DEATH; break; }
                rsum += ALIVE;
                if (r.tRex.jumping) {
                    airborne++;
                    if (AIRW !== 0 && !__obstacleNear(AIRD, 20)) { rsum += AIRW; }
                }
                if (r.tRex.ducking) {
                    duckFrames++;
                    if (DUCKH !== 0 && !__birdNear(DUCKDIST, 20)) { rsum += DUCKH; }
                }
            }

            if (WASTE !== 0) {
                if (a === 1 && wasAir) { rsum += WASTE; }
                if (a === 2 && wasDuck) { rsum += WASTE; }
            }
            // A jump that starts with no cactus in the useful window is waste.
            // High birds (yPos 50) can be run under, so jumping at one is also
            // waste unless it is already close and a second obstacle may need
            // clearing; death feedback teaches the exception.
            if (a === 1 && !wasAir && !wasDuck) {
                jumps++;
                const highBird = __isBird(o0) && !birdDuck;
                if (!o0 || dx > JUMPD || (highBird && dx > 100)) {
                    rsum += JUMPW; badJumps++;
                }
            }
            // Crouching is only useful against a low/mid bird that is close.
            if (a === 2 && !wasAir && !wasDuck) {
                ducks++;
                if (!birdDuck || dx > DUCKD) { rsum += DUCKW; badDucks++; }
            }
            if (a === 2 && wasAir) { speedDrops++; }

            const s2 = __featurize();
            dS.push(s); dA.push(a); dR.push(rsum); dS2.push(s2); dD.push(dead);
            if (a === 1) { if (!wasAir && !wasDuck) { /* already counted */ } }
            else if (a === 2) { /* counted above */ }
            else { noth++; }
            if (r.distanceRan > best) { best = r.distanceRan; }
            if (dead) { episodes++; sumDist += r.distanceRan; __resetEpisode(); }
        }

        // n-step transitions: each stored transition carries the discounted
        // sum of the next up-to-N rewards and bootstraps from the state N
        // decisions ahead (or the terminal state if death comes first).
        const S = [], A = [], R = [], S2 = [], D = [], B = [];
        for (let i = 0; i < nDec; i++) {
            let cum = 0, done = false, j = i, steps = 0;
            for (let t = 0; t < NSTEP; t++) {
                const idx = i + t;
                if (idx >= nDec) break;
                cum += Math.pow(GAMMA, t) * dR[idx];
                j = idx;
                steps = t + 1;
                if (dD[idx]) { done = true; break; }
            }
            const bi = j + 1;
            const targetS = (bi < nDec) ? dS[bi] : dS2[nDec - 1];
            for (let c = 0; c < IN; c++) { S.push(dS[i][c]); }
            A.push(dA[i]);
            R.push(cum);
            for (let c = 0; c < IN; c++) { S2.push(targetS[c]); }
            D.push(done ? 1 : 0);
            B.push(done ? 0.0 : Math.pow(GAMMA, steps));
        }
        return { S:S, A:A, R:R, S2:S2, D:D, B:B, frames:frames, episodes:episodes,
                 best:best, sumDist:sumDist, jumps:jumps, ducks:ducks, noth:noth,
                 speedDrops:speedDrops, unnecessaryJumps:badJumps,
                 unnecessaryDucks:badDucks, airborne:airborne, duck:duckFrames };
    },

    // Deterministic greedy rollout with the same frame-skip, for evaluation.
    evaluate(maxDec, K){
        const r = window.Runner.instance_;
        __resetEpisode();
        this._resetPolicy();
        let dec = 0, frames = 0, airborne = 0, duckFrames = 0;
        let jumps = 0, ducks = 0, speedDrops = 0, badJumps = 0, badDucks = 0;
        while (dec < maxDec && !r.crashed) {
            const s = __featurize();
            const o0 = (r.horizon.obstacles || [])[0];
            const dx = __obstacleDist(o0);
            const birdDuck = __birdNeedsDuck(o0);
            const wasAir = r.tRex.jumping;
            const wasDuck = r.tRex.ducking;
            const a = this.greedy(s);
            if (a === 1 && !wasAir && !wasDuck) {
                jumps++;
                if (!o0 || dx > 200 || (__isBird(o0) && !birdDuck && dx > 100)) { badJumps++; }
            }
            if (a === 2 && !wasAir && !wasDuck) {
                ducks++;
                if (!__duckUseful(o0)) { badDucks++; }
            }
            if (a === 2 && wasAir) { speedDrops++; }
            __applyAction(a);
            for (let f = 0; f < K; f++) {
                window.__vt += 1000 / 60;
                r.update();
                frames++;
                if (r.tRex.jumping) { airborne++; }
                if (r.tRex.ducking) { duckFrames++; }
                if (r.crashed) break;
            }
            dec++;
        }
        return { frames:frames, crashed:r.crashed, distance:r.distanceRan,
                 speed:r.currentSpeed, airborne:airborne, duck:duckFrames,
                 jumps:jumps, ducks:ducks, speedDrops:speedDrops,
                 unnecessaryJumps:badJumps, unnecessaryDucks:badDucks };
    },

    // Steppable interface for the single-frame/watching path.
    reset(){ __resetEpisode(); this._resetPolicy(); return true; },
    step(K){
        const r = window.Runner.instance_;
        if (!r.crashed && r.playing) {
            __applyAction(this.greedy(__featurize()));
        }
        for (let f = 0; f < K; f++) {
            window.__vt += 1000 / 60;
            r.update();
        }
        return { crashed: r.crashed, distance: r.distanceRan,
                 speed: r.currentSpeed, airborne: r.tRex.jumping,
                 ducking: r.tRex.ducking };
    },

    // ------------------------------------------------------------------
    // Live play: one decision per call, using the game's own real-time loop.
    // ------------------------------------------------------------------
    // Manual key action, used by diagnostics and by callers that want to
    // drive the dino without the table policy.
    act(a){
        __applyAction(a);
        const r = window.Runner.instance_;
        return { crashed: r.crashed, distance: r.distanceRan, speed: r.currentSpeed,
                 airborne: r.tRex.jumping, ducking: r.tRex.ducking };
    },
    startLive(){
        const r = window.Runner.instance_;
        if (!r.activated) {
            __key(32, 'keydown');
            __key(32, 'keyup');
        } else if (r.crashed) {
            r.stop();
            r.restart();
        }
        return true;
    },
    resetLive(){
        const r = window.Runner.instance_;
        __releaseKeys();
        r.stop();
        r.restart();
        __releaseKeys();
        this._resetPolicy();
        this.ticks = 0; this.airborneTicks = 0; this.duckTicks = 0;
        this.jumps = 0; this.ducks = 0; this.speedDrops = 0;
        this.unnecessaryJumps = 0; this.unnecessaryDucks = 0;
        return true;
    },
    tick(){
        const r = window.Runner.instance_;
        const before = { crashed: r.crashed, distance: r.distanceRan, speed: r.currentSpeed };
        if (!r.crashed && r.playing) {
            const s = __featurize();
            const o0 = (r.horizon.obstacles || [])[0];
            const dx = __obstacleDist(o0);
            const birdDuck = __birdNeedsDuck(o0);
            const wasAir = r.tRex.jumping;
            const wasDuck = r.tRex.ducking;
            const a = this.greedy(s);
            if (a === 1 && !wasAir && !wasDuck) {
                this.jumps++;
                if (!o0 || dx > 200 || (__isBird(o0) && !birdDuck && dx > 100)) {
                    this.unnecessaryJumps++;
                }
            }
            if (a === 2 && !wasAir && !wasDuck) {
                this.ducks++;
                if (!__duckUseful(o0)) { this.unnecessaryDucks++; }
            }
            if (a === 2 && wasAir) { this.speedDrops++; }
            __applyAction(a);
        }
        this.ticks++;
        if (r.tRex.jumping) { this.airborneTicks++; }
        if (r.tRex.ducking) { this.duckTicks++; }
        return { crashed: r.crashed, distance: r.distanceRan, speed: r.currentSpeed,
                 airborne: r.tRex.jumping, ducking: r.tRex.ducking,
                 ticks: this.ticks, airborneTicks: this.airborneTicks,
                 duckTicks: this.duckTicks, jumps: this.jumps, ducks: this.ducks,
                 speedDrops: this.speedDrops,
                 unnecessaryJumps: this.unnecessaryJumps,
                 unnecessaryDucks: this.unnecessaryDucks,
                 prevDistance: before.distance };
    }
};
"""


def _iife(js: str, tail: str) -> str:
    """Wrap a chunk of declarations plus a tail expression in an IIFE."""
    return "(() => {\n" + js + "\nreturn (" + tail + ");\n})()"


# ---------------------------------------------------------------------------
# JavaScript: single-frame env (tests / stepping)
# ---------------------------------------------------------------------------
_STEP_ENV_JS = _HELPERS_JS + r"""
window.__env = {
    reset(){ __resetEpisode(); return __featurize(); },
    step(a){ __applyAction(a); window.__vt += 1000/60;
             window.Runner.instance_.update();
             const r = window.Runner.instance_;
             return { s: __featurize(), dead: r.crashed, dist: r.distanceRan,
                      airborne: r.tRex.jumping, ducking: r.tRex.ducking }; },
    read(){ const r = window.Runner.instance_;
            return { dead: r.crashed, dist: r.distanceRan, speed: r.currentSpeed,
                     nObs: (r.horizon.obstacles||[]).length,
                     airborne: r.tRex.jumping, ducking: r.tRex.ducking }; }
};
"""


# ---------------------------------------------------------------------------
# JavaScript: batched, in-page rollout with an in-page copy of the Q table
# ---------------------------------------------------------------------------
_FAST_ENV_JS = _HELPERS_JS + _TABLE_JS


class DinoEnv:
    """Single-frame environment (used to watch or step the dino)."""

    def __init__(self, page: Page, stub_paint: bool = False) -> None:
        self.page = page
        flag = "true" if stub_paint else "false"
        boot = page.evaluate(_iife(_STEP_ENV_JS, f"__install({flag})"))
        if not boot or not boot.get("ok"):
            raise RuntimeError(f"Failed to bootstrap Dino environment: {boot}")

    def reset(self) -> list[float]:
        return self.page.evaluate("() => window.__env.reset()")

    def step(self, action: int) -> tuple[list[float], float, bool, dict[str, Any]]:
        res = self.page.evaluate("(a) => window.__env.step(a)", action)
        done = bool(res["dead"])
        reward = -1.0 if done else 1.0
        info = {"distance": res["dist"], "airborne": res["airborne"],
                "ducking": res["ducking"]}
        return res["s"], reward, done, info

    def read(self) -> dict[str, Any]:
        return self.page.evaluate("() => window.__env.read()")


class FastDinoEnv:
    """Batched environment with an in-page Q-table copy (used for training)."""

    def __init__(self, page: Page, stub_paint: bool = True) -> None:
        self.page = page
        flag = "true" if stub_paint else "false"
        boot = page.evaluate(_iife(_FAST_ENV_JS, f"__install({flag})"))
        if not boot or not boot.get("ok"):
            raise RuntimeError(f"Failed to bootstrap FastDino environment: {boot}")

    def set_table(self, q_flat: Sequence[float]) -> None:
        """Push the flattened Q table into the page (the JS copy is read-only)."""
        self.page.evaluate("(q) => window.__fast.set(q)", list(q_flat))

    def rollout(self, skips: Sequence[int], epsilon: float) -> dict[str, Any]:
        """Collect one batch of decisions.

        ``skips`` is the per-decision frame-skip schedule (each entry is how
        many frames that decision is held for).
        """
        out = self.page.evaluate(
            "([ks,e]) => window.__fast.rollout(ks,e)",
            [list(int(k) for k in skips), float(epsilon)],
        )
        n_dec = len(out["A"])
        return {
            "states": np.asarray(out["S"], dtype=np.float32).reshape(-1, STATE_DIM),
            "actions": np.asarray(out["A"], dtype=np.int64),
            "rewards": np.asarray(out["R"], dtype=np.float32),
            "next_states": np.asarray(out["S2"], dtype=np.float32).reshape(-1, STATE_DIM),
            "dones": np.asarray(out["D"], dtype=np.float32),
            "bootstraps": np.asarray(out.get("B", [1.0] * n_dec), dtype=np.float32),
            "frames": out["frames"],
            "decisions": n_dec,
            "episodes": out["episodes"],
            "best": out["best"],
            "sum_dist": out["sumDist"],
            "jumps": out["jumps"],
            "ducks": out["ducks"],
            "noth": out["noth"],
            "speed_drops": out["speedDrops"],
            "unnecessary_jumps": out["unnecessaryJumps"],
            "unnecessary_ducks": out["unnecessaryDucks"],
            "airborne": out["airborne"],
            "duck": out["duck"],
        }

    def set_start_speed(self, speed: float) -> None:
        """Set a fixed episode start speed (disables speed randomization)."""
        self.page.evaluate(
            "(s) => { window.__startSpeed = s; window.__startSpeedMin = null; }",
            float(speed),
        )

    def set_speed_range(self, lo: float, hi: float) -> None:
        """Randomize each episode's start speed uniformly in ``[lo, hi]``."""
        self.page.evaluate(
            "([l,h]) => { window.__startSpeedMin = l; window.__startSpeedMax = h; }",
            [float(lo), float(hi)],
        )

    def set_death_penalty(self, penalty: float) -> None:
        self.page.evaluate("(p) => { window.__deathPenalty = p; }", float(penalty))

    def set_reward(self, alive: float, waste: float) -> None:
        """Per-frame alive reward and no-op-action penalty."""
        self.page.evaluate(
            "([a,w]) => { window.__aliveReward = a; window.__wastePenalty = w; }",
            [float(alive), float(waste)],
        )

    def set_duck_waste(self, penalty: float) -> None:
        """Penalty for starting a crouch with no low/mid bird nearby."""
        self.page.evaluate("(p) => { window.__duckWaste = p; }", float(penalty))

    def set_jump_waste(self, penalty: float) -> None:
        """Penalty for starting a jump with no useful obstacle nearby."""
        self.page.evaluate("(p) => { window.__jumpWaste = p; }", float(penalty))

    def set_air_waste(self, penalty: float) -> None:
        """Per-frame penalty while airborne with no obstacle near/under the dino."""
        self.page.evaluate("(p) => { window.__airWaste = p; }", float(penalty))

    def set_duck_hold_waste(self, penalty: float) -> None:
        """Per-frame penalty while crouched with no low/mid bird nearby."""
        self.page.evaluate("(p) => { window.__duckHoldWaste = p; }", float(penalty))

    def set_waste_distances(self, jump: float, duck: float,
                            air: float = 300.0, duck_hold: float = 300.0) -> None:
        """Distances (px) that make a jump/duck "useful"."""
        self.page.evaluate(
            "([j,d,a,h]) => { window.__jumpWasteDist = j; window.__duckWasteDist = d; "
            "window.__airWasteDist = a; window.__duckHoldDist = h; }",
            [float(jump), float(duck), float(air), float(duck_hold)],
        )

    def set_nstep(self, gamma: float, nstep: int) -> None:
        self.page.evaluate(
            "([g,n]) => { window.__gamma = g; window.__nstep = n; }",
            [float(gamma), int(nstep)],
        )

    def set_policy(self, min_hold: int = 8, margin: float = 0.05,
                   smooth: bool = False, duck_only_bird: bool = False,
                   lazy: float = 1.0) -> None:
        """Tune the inference-time action smoother (anti-twitch)."""
        self.page.evaluate(
            "([m,mg,s,d,l]) => window.__fast.setPolicy(m,mg,s,d,l)",
            [int(min_hold), float(margin), bool(smooth), bool(duck_only_bird),
             float(lazy)],
        )

    def evaluate(self, max_decisions: int, frame_skip: int = 1) -> dict[str, Any]:
        return self.page.evaluate(
            "([n,k]) => window.__fast.evaluate(n,k)", [max_decisions, int(frame_skip)]
        )

    def reset(self) -> None:
        self.page.evaluate("() => window.__fast.reset()")

    def step(self, frames: int = 1) -> dict[str, Any]:
        return self.page.evaluate("(k) => window.__fast.step(k)", int(frames))


class LiveDinoEnv:
    """Real-time environment for ``play.py``.

    The game keeps its own ``requestAnimationFrame`` loop and paints normally.
    ``tick`` makes one greedy decision and dispatches the corresponding keys;
    Python paces the loop at 60 Hz. No virtual clock, no paint stubbing and no
    container/scale changes.
    """

    def __init__(self, page: Page) -> None:
        self.page = page
        boot = page.evaluate(_iife(_FAST_ENV_JS, "__installLive()"))
        if not boot or not boot.get("ok"):
            raise RuntimeError(f"Failed to bootstrap LiveDino environment: {boot}")

    def set_table(self, q_flat: Sequence[float]) -> None:
        self.page.evaluate("(q) => window.__fast.set(q)", list(q_flat))

    def set_policy(self, min_hold: int = 8, margin: float = 0.05,
                   smooth: bool = False, duck_only_bird: bool = False,
                   lazy: float = 1.0) -> None:
        self.page.evaluate(
            "([m,mg,s,d,l]) => window.__fast.setPolicy(m,mg,s,d,l)",
            [int(min_hold), float(margin), bool(smooth), bool(duck_only_bird),
             float(lazy)],
        )

    def start(self, timeout_ms: int = 3000) -> None:
        """Start the game and wait for the intro to hand control over."""
        self.page.evaluate("() => window.__fast.startLive()")
        try:
            self.page.wait_for_function(
                "() => { const r = window.Runner.instance_; "
                "return r.activated && !r.playingIntro; }",
                timeout=timeout_ms,
            )
        except Exception:
            # Headless Chromium may not fire the intro CSS animation event.
            # The intro already widened the container; release the world.
            self.page.evaluate(
                "() => { const r = window.Runner.instance_; "
                "r.activated = true; r.playingIntro = false; r.playing = true; "
                "r.tRex.playingIntro = false; }"
            )

    def reset(self) -> None:
        self.page.evaluate("() => window.__fast.resetLive()")

    def act(self, action: int) -> dict[str, Any]:
        """Dispatch one key action (diagnostics / manual control)."""
        return self.page.evaluate("(a) => window.__fast.act(a)", int(action))

    def tick(self) -> dict[str, Any]:
        return self.page.evaluate("() => window.__fast.tick()")
