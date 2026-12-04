/**
 * Native madmom DBN adaptation at 100 fps, beats_per_bar [3,4].
 * Reuses beat-this-infer's JS decoder structure, with native precomputed
 * logarithmic tempo intervals and float32 observation arithmetic.
 * Input is native exclusive beat/downbeat probability, not Beat This! logits.
 *
 * Adapted from CPJKU/madmom, Copyright (c) 2012-2016 Department of Computational
 * Perception, JKU Linz, and Austrian Research Institute for Artificial Intelligence
 * (OFAI), Vienna. BSD source license retained in THIRD_PARTY_NOTICES.md.
 * Citation: Sebastian Boeck, Florian Krebs and Gerhard Widmer, Joint Beat and
 * Downbeat Tracking with Recurrent Neural Networks, ISMIR 2016.
 *
 * This browser entry uses madmom CC BY-NC-SA 4.0 weights,
 * regenerated separately. No weight bytes are retained with these text sources.
 */
const FRAMES_PER_SECOND=100;

const BEATS_PER_BAR = [3, 4];
const MIN_BPM = 55;
const MAX_BPM = 215;
const TRANSITION_LAMBDA = 100;
const OBSERVATION_LAMBDA = 16;
const THRESHOLD = 0.05;


/** Python's `np.round`: halves go to the even neighbour. */
function roundHalfEven(x) {
    const floor = Math.floor(x);
    const diff = x - floor;
    if (diff < 0.5)
        return floor;
    if (diff > 0.5)
        return floor + 1;
    return floor % 2 === 0 ? floor : floor + 1;
}
function buildBarModel(beats, intervals) {
    const minInterval = (60 * FRAMES_PER_SECOND) / MAX_BPM;
    const maxInterval = (60 * FRAMES_PER_SECOND) / MIN_BPM;
    const lo = roundHalfEven(minInterval);
    const hi = roundHalfEven(maxInterval);
    const perBeat = intervals.reduce((a, b) => a + b, 0);
    const numStates = beats * perBeat;
    const positions = new Float64Array(numStates);
    const stateIntervals = new Int32Array(numStates);
    const first = [];
    const last = [];
    let at = 0;
    for (let b = 0; b < beats; b++) {
        const firsts = [];
        const lasts = [];
        for (const interval of intervals) {
            firsts.push(at);
            // np.linspace(0, 1, interval, endpoint=False) is k * (1 / interval); b is added afterwards.
            const step = 1 / interval;
            for (let k = 0; k < interval; k++) {
                positions[at] = k * step + b;
                stateIntervals[at] = interval;
                at++;
            }
            lasts.push(at - 1);
        }
        first.push(firsts);
        last.push(lasts);
    }
    // Predecessors per state: every state but a beat's first has the state before it (probability 1); the first states of a beat are
    // reached from the last states of the beat before it (the last beat of the bar for the first beat) with the exponential tempo change
    // distribution, rows normalised over the destination tempo, probabilities below machine epsilon dropped.
    const incoming = Array.from({ length: numStates }, () => []);
    const isFirst = new Uint8Array(numStates);
    for (const firsts of first)
        for (const s of firsts)
            isFirst[s] = 1;
    for (let s = 0; s < numStates; s++)
        if (!isFirst[s])
            incoming[s].push({ from: s - 1, prob: 1 });
    const threshold = Number.EPSILON;
    for (let b = 0; b < beats; b++) {
        const fromStates = last[(b + beats - 1) % beats];
        const toStates = first[b];
        for (let i = 0; i < fromStates.length; i++) {
            const row = intervals.map((to) => {
                const p = Math.exp(-TRANSITION_LAMBDA * Math.abs(to / intervals[i] - 1));
                return p <= threshold ? 0 : p;
            });
            const sum = row.reduce((a, p) => a + p, 0);
            for (let j = 0; j < row.length; j++)
                if (row[j] !== 0)
                    incoming[toStates[j]].push({ from: fromStates[i], prob: row[j] / sum });
        }
    }
    const pointers = new Uint32Array(numStates + 1);
    let edges = 0;
    for (let s = 0; s < numStates; s++) {
        incoming[s].sort((a, b) => a.from - b.from);
        pointers[s] = edges;
        edges += incoming[s].length;
    }
    pointers[numStates] = edges;
    const from = new Uint32Array(edges);
    const logProbs = new Float64Array(edges);
    const branch = new Int32Array(numStates).fill(-1);
    let branchCount = 0;
    for (let s = 0; s < numStates; s++) {
        incoming[s].forEach((edge, k) => {
            from[pointers[s] + k] = edge.from;
            logProbs[pointers[s] + k] = Math.log(edge.prob);
        });
        if (incoming[s].length !== 1 || incoming[s][0].from !== s - 1)
            branch[s] = branchCount++;
    }
    // Observation pointers: the first 1 / lambda of every beat reads the beat density, the first 1 / lambda of the bar the downbeat one.
    const border = 1 / OBSERVATION_LAMBDA;
    const density = new Uint8Array(numStates);
    for (let s = 0; s < numStates; s++) {
        if (positions[s] % 1 < border)
            density[s] = 1;
        if (positions[s] < border)
            density[s] = 2;
    }
    return { beats, numStates, positions, pointers, from, logProbs, density, branch, branchCount };
}

/**
 * Viterbi decoding in log space with a uniform initial distribution (`HiddenMarkovModel.viterbi`): the best path and its log probability.
 * A state whose only predecessor is the state before it (probability 1, log 0) takes that state's value plus the density; the states
 * listed in `branchStates` take the maximum over their predecessors, the first of equal ones winning, as madmom does.
 */
function viterbi(model, logDensities, frames) {
    const { numStates, pointers, from, logProbs, density, branch, branchCount } = model;
    const branchStates = new Uint32Array(branchCount);
    for (let s = 0; s < numStates; s++)
        if (branch[s] >= 0)
            branchStates[branch[s]] = s;
    let previous = new Float64Array(numStates).fill(Math.log(1 / numStates));
    let current = new Float64Array(numStates);
    const back = new Uint16Array(frames * branchCount);
    const d = new Float64Array(3);
    for (let frame = 0; frame < frames; frame++) {
        d[0] = logDensities[frame * 3];
        d[1] = logDensities[frame * 3 + 1];
        d[2] = logDensities[frame * 3 + 2];
        for (let state = 1; state < numStates; state++)
            current[state] = previous[state - 1] + d[density[state]];
        const row = frame * branchCount;
        for (let k = 0; k < branchCount; k++) {
            const state = branchStates[k];
            const dens = d[density[state]];
            let best = -Infinity;
            let bestFrom = 0;
            for (let p = pointers[state]; p < pointers[state + 1]; p++) {
                const candidate = previous[from[p]] + logProbs[p] + dens;
                if (candidate > best) {
                    best = candidate;
                    bestFrom = from[p];
                }
            }
            current[state] = best;
            back[row + k] = bestFrom;
        }
        const swap = previous;
        previous = current;
        current = swap;
    }
    let state = 0;
    for (let s = 1; s < numStates; s++)
        if (previous[s] > previous[state])
            state = s;
    const logProb = previous[state];
    if (!Number.isFinite(logProb))
        return { path: new Uint16Array(0), logProb };
    const path = new Uint16Array(frames);
    for (let frame = frames - 1; frame >= 0; frame--) {
        path[frame] = state;
        state = branch[state] >= 0 ? back[frame * branchCount + branch[state]] : state - 1;
    }
    return { path, logProb };
}
/**
 * Beat and downbeat times in seconds from the native exclusive probabilities, decoded with madmom's DBN. Frames before the first and after the
 * last frame where either probability reaches 0.05 are dropped; the bar length (3 or 4 beats) whose best path is more likely wins;
 * each beat sits on the frame of highest activation inside its stretch of the path. Every downbeat is one of the beats.
 */
export function dbnFromProbabilities(beat, downbeat, intervals) {
    const total = beat.length;

    // Native madmom probabilities are used directly, with no epsilon clamp or sigmoid.
    const act = new Float64Array(total * 2);
    let firstFrame = -1;
    let lastFrame = -1;
    for (let t = 0; t < total; t++) {
        const b = beat[t];
        const d = downbeat[t];
        const a = b;
        act[2 * t] = a;
        act[2 * t + 1] = d;
        if (a >= THRESHOLD || d >= THRESHOLD) {
            if (firstFrame < 0)
                firstFrame = t;
            lastFrame = t;
        }
    }
    if (firstFrame < 0)
        return { beats: [], downbeats: [] };
    const frames = lastFrame + 1 - firstFrame;
    // log densities of no beat, beat and downbeat per frame (`RNNDownBeatTrackingObservationModel.log_densities`)
    const logDensities = new Float64Array(frames * 3);
    for (let t = 0; t < frames; t++) {
        const a = act[2 * (t + firstFrame)];
        const d = act[2 * (t + firstFrame) + 1];
        logDensities[3 * t] = Math.fround(Math.log(Math.fround(Math.fround(1 - Math.fround(a + d)) / (OBSERVATION_LAMBDA - 1))));
        logDensities[3 * t + 1] = Math.fround(Math.log(a));
        logDensities[3 * t + 2] = Math.fround(Math.log(d));
    }
    const models = BEATS_PER_BAR.map(beats => buildBarModel(beats, intervals));
    let best;
    for (const model of models) {
        const result = viterbi(model, logDensities, frames);
        if (!best || result.logProb > best.logProb)
            best = { model, ...result };
    }
    if (!best || best.path.length === 0)
        return { beats: [], downbeats: [] };
    const { model, path } = best;
    // correct=True: one beat per stretch of the path inside a beat range, at the frame of highest activation in it
    const beats = [];
    const downbeats = [];
    let t = 0;
    while (t < frames) {
        if (model.density[path[t]] < 1) {
            t++;
            continue;
        }
        let end = t;
        while (end < frames && model.density[path[end]] >= 1)
            end++;
        let peak = t;
        let peakValue = -Infinity;
        for (let u = t; u < end; u++) {
            for (let c = 0; c < 2; c++) {
                const v = act[2 * (u + firstFrame) + c];
                if (v > peakValue) {
                    peakValue = v;
                    peak = u;
                }
            }
        }
        const time = (peak + firstFrame) / FRAMES_PER_SECOND;
        beats.push(time);
        if (Math.floor(model.positions[path[peak]]) === 0)
            downbeats.push(time);
        t = end;
    }
    return { beats, downbeats };
}
