/* eslint-disable */
"use strict";

/**
 * LCK 밴픽 시뮬레이터 순수 JS 추론 엔진.
 * Python sim/engine.py + sim/stack.py + sim/model.py + sim/winprob.py + sim/server.py 로직을
 * 브라우저/Node.js에서 서버 없이 동일하게 실행한다.
 */
(function (root, factory) {
  if (typeof module !== "undefined" && module.exports) {
    module.exports = factory();
  } else {
    root.DraftEngine = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const ROLES = ["Top", "Jungle", "Mid", "Bot", "Support"];
  const ROLE_IDX = { Top: 0, Jungle: 1, Mid: 2, Bot: 3, Support: 4 };
  const ORDER = [
    ["B", "blue", "B1"], ["B", "red", "B2"], ["B", "blue", "B3"],
    ["B", "red", "B4"], ["B", "blue", "B5"], ["B", "red", "B6"],
    ["P", "blue", "P1"], ["P", "red", "P2"], ["P", "red", "P3"],
    ["P", "blue", "P4"], ["P", "blue", "P5"], ["P", "red", "P6"],
    ["B", "red", "B7"], ["B", "blue", "B8"], ["B", "red", "B9"],
    ["B", "blue", "B10"],
    ["P", "red", "P7"], ["P", "blue", "P8"], ["P", "blue", "P9"],
    ["P", "red", "P10"],
  ];
  const SLOT_CLASS = [
    "b1", "b1", "b1", "b1", "b1", "b1",
    "p1", "p1", "p1", "p1", "p1", "p1",
    "b2", "b2", "b2", "b2",
    "p2", "p2", "p2", "p2",
  ];
  const RANK_SRC = {
    P: ["l_presence_cur", "slot_rate", "p_share_avail", "team_share_recent", "syn_co"],
    B: ["l_presence_cur", "slot_rate", "o_share_avail", "team_bshare_recent", "o_tshare_recent"],
  };
  const ROLE_RANK_SRC = {
    P: ["p_share_avail", "l_presence_cur", "team_share_recent"],
    B: ["o_share_avail", "l_presence_cur"],
  };
  const FLOOR = 0.004;
  const LOG_FLOOR = Math.log(FLOOR);
  const LOG_0005 = Math.log(0.005);
  const LOG_001 = Math.log(0.01);
  const LOG_02 = Math.log(0.2);
  const LOG_60 = Math.log(60);
  const LOG_1E9 = Math.log(1e-9);
  const BOT_PAIR = { Bot: "Support", Support: "Bot" };
  const UPPER = new Set(["Top", "Jungle", "Mid"]);

  function phase(step) {
    return step < 12 ? 1 : 2;
  }

  function head(kind, step) {
    const side = ORDER[step][1];
    return `${kind === "B" ? "ban" : "pick"}${phase(step)}${side === "blue" ? "f" : "s"}`;
  }

  function gbmGroup(h) {
    return h.slice(0, -1);
  }

  function kindOf(h) {
    return h.startsWith("pick") ? "pick" : "ban";
  }

  function nextPick(step, side) {
    for (let k = step + 1; k < 20; k++) {
      if (ORDER[k][0] === "P" && ORDER[k][1] === side) return k;
    }
    return null;
  }

  function entropyArr(vals) {
    let s = 0;
    for (let i = 0; i < vals.length; i++) s += vals[i];
    if (s <= 0) return 0;
    let h = 0;
    for (let i = 0; i < vals.length; i++) {
      const v = vals[i];
      if (v > 0) {
        const p = v / s;
        h -= p * Math.log(p);
      }
    }
    return h;
  }

  function softmax(arr) {
    let mx = -Infinity;
    for (let i = 0; i < arr.length; i++) if (arr[i] > mx) mx = arr[i];
    const out = new Float64Array(arr.length);
    let sum = 0;
    for (let i = 0; i < arr.length; i++) {
      const e = Math.exp(arr[i] - mx);
      out[i] = e;
      sum += e;
    }
    for (let i = 0; i < arr.length; i++) out[i] /= sum;
    return out;
  }

  function logRankDesc(arr) {
    const n = arr.length;
    const order = new Array(n);
    for (let i = 0; i < n; i++) order[i] = i;
    order.sort((i, j) => {
      const d = arr[j] - arr[i];
      return d !== 0 ? d : i - j;
    });
    const out = new Float64Array(n);
    for (let r = 0; r < n; r++) out[order[r]] = Math.log(r + 1);
    return out;
  }

  function roleMask(roleSet) {
    let m = 0;
    for (const r of roleSet) m |= 1 << ROLE_IDX[r];
    return m;
  }

  function cmpStrDesc(a, b) {
    return a > b ? -1 : a < b ? 1 : 0;
  }

  function sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
  }

  function dot(a, b) {
    let value = 0;
    for (let i = 0; i < a.length; i++) value += a[i] * b[i];
    return value;
  }

  function logSumExp(a) {
    const m = Math.max(...a);
    return m + Math.log(a.reduce((v, x) => v + Math.exp(x - m), 0));
  }

  // G2+ Ban1. 직전 양 팀의 밴과 신규 밴은 각각 별도 조건부 분포를 갖는다.
  function banMixture(scores, names, rows, ctx, prior, weights) {
    const [gate, inner] = weights;
    const groups = [[], [], []];
    const { step, side, g } = ctx;
    const previous = new Map();
    if (prior) prior.actions.forEach((a, i) => {
      if (a && a.c && ORDER[i][0] === "B") previous.set(a.c, i);
    });
    const change = prior ? (prior.blue === g.teams.blue ? -1 : 1) : 0;
    rows.forEach((x, i) => groups[x[4] > .5 ? 0 : x[5] > .5 ? 1 : 2].push(i));
    const context = [1, rows[0][11], change, +(side === "blue"), Math.min(5, g.game_no) / 5,
      (step % 6) / 5, groups[0].length / 5, groups[1].length / 5,
      Math.fround(rows.reduce((v, x) => v + x[10], 0) / rows.length)];
    const result = new Float64Array(scores.length);
    for (let k = 0; k < groups.length; k++) {
      const ids = groups[k];
      if (!ids.length) continue;
      const raw = ids.map(i => scores[i]);
      const volume = logSumExp(raw);
      const slots = ids.map(i => previous.get(names[i]) ?? -1);
      const min = Math.min(...slots), active = slots.map(t => +(t >= 0 && t < 6));
      const same = slots.map(t => +(t >= 0 && Math.floor(t / 2) === Math.floor(step / 2)));
      const first = slots.map(t => +(t >= 0 && t === min));
      const info = [active.reduce((a, b) => a+b, 0), +same.some(Boolean), +active.some(Boolean),
        +same.some((yes, j) => yes && first[j])];
      const oneHot = a => [0, 1].flatMap(j => a.map(t => j === k ? t : 0));
      const gx = [...oneHot(context), volume, Math.max(...raw), Math.max(...ids.map(i => rows[i][6])),
        Math.fround(ids.reduce((v, i) => v + rows[i][10], 0) / ids.length),
        Math.max(...ids.map(i => rows[i][7])), ...oneHot(info)];
      const logMass = volume + dot(gx, gate);
      const within = ids.map((i, j) => {
        const x = rows[i];
        const f = [scores[i]-volume, x[0], x[1], x[6], x[7], x[8], x[9], x[10],
          active[j], same[j], first[j], Math.floor(slots[j]/2), same[j]*change,
          first[j]*change, active[j]*change, first[j]*+(step < 2)];
        return scores[i] + dot(f, inner.slice(k*f.length, (k+1)*f.length));
      });
      const norm = logSumExp(within);
      ids.forEach((i, j) => result[i] = logMass + within[j] - norm);
    }
    return result;
  }

  // 공개된 역할 배정의 전체 확률을 합산한다. 남은 빈칸의 (5-n)! 순열은 공통 인자다.
  function pairMarginal(scores, names, rows, ctx, fixed, weights, K) {
    const [pairWeights, orderWeights] = weights;
    const { side, g, E } = ctx;
    const ids = names.map((_, i) => i).sort((i, j) => scores[j] - scores[i]).slice(0, K);
    const skill = name => {
      const c = E.c2i.get(name), rp = ctx.roleProbs(c).probs;
      const n = ROLES.map(r => E.S.players[g.roster[side][r]]?.pc[c]?.[1] ?? 0);
      const fit = n.map((v, r) => Math.log(rp[r]) + .8*Math.log1p(v) + .35*+(v>0));
      return { c, n, fit, u: fit.map(Math.exp) };
    };
    const picked = Object.keys(ctx.picks[side]).map(name => ({ ...skill(name), fixed: ROLE_IDX[fixed[name]] }));
    const joint = new Float64Array(25), open = new Float64Array(5);
    let total = 0;
    function assign(k, used, mass) {
      if (k === picked.length) {
        total += mass;
        for (let r = 0; r < 5; r++) if (!(used & (1 << r))) {
          open[r] += mass;
          for (let t = 0; t < 5; t++) if (r !== t && !(used & (1 << t))) joint[5*r+t] += mass;
        }
        return;
      }
      const item = picked[k];
      for (let r=0; r<5; r++) if (!(used & (1<<r)) && (item.fixed == null || item.fixed === r))
        assign(k+1, used | (1<<r), mass*item.u[r]);
    }
    assign(0, 0, 1);
    const candidates = ids.map(i => {
      const { c, n, fit, u } = skill(names[i]);
      const role = fit.indexOf(Math.max(...fit));
      const norm = dot(u, open);
      const comfort = n.reduce((v, count, r) => v + Math.log1p(count)*u[r]*open[r], 0) / norm;
      const power = [scores[i], ...[1,5,6,7,9,10,11].map(j => rows[i][j]), comfort,
        ...ROLES.map((_,r) => +(r === role))];
      return { c, u, role, power, single: Math.log(norm / total) };
    });
    const pairs = [], pairScores = [];
    for (let i=0; i<K; i++) for (let j=i+1; j<K; j++) {
      const a = candidates[i], b = candidates[j];
      let possible = 0;
      for (let r=0; r<5; r++) for (let t=0; t<5; t++) possible += a.u[r]*joint[r*5+t]*b.u[t];
      const compat = Math.max(-6, Math.log(possible/total + 1e-12) - a.single - b.single);
      const syn = .5*(ctx.coLift(E.coMat, a.c, b.c, null) + ctx.coLift(E.coMat, b.c, a.c, null));
      const bot = +(a.role >= 3 && b.role >= 3 && a.role !== b.role);
      const upper = +(a.role < 3 && b.role < 3);
      const features = [...a.power.slice(0, 9).map((v, k) => v + b.power[k]), compat, syn, syn*bot, syn*upper, bot, upper];
      pairScores.push(dot(features.map(Math.fround), pairWeights));
      const logit = dot(a.power.map((v,k) => Math.fround(v - b.power[k])), orderWeights);
      pairs.push([i, j, sigmoid(logit)]);
    }
    const marginal = new Float64Array(K), p = softmax(pairScores);
    pairs.forEach(([i, j, q], k) => { marginal[i] += p[k]*q; marginal[j] += p[k]*(1-q); });
    const mass = Math.exp(logSumExp(ids.map(i => scores[i])));
    ids.forEach((i, k) => scores[i] = Math.log(.5 * (Math.exp(scores[i]) + mass*marginal[k])));
  }

  class Engine {
    constructor(bundle) {
      this.bundle = bundle;
      this.metaObj = bundle.meta;
      this.champNames = bundle.champ_names;
      this.nChamps = this.champNames.length;
      this.c2i = new Map();
      for (let i = 0; i < this.nChamps; i++) this.c2i.set(this.champNames[i], i);

      this.ko = {};
      for (const ch of this.metaObj.champions) this.ko[ch.c] = ch.ko;

      this.teamsMeta = {};
      for (const t of this.metaObj.teams) this.teamsMeta[t.name] = t;

      this.champFlags = bundle.champ_flags;
      this.S = bundle.stats;
      this.M = this.S.M;
      this.model = bundle.model;
      this.win = bundle.win;
      const extra = this.model.extra;
      // Do not silently mix the live, per-game policy with a frozen residual table.
      if ([6, 10, 11].includes(bundle.v) && (extra || !this.model.stage ||
          this.model.stage.through !== this.model.calibration.through ||
          this.model.stage.through !== bundle.meta.data_until)) {
        throw new Error("정책과 일일 통계 마감일을 확인하세요.");
      }
      if (extra?.f32le) {
        // 월별 OOF 잔차표는 한 번만 복원한다. 브라우저의 바이트 순서와 무관하다.
        const raw = atob(extra.f32le);
        const size = extra.keys.length * this.nChamps;
        if (raw.length !== size * 4) throw new Error("잘못된 v7 잔차표 크기");
        const bytes = new Uint8Array(raw.length);
        for (let i=0; i<bytes.length; i++) bytes[i] = raw.charCodeAt(i);
        const view = new DataView(bytes.buffer);
        const flat = new Float32Array(size);
        for (let i=0; i<size; i++) flat[i] = view.getFloat32(4*i, true);
        const table = Object.create(null);
        extra.keys.forEach((key, i) => {
          table[key] = flat.subarray(i*this.nChamps, (i+1)*this.nChamps);
        });
        this.model = {...this.model, extra: {parts: extra.parts, through: extra.through,
          residual: extra.residual, table}};
      }

      // 특성 이름 → 인덱스 매핑 미리 생성
      this.pickFeatIdx = {};
      this.model.pick_feats.forEach((f, i) => { this.pickFeatIdx[f] = i; });
      this.banFeatIdx = {};
      this.model.ban_feats.forEach((f, i) => { this.banFeatIdx[f] = i; });

      // 스태킹 열 인덱스 미리 생성
      this.stackColIdx = {};
      for (const [key, names] of Object.entries(this.model.stack_map)) {
        const fmap = key.startsWith("pick") ? this.pickFeatIdx : this.banFeatIdx;
        this.stackColIdx[key] = names.map((nm) =>
          nm === "DUO" ? [fmap["duo_bot"], fmap["duo_upper"]] : fmap[nm]
        );
      }

      // 희소 쌍 배열을 빠른 Float64Array(N*N) 매트릭스로 전개 (총 ~1.2MB RAM)
      const N = this.nChamps;
      const expandPair = (flat, mode = 0) => {
        const arr = new Float64Array(N * N);
        for (let i = 0; i < flat.length; i += 3) {
          const a = flat[i], b = flat[i + 1], v = flat[i + 2];
          arr[a * N + b] = v;
          if (mode === 1) arr[b * N + a] = v;
          else if (mode === -1) arr[b * N + a] = -v;
        }
        return arr;
      };
      if (this.model.strategies?.includes("S3")) {
        this.clearLane = expandPair(this.model.clear.lane, -1);
        this.clearCross = expandPair(this.model.clear.cross, -1);
      }
      this.coMat = expandPair(this.S.pairs.co);     // == synn
      this.synxMat = expandPair(this.S.pairs.synx);
      this.munMat = expandPair(this.S.pairs.mun);   // == ce
      this.muxMat = expandPair(this.S.pairs.mux);
      this.mugdMat = expandPair(this.S.pairs.mugd);
      this.mugdnMat = expandPair(this.S.pairs.mugdn);
      if (this.win && this.win.pairs) {
        this.winSynMat = expandPair(this.win.pairs.syn, 1);
        this.winLaneMat = expandPair(this.win.pairs.lane, -1);
        this.winCrossMat = expandPair(this.win.pairs.cross, -1);
      }

      // cor 조회용 Map + partners 배열
      // corList[c*5 + rc] = [[a, ra, val], ...], corMap[c*5 + rc] = Map(a*5+ra -> val)
      this.corList = new Array(N * 5);
      this.corMap = new Array(N * 5);
      for (const [kStr, flat] of Object.entries(this.S.cor)) {
        const k = Number(kStr);
        const list = [];
        const mp = new Map();
        for (let i = 0; i < flat.length; i += 3) {
          const a = flat[i], ra = flat[i + 1], v = flat[i + 2];
          list.push([a, ra, v]);
          mp.set(a * 5 + ra, v);
        }
        this.corList[k] = list;
        this.corMap[k] = mp;
      }

      // seq를 Float64Array(8 * N * N)으로 전개 (약 1.9MB RAM, O(1) 조회)
      this.seqMat = new Float64Array(8 * N * N);
      for (let b = 0; b < 8; b++) {
        const baseB = b * N * N;
        const bObj = this.S.seq[b];
        for (const [aStr, flat] of Object.entries(bObj)) {
          const a = Number(aStr);
          const baseA = baseB + a * N;
          for (let i = 0; i < flat.length; i += 2) {
            this.seqMat[baseA + flat[i]] = flat[i + 1];
          }
        }
      }

      // 선수별 champ Set 미리 생성
      this.playerChampSets = {};
      for (const [p, info] of Object.entries(this.S.players)) {
        this.playerChampSets[p] = new Set(info.c);
      }

      // 임베딩 Float64Array로 변환
      this.embVec = new Array(N);
      for (const [ciStr, vec] of Object.entries(this.S.emb)) {
        this.embVec[Number(ciStr)] = Float64Array.from(vec);
      }
    }

    meta() {
      return this.metaObj;
    }

    // ---- 한 세트 상태 재구성 (server.py Live.game과 동일)
    buildGame(req) {
      const blue = req.blue, red = req.red;
      const rostersReq = req.rosters || {};
      const makeRoster = (t) => {
        const base = Object.assign({}, (this.teamsMeta[t] && this.teamsMeta[t].roster) || {});
        const ov = rostersReq[t] || {};
        for (const r of ROLES) {
          if (ov[r]) base[r] = ov[r];
        }
        for (const r of ROLES) {
          if (!base[r]) throw new Error(`${t} 로스터가 5명이 아닙니다`);
        }
        return base;
      };
      const locked = new Set();
      const sban = {};
      const wins = {};
      let prevWinner = null;
      let prevBans = {};
      let prevOrder = {};
      const history = req.history || [];
      for (const h of history) {
        const sideTeam = { blue: h.blue, red: h.red };
        const pb = {};
        const po = {};
        const hActs = h.actions || [];
        for (let i = 0; i < ORDER.length && i < hActs.length; i++) {
          const [k, s] = ORDER[i];
          const a = hActs[i];
          const c = a && a.c;
          if (!c) continue;
          const team = sideTeam[s];
          if (k === "B") {
            (sban[team] = sban[team] || new Set()).add(c);
            (pb[team] = pb[team] || new Set()).add(c);
          } else {
            locked.add(c);
            (po[team] = po[team] || []).push(a.role);
          }
        }
        prevWinner = h.winner || null;
        if (h.winner) {
          wins[h.winner] = (wins[h.winner] || 0) + 1;
        }
        prevBans = pb;
        prevOrder = po;
      }
      const lg = req.league || "LCK";
      return {
        teams: { blue, red },
        roster: { blue: makeRoster(blue), red: makeRoster(red) },
        game_no: history.length + 1,
        league: lg,
        map_blue: (req.map_blue || blue) === blue ? "blue" : "red",
        locked,
        series_bans: sban,
        prev_bans: prevBans,
        series_wins: wins,
        prev_winner: prevWinner,
        prev_order: prevOrder,
        champ_role: { blue: {}, red: {} },
      };
    }

    // ---- 한 스텝 계산 (server.py Live.step과 동일)
    step(req) {
      const g = this.buildGame(req);
      const picks = { blue: {}, red: {} };
      const rolesTaken = { blue: new Set(), red: new Set() };
      const bans = [];
      const used = new Set();
      const actions = req.actions || [];
      const fixed = { blue: {}, red: {} };
      if (actions.length > ORDER.length) throw new Error("밴픽은 20순번까지 가능합니다");
      for (let i = 0; i < actions.length; i++) {
        const [kind, side] = ORDER[i];
        const a = actions[i];
        const c = a && a.c;
        if (!c) continue;
        if (!this.c2i.has(c) || used.has(c) || g.locked.has(c)) {
          throw new Error(`${c}은(는) 이미 사용할 수 없는 챔피언입니다`);
        }
        used.add(c);
        if (kind === "P") {
          const role = a.role;
          if (role != null && !a.auto) {
            if (!ROLES.includes(role) || Object.values(fixed[side]).includes(role)) {
              throw new Error(`${c}의 포지션이 올바르지 않습니다`);
            }
            fixed[side][c] = role;
          }
          picks[side][c] = role;
        } else {
          bans.push([side, c]);
        }
      }
      const stepIdx = actions.length;
      if (stepIdx > 6) {
        const prior = new Context(this, g, Math.min(stepIdx, 19), picks, bans, rolesTaken, Number(req.best_of || 5), used);
        for (const s of ["blue", "red"]) {
          picks[s] = prior.jointRoles(s, Object.keys(picks[s]), fixed[s]);
          rolesTaken[s] = new Set(Object.values(picks[s]));
        }
      }
      if (stepIdx >= ORDER.length) {
        g.champ_role = picks;
        return { done: true, picks, win: this.winProb(g) };
      }
      const [kind, side, stepName] = ORDER[stepIdx];
      const unavailable = new Set(used);
      for (const c of g.locked) unavailable.add(c);

      const ctx = new Context(this, g, stepIdx, picks, bans, rolesTaken, Number(req.best_of || 5), unavailable);
      if (this.model.flex) ctx.initFlex(fixed);
      if (this.model.strategies) ctx.prefix = actions;
      const pool = [];
      for (let i = 0; i < this.nChamps; i++) {
        const c = this.champNames[i];
        if (!unavailable.has(c)) pool.push(c);
      }
      const { names, roles, X, nRows, nCols } = this._decisionMatrix(ctx, pool);
      const h = head(kind, stepIdx);
      const team = g.teams[side];
      let scores = this._score(X, nRows, nCols, h, stepIdx, g.game_no, side, roles);
      // 배포 시점의 공식 통계만 조회한다. 사용자의 가상 밴픽으로 잔차를 갱신하지 않는다.
      const cal = this.model.calibration;
      const slot = SLOT_CLASS[stepIdx];
      const tables = [`s:${stepIdx}`, `p:${cal.minor}:${slot}`, `l:${g.league}:${slot}`].map(k => cal.table[k]);
      for (let i = 0; i < nRows; i++) {
        const ci = this.c2i.get(names[i]);
        scores[i] *= cal.alpha[stepIdx];
        for (let j = 0; j < 3; j++) if (tables[j]) scores[i] += cal.beta[j] * tables[j][ci];
      }
      const stage = this.model.stage;
      if (stage && (stepIdx < 12 || stage.pairs[stepIdx])) {
        const norm = logSumExp(scores);
        scores = scores.map(v => v - norm);
        if ((stepIdx < 6 && g.game_no > 1) || stage.pairs[stepIdx]) {
          const compact = names.map((_, i) => stage.cols[h].map(j => X[i*nCols+j]));
          if (stepIdx < 6) {
            scores = banMixture(scores, names, compact, ctx, req.history.at(-1), stage.gate);
          } else {
            pairMarginal(scores, names, compact, ctx, fixed[side], stage.pairs[stepIdx], stage.k);
          }
        }
        if (stepIdx < 12) {
          const w = stage.weights[slot];
          const keys = [`world:${slot}`, `league:${g.league}:${slot}`, `slot:${g.league}:${stepIdx}`,
            `patch:${cal.minor}:${slot}:${stepIdx%2}`, `own:${team}:${slot}`, `opp:${g.teams[ctx.other]}:${slot}`];
          const residuals = keys.map(k => stage.table[k]);
          for (let i=0; i<nRows; i++) {
            const ci = this.c2i.get(names[i]);
            scores[i] += w[6] * Math.fround(scores[i]);
            for (let j=0; j<6; j++) if (residuals[j]) scores[i] += w[j] * residuals[j][ci];
          }
        }
      }
      // v7 uses read-only official OOF snapshots, never a user's simulated outcomes.
      const extra = this.model.extra;
      if (extra?.parts.length) {
        if (extra.parts.length !== 1 || extra.parts[0] !== "residual") {
          throw new Error("지원되지 않는 v7 정책입니다.");
        }
        const prior = softmax(scores), opp = g.teams[ctx.other];
        const rd = slot[1], hand = +(side === "red");
        const keys = ["all", `round:${rd}`, `phase:${slot}`, `hand:${slot}:${hand}`,
          `patch:${cal.minor}`, `patch:${cal.minor}:${rd}`, `patch:${cal.minor}:${slot}`,
          `league:${g.league}:${rd}`, `league:${g.league}:${slot}:${hand}`,
          `own:${team}:${slot}`, `opp:${opp}:${slot}`, `take:${team}:${slot[0]}`,
          `face:${opp}:${slot[0]}`, `step:${stepIdx}`, `local:${g.league}:${stepIdx}`];
        const table = keys.map(k => extra.table[k]);
        const w = extra.residual[slot];
        for (let i=0; i<nRows; i++) {
          const ci = this.c2i.get(names[i]);
          scores[i] += w[table.length] * Math.fround(Math.log(Math.max(prior[i], 1e-15)));
          for (let j=0; j<table.length; j++) {
            if (table[j]) scores[i] += w[j] * table[j][ci];
          }
        }
      }
      const p = softmax(scores);

      const order = new Array(nRows);
      for (let i = 0; i < nRows; i++) order[i] = i;
      order.sort((i, j) => {
        const d = p[j] - p[i];
        return d !== 0 ? d : i - j;
      });
      const cands = new Array(nRows);
      for (let k = 0; k < nRows; k++) {
        const i = order[k];
        const nm = names[i];
        cands[k] = {
          c: nm,
          ko: this.ko[nm] || nm,
          p: p[i],
          role: roles[i],
        };
      }
      return {
        done: false, picks,
        step: stepIdx,
        step_name: stepName,
        kind,
        side,
        team,
        game_no: g.game_no,
        open_roles: ROLES.filter((r) => !rolesTaken[side].has(r)),
        locked: Array.from(g.locked).sort(),
        cands,
      };
    }

    // ---- decision_matrix (engine.py 1187줄)
    _decisionMatrix(ctx, pool) {
      const h = head(ctx.kind, ctx.step);
      const feats = ctx.kind === "P" ? this.model.pick_feats : this.model.ban_feats;
      const fmap = ctx.kind === "P" ? this.pickFeatIdx : this.banFeatIdx;
      const nCols = feats.length;
      const names = [];
      const roles = [];
      const rows = [];
      for (let i = 0; i < pool.length; i++) {
        const c = pool[i];
        const side = ctx.kind === "P" ? ctx.side : ctx.other;
        const ci = this.c2i.get(c);
        const view = ctx.flex ? ctx.flexView(ci, side) : ctx;
        const res = ctx.kind === "P" ? view.pickFeatures(c) : view.banFeatures(c);
        if (res && ctx.flex) ctx.flexFeatures(ci, side, res.f);
        if (res === null) continue;
        names.push(c);
        roles.push(res.role);
        rows.push(res.f);
      }
      if (this.model.strategies) ctx.strategyFeatures(names, roles, rows);
      const nRows = names.length;
      // 행 우선 flat Float64Array (이후 float32로 캐스팅)
      const X = new Float64Array(nRows * nCols);
      for (let i = 0; i < nRows; i++) {
        const f = rows[i];
        const off = i * nCols;
        for (let j = 0; j < nCols; j++) {
          const v = f[feats[j]];
          X[off + j] = v !== undefined ? v : 0.0;
        }
      }
      if (nRows > 0) {
        // 전체 후보 내 순위
        const colBuf = new Float64Array(nRows);
        for (const src of RANK_SRC[ctx.kind]) {
          const sj = fmap[src];
          const dj = fmap[`rank_${src}`];
          for (let i = 0; i < nRows; i++) colBuf[i] = X[i * nCols + sj];
          const lr = logRankDesc(colBuf);
          for (let i = 0; i < nRows; i++) X[i * nCols + dj] = lr[i];
        }
        // 포지션별 인덱스 그룹
        const byRole = new Map();
        for (let i = 0; i < nRows; i++) {
          const r = roles[i] || "";
          let arr = byRole.get(r);
          if (!arr) { arr = []; byRole.set(r, arr); }
          arr.push(i);
        }
        for (const src of ROLE_RANK_SRC[ctx.kind]) {
          const sj = fmap[src];
          const dj = fmap[`rank_role_${src}`];
          for (const idx of byRole.values()) {
            const sub = new Float64Array(idx.length);
            for (let k = 0; k < idx.length; k++) sub[k] = X[idx[k] * nCols + sj];
            const lr = logRankDesc(sub);
            for (let k = 0; k < idx.length; k++) X[idx[k] * nCols + dj] = lr[k];
          }
        }
        if (ctx.kind === "P") {
          const lpj = fmap["l_presence_cur"];
          const mj = fmap["role_mass"];
          const shj = fmap["in_role_share"];
          for (const idx of byRole.values()) {
            let sumE = 0;
            for (let k = 0; k < idx.length; k++) sumE += Math.exp(X[idx[k] * nCols + lpj]);
            const m = Math.log(sumE);
            for (let k = 0; k < idx.length; k++) {
              const i = idx[k];
              X[i * nCols + mj] = m;
              X[i * nCols + shj] = X[i * nCols + lpj] - m;
            }
          }
        }
      }
      // server.py 212줄: X.astype(np.float32)
      const X32 = new Float32Array(X.length);
      for (let i = 0; i < X.length; i++) X32[i] = Math.abs(X[i]) < 1e-12 ? 0 : X[i];
      return { names, roles, X: X32, nRows, nCols };
    }

    // ---- stack.py extra_cols
    _extraCols(X, nRows, nCols, h, step, side, roles) {
      const other = side === "blue" ? "red" : "blue";
      const kind = kindOf(h);
      const nExtra = this.model.stack_extra.length;
      const out = new Float64Array(nRows * nExtra);
      const so = nextPick(step, other);
      const ss = kind === "pick" ? step : nextPick(step, side);
      const stackProbs = (mapKey, phKey) => {
        const sm = this.model.stack[String(phKey)];
        if (!sm) return null;
        const cidx = this.stackColIdx[mapKey];
        const w = sm.w, mu = sm.mu, sd = sm.sd;
        const u = new Float64Array(nRows);
        for (let i = 0; i < nRows; i++) {
          const off = i * nCols;
          let acc = 0;
          for (let j = 0; j < cidx.length; j++) {
            const cj = cidx[j];
            const val = Array.isArray(cj) ? Math.fround(X[off + cj[0]] + X[off + cj[1]]) : X[off + cj];
            acc += ((val - mu[j]) / sd[j]) * w[j];
          }
          u[i] = acc;
        }
        return softmax(u);
      };
      const po = so !== null ? stackProbs(`${kind}_opp`, phase(so)) : null;
      const ps = ss !== null ? stackProbs(`${kind}_self`, phase(ss)) : null;

      if (po !== null) {
        const lr = logRankDesc(po);
        for (let i = 0; i < nRows; i++) {
          out[i * nExtra + 0] = Math.log(po[i] + 1e-9);
          out[i * nExtra + 1] = lr[i];
        }
      } else {
        const ln = Math.log(nRows);
        for (let i = 0; i < nRows; i++) {
          out[i * nExtra + 0] = LOG_1E9;
          out[i * nExtra + 1] = ln;
        }
      }
      if (ps !== null) {
        const lr = logRankDesc(ps);
        for (let i = 0; i < nRows; i++) {
          out[i * nExtra + 2] = Math.log(ps[i] + 1e-9);
          out[i * nExtra + 3] = lr[i];
        }
      } else {
        const ln = Math.log(nRows);
        for (let i = 0; i < nRows; i++) {
          out[i * nExtra + 2] = LOG_1E9;
          out[i * nExtra + 3] = ln;
        }
      }
      const nxt = nextPick(step, side);
      const end = nxt !== null ? nxt : 20;
      let nOb = 0;
      for (let k = step + 1; k < end; k++) {
        if (ORDER[k][0] === "P" && ORDER[k][1] === other) nOb++;
      }
      for (let i = 0; i < nRows; i++) {
        let survival = po !== null ? Math.pow(1 - po[i], nOb) : 1.0;
        for (let k = step + 1; k < end; k++) {
          if (ORDER[k][0] === "B") {
            const threat = ORDER[k][1] === other ? ps : po;
            if (threat) survival *= 1 - threat[i];
          }
        }
        out[i * nExtra + 4] = survival;
      }
      if (roles) {
        const byRole = new Map();
        for (let i = 0; i < nRows; i++) {
          const r = roles[i] || "";
          let arr = byRole.get(r);
          if (!arr) { arr = []; byRole.set(r, arr); }
          arr.push(i);
        }
        if (kind === "pick" && ps !== null) {
          for (const idx of byRole.values()) {
            let mass = 0;
            for (let k = 0; k < idx.length; k++) mass += ps[idx[k]];
            if (idx.length === nRows) mass = 1;
            const lm = Math.log(mass + 1e-9);
            let urg = 0;
            for (const i of idx) {
              const stolen = 1 - out[i * nExtra + 4];
              urg += (ps[i] / (mass + 1e-12)) * stolen;
            }
            for (let k = 0; k < idx.length; k++) {
              const i = idx[k];
              out[i * nExtra + 5] = lm;
              out[i * nExtra + 6] = urg;
            }
          }
        } else if (kind === "ban" && po !== null) {
          for (const idx of byRole.values()) {
            let mass = 0;
            for (let k = 0; k < idx.length; k++) mass += po[idx[k]];
            if (idx.length === nRows) mass = 1;
            const lm = Math.log(mass + 1e-9);
            for (let k = 0; k < idx.length; k++) out[idx[k] * nExtra + 7] = lm;
          }
        }
      }
      // model.py 118줄: .astype(np.float32)
      const E32 = new Float32Array(out.length);
      for (let i = 0; i < out.length; i++) E32[i] = Math.abs(out[i]) < 1e-12 ? 0 : out[i];
      return E32;
    }

    // ---- PolicyModel.score (model.py 135줄)
    _score(X, nRows, nCols, h, step, gameNo, side, roles) {
      const m = this.model;
      const k = kindOf(h);
      const nExtra = m.stack_extra.length;
      const E = m.stack ? this._extraCols(X, nRows, nCols, h, step, side, roles) : null;
      const [kx, ke] = m.keep[k];
      const nA = kx.length + (E ? ke.length : 0);

      // A_ (float32 값들을 그대로 유지)
      const A = new Float64Array(nRows * nA);
      for (let i = 0; i < nRows; i++) {
        const xOff = i * nCols;
        const eOff = i * nExtra;
        const aOff = i * nA;
        let p = 0;
        for (let j = 0; j < kx.length; j++) A[aOff + p++] = X[xOff + kx[j]];
        if (E) {
          for (let j = 0; j < ke.length; j++) A[aOff + p++] = E[eOff + ke[j]];
        }
      }

      // 1. 조건부 로짓 점수
      const lm = m.logit[h];
      const lw = lm.w, lmu = lm.mu, lsd = lm.sd;
      const s = new Float64Array(nRows);
      for (let i = 0; i < nRows; i++) {
        const aOff = i * nA;
        let u = 0;
        for (let j = 0; j < nA; j++) u += ((A[aOff + j] - lmu[j]) / lsd[j]) * lw[j];
        s[i] = m.a * u;
      }

      // 2. LightGBM 점수
      if (m.b) {
        const trees = m.gbm[gbmGroup(h)];
        const sideNum = side === "blue" ? 1 : 0;
        const row = new Float64Array(nA + 3);
        row[nA] = step;
        row[nA + 1] = gameNo;
        row[nA + 2] = sideNum;
        for (let i = 0; i < nRows; i++) {
          const aOff = i * nA;
          for (let j = 0; j < nA; j++) row[j] = A[aOff + j];
          let gSum = 0;
          for (let t = 0; t < trees.length; t++) {
            const tree = trees[t];
            const feat = tree[0], thresh = tree[1], left = tree[2], right = tree[3], leaf = tree[4];
            if (feat.length === 0) {
              gSum += leaf[0];
              continue;
            }
            let idx = 0;
            while (idx >= 0) {
              const v = row[feat[idx]];
              idx = (v <= thresh[idx] || Number.isNaN(v)) ? left[idx] : right[idx];
            }
            gSum += leaf[-idx - 1];
          }
          s[i] += m.b * gSum;
        }
      }
      return s;
    }

    // ---- 예상 승률 (winprob.py)
    winProb(g) {
      const w = this.win;
      const tb = g.teams.blue, tr = g.teams.red;
      const lb = (this.teamsMeta[tb] && this.teamsMeta[tb].league) || "LCK";
      const lr = (this.teamsMeta[tr] && this.teamsMeta[tr].league) || "LCK";
      const eloOf = (t, lg) => {
        const ts = this.S.teams[t];
        if (ts && ts.elo !== null && ts.elo !== undefined) return ts.elo;
        return w.elo_init[lg] !== undefined ? w.elo_init[lg] : 1450;
      };
      const elo = ((eloOf(tb, lb) - eloOf(tr, lr)) / 400) * Math.log(10);
      const N = this.nChamps;
      const M = this.M;

      const sideVec = (champRole, roster) => {
        let cw = 0, pw = 0, pe = 0, syn = 0;
        const cs = Object.keys(champRole);
        const cis = cs.map((c) => this.c2i.get(c));
        for (let i = 0; i < cs.length; i++) {
          const c = cs[i], ci = cis[i], r = champRole[c];
          cw += (M.wrx[ci] || 0) / ((M.picks[ci] || 0) + 20);
          const pInfo = this.S.players[roster[r]];
          const pv = pInfo && pInfo.pc[ci];
          const k = pv ? pv[1] : 0;      // pc_mid
          const pcx = pv ? pv[4] : 0;    // pcx_mid
          pw += pcx / (k + 5);
          pe += Math.log1p(k);
        }
        for (let i = 0; i < cis.length; i++) {
          const a = cis[i];
          for (let j = i + 1; j < cis.length; j++) {
            const b = cis[j];
            const idx = a * N + b;
            syn += this.winSynMat ? this.winSynMat[idx] : (this.synxMat[idx] / (this.coMat[idx] + 10));
          }
        }
        return [cw, pw, pe, syn];
      };

      const cb = g.champ_role.blue, cr = g.champ_role.red;
      const db = sideVec(cb, g.roster.blue);
      const dr = sideVec(cr, g.roster.red);
      const rb = {}, rr = {};
      for (const [c, r] of Object.entries(cb)) rb[r] = this.c2i.get(c);
      for (const [c, r] of Object.entries(cr)) rr[r] = this.c2i.get(c);
      let mu = 0, xmu = 0;
      for (const r of ROLES) {
        if (rb[r] !== undefined && rr[r] !== undefined) {
          const idx = rb[r] * N + rr[r];
          mu += this.winLaneMat ? this.winLaneMat[idx] : (this.muxMat[idx] / (this.munMat[idx] + 5));
        }
      }
      if (this.winCrossMat) {
        for (const r1 of ROLES) {
          if (rb[r1] === undefined) continue;
          for (const r2 of ROLES) {
            if (r1 !== r2 && rr[r2] !== undefined) {
              xmu += this.winCrossMat[rb[r1] * N + rr[r2]];
            }
          }
        }
      }
      const side = g.map_blue === "blue" ? 1.0 : -1.0;
      const lineup = (roster, league) => {
        const ids = Object.values(roster).sort();
        const mean = ids.reduce((v, id) => v + (this.S.players[id]?.elo ?? w.elo_init[league] ?? 1450), 0) / 5;
        return [mean, Math.log1p(w.lineups[JSON.stringify(ids)] || 0)];
      };
      const [eb, xb] = lineup(g.roster.blue, lb), [er, xr] = lineup(g.roster.red, lr);
      const x = [elo, side, (eb - er) / 400 * Math.log(10), xb - xr,
                 db[0] - dr[0], db[1] - dr[1], db[2] - dr[2], db[3] - dr[3], mu];
      if (w.arm === "X+L") x.push(xmu);
      const Z = x.map((v, i) => v / w.scale[i]);
      let dl = 0, team = 0, contribution = 0;
      for (let i = 0; i < 4; i++) team += Z[i] * w.w_full[i];
      for (let i = 4; i < Z.length; i++) {
        dl += Z[i] * w.w_draft[i - 4];
        contribution += Z[i] * w.w_full[i];
      }
      return {
        blue: tb,
        red: tr,
        draft: sigmoid(dl),
        full: sigmoid(team + (g.league === "INTL" ? w.intl_draft : 1) * contribution),
        team_only: sigmoid(team),
        eval: w.eval,
      };
    }
  }

  // ---------------------------------------------------------------- Context (engine.py 601줄)
  class Context {
    constructor(eng, g, step, picks, bans, rolesTaken, bestOf, unavailable) {
      this.E = eng;
      this.S = eng.S;
      this.M = eng.M;
      this.g = g;
      this.step = step;
      this.kind = ORDER[step][0];
      this.side = ORDER[step][1];
      this.other = this.side === "blue" ? "red" : "blue";
      this.picks = picks;
      this.bans = bans;
      this.rolesTaken = rolesTaken;
      this.gameNo = g.game_no;
      this.bestOf = bestOf;
      this.unavailable = unavailable;
      this.unavailIdx = new Set();
      for (const c of unavailable) {
        const ci = eng.c2i.get(c);
        if (ci !== undefined) this.unavailIdx.add(ci);
      }

      const lm = this.S.lmeta[g.league] || this.S.lmeta["LCK"];
      const lmc = this.S.lmeta_cur[g.league] || this.S.lmeta_cur["LCK"];
      this.LG = lm.G;
      this.lp = lm.pres;
      this.lslot = lm.slot;
      this.LGc = lmc.G;
      this.lpc = lmc.pres;

      this._cache = new Map();
      this._roleOrder = {
        blue: this._roleOrderProbs("blue"),
        red: this._roleOrderProbs("red"),
      };
      this.home = {};
      for (const s_ of ["blue", "red"]) {
        const ts = this.S.teams[g.teams[s_]];
        const hl = (ts && ts.home) || g.league;
        this.home[s_] = this.S.lmeta[hl] || lm;
      }
      // 상대/우리 팀 픽 인덱스 배열 미리 캐싱
      this.pickIdx = {
        blue: Object.keys(picks.blue).map((c) => eng.c2i.get(c)),
        red: Object.keys(picks.red).map((c) => eng.c2i.get(c)),
      };
      this.pickPairs = {
        blue: Object.entries(picks.blue).map(([c, r]) => [eng.c2i.get(c), r, ROLE_IDX[r]]),
        red: Object.entries(picks.red).map(([c, r]) => [eng.c2i.get(c), r, ROLE_IDX[r]]),
      };
      this.banPairs = bans.map(([s_, c]) => [s_, eng.c2i.get(c), c]);
    }

    roleProbs(ci) {
      const k = `rp:${ci}`;
      let cached = this._cache.get(k);
      if (cached) return cached;
      let cr = this.M.role[ci];
      let tot = 0;
      if (cr) {
        for (let r = 0; r < 5; r++) tot += cr[r] || 0;
      }
      if (tot < 1) {
        cr = this.S.c.cn_role[ci] || null;
        tot = 0;
        if (cr) {
          for (let r = 0; r < 5; r++) tot += cr[r] || 0;
        }
      }
      const probs = new Float64Array(5);
      const denom = tot + 0.1;
      for (let r = 0; r < 5; r++) probs[r] = ((cr && cr[r]) ? cr[r] : 0) + 0.02;
      for (let r = 0; r < 5; r++) probs[r] /= denom;
      cached = { probs, tot };
      this._cache.set(k, cached);
      return cached;
    }

    _roleOrderProbs(side) {
      const team = this.g.teams[side];
      const ts = this.S.teams[team];
      const k = String(Object.keys(this.picks[side]).length);
      const openRoles = ROLES.filter((r) => !this.rolesTaken[side].has(r));
      const gk = Math.max(this.S.grole_n[k] || 0, 1e-6);
      const tk = (ts && ts.trole_n[k]) || 0;
      const gr = this.S.grole[k];
      const tr = ts && ts.trole[k];
      const raw = {};
      let sum = 0;
      for (const r of openRoles) {
        const ri = ROLE_IDX[r];
        const prior = (((gr && gr[ri]) || 0) + 0.5) / (gk + 2.5);
        const v = (((tr && tr[ri]) || 0) + 5 * prior) / (tk + 5);
        raw[r] = v;
        sum += v;
      }
      if (!sum) sum = 1.0;
      const out = {};
      for (const r of openRoles) out[r] = raw[r] / sum;
      return out;
    }

    // One pass over distinct public assignments. Conditioning on an empty role
    // gives both the best prefix and the entropy of the remaining uncertainty.
    initFlex(fixed) {
      this.flexRoot = this;
      this.flex = {};
      this.views = new Map();
      this.maxLifts = new Map();
      for (const side of ["blue", "red"]) {
        const locked = fixed[side];
        const slots = ROLES.filter(r => !Object.values(locked).includes(r));
        const champs = Object.keys(this.picks[side]), free = champs.filter(c => !locked[c]);
        const scores = free.map(c => this.flexScores(this.E.c2i.get(c), side));
        const st = this.flex[side] = { bestExisting: -Infinity, bestWithout: {}, order: {}, assigned: {},
          open: new Float64Array(5), conditional: new Float64Array(5), cache: new Map() };
        let z = 0, moment = 0, half = 0;
        const visit = (order, s) => {
          if (order.length < free.length) {
            for (const r of slots) if (!order.includes(r)) {
              visit([...order, r], s + scores[order.length][ROLE_IDX[r]]);
            }
            return;
          }
          const w = Math.exp(s);
          z += w;
          moment += w * s;
          const remaining = slots.filter(r => !order.includes(r));
          if (remaining.includes("Bot") !== remaining.includes("Support")) half += w;
          if (Math.round(s * 1e10) > Math.round(st.bestExisting * 1e10)) st.bestExisting = s;
          let mapping = null;
          for (const r of remaining) {
            const j = ROLE_IDX[r];
            st.open[j] += w;
            st.conditional[j] += w * s;
            if (r in st.bestWithout && Math.round(s * 1e10) <= Math.round(st.bestWithout[r] * 1e10)) continue;
            st.bestWithout[r] = s;
            st.order[r] = [...order, r].map(a => ROLE_IDX[a]).join("");
            if (!mapping) mapping = Object.fromEntries(champs.map(c => [c, locked[c] || order[free.indexOf(c)]]));
            st.assigned[r] = mapping;
          }
        };
        visit([], 0);
        st.entropy = Math.max(0, Math.log(z) - moment / z);
        st.half = half / z;
        st.hardHalf = +(this.rolesTaken[side].has("Bot") !== this.rolesTaken[side].has("Support"));
        for (let j = 0; j < 5; j++) {
          const mass = st.open[j];
          st.conditional[j] = mass ? Math.max(0, Math.log(mass) - st.conditional[j] / mass) : 0;
          st.open[j] /= z;
        }
      }
    }

    flexScores(ci, side) {
      const { probs } = this.roleProbs(ci);
      return ROLES.map((r, i) =>
        Math.log(probs[i]) + (this.E.playerChampSets[this.g.roster[side][r]]?.has(ci) ? 1 : 0));
    }

    chooseFlex(ci, side) {
      const st = this.flex[side];
      if (st.cache.has(ci)) return st.cache.get(ci);
      const { probs, tot } = this.roleProbs(ci);
      const scores = this.flexScores(ci, side);
      let role = null, best = -Infinity;
      for (const r in st.bestWithout) {
        const total = Math.round((scores[ROLE_IDX[r]] + st.bestWithout[r]) * 1e10);
        if (total > best || (total === best && st.order[r] < st.order[role])) {
          role = r;
          best = total;
        }
      }
      const result = { role, scores, rp: role ? probs[ROLE_IDX[role]] : 0, tot };
      st.cache.set(ci, result);
      return result;
    }

    flexView(ci, side) {
      const root = this.flexRoot;
      const { role } = this.chooseFlex(ci, side);
      if (!role || !root.rolesTaken[side].has(role)) return root;
      const key = side + role;
      if (!root.views.has(key)) {
        const v = Object.create(root);
        const mapping = root.flex[side].assigned[role];
        v.picks = { ...root.picks, [side]: mapping };
        v.pickPairs = { ...root.pickPairs, [side]: Object.entries(mapping).map(
          ([c, r]) => [root.E.c2i.get(c), r, ROLE_IDX[r]]) };
        v.rolesTaken = { ...root.rolesTaken, [side]: new Set(Object.values(mapping)) };
        v._cache = new Map();
        v._roleOrder = { ...root._roleOrder, [side]: v._roleOrderProbs(side) };
        root.views.set(key, v);
      }
      return root.views.get(key);
    }

    // Same order and masks as strategies_v11.features. Only the public prefix
    // is available here, including skipped bans in their original slots.
    strategyFeatures(names, roles, rows) {
      const tags = this.E.model.strategies;
      const step = this.step, { E, M } = this;
      const own = this.flex[this.side].open, enemy = this.flex[this.other].open;
      const solo = r => r === "Top" || r === "Mid";
      const ids = names.map(c => E.c2i.get(c));
      const bans = (start, stop) => {
        const result = { blue: [], red: [] };
        for (let i = start; i < Math.min(stop, step); i++) {
          const ci = E.c2i.get(this.prefix[i]?.c);
          if (ci !== undefined && this.roleProbs(ci).tot > 0) result[ORDER[i][1]].push(this.mainRole(ci));
        }
        return [result[this.side], result[this.other]];
      };
      const count = (rs, r) => rs.filter(t => t === r).length;
      if (tags.includes("S1") && step >= 12 && step <= 17) {
        const [a, b] = bans(12, 16);
        rows.forEach((f, i) => {
          const r = roles[i], j = ROLE_IDX[r];
          if (step < 16) {
            f.b2_prev_own_same_role = +(a[a.length - 1] === r);
            f.b2_prev_opp_same_role = +(b[b.length - 1] === r);
            f.b2_pinch_own = count(a, r);
            f.b2_pinch_opp = count(b, r);
            f.b2_pinch_x_open = f.b2_pinch_own * enemy[j];
          } else {
            f.r4_opp_pinched = count(b, r);
            f.r4_pinch_contest = f.r4_opp_pinched * enemy[j] * own[j];
          }
        });
      }
      if (tags.includes("S2") && step >= 16) {
        const fresh = new Map();
        if (step === 19) for (const action of this.prefix.slice(17, 19)) {
          if (action?.c) fresh.set(this.picks[this.other][action.c], E.c2i.get(action.c));
        }
        rows.forEach((f, i) => {
          const r = roles[i], j = ROLE_IDX[r];
          if (step === 16) {
            let saved = 0;
            for (const t of [0, 2]) if (t !== j) saved += own[t] * enemy[t];
            f.r4_save_r5 = own[j] * ((1 - enemy[j]) * (1 + saved) - enemy[j] * solo(r));
          } else if (step < 19) {
            const [cp, blind] = this.S.c.cp[ids[i]] || [0, 0];
            f.r5_exposed = enemy[j];
            f.r5_exposed_blind = enemy[j] * (blind + 1) / (cp + blind + 2);
            f.r5_exposed_solo = enemy[j] * solo(r);
          } else if (fresh.has(r)) {
            f.r5_fresh_counter = 1;
            f.r5_fresh_counter_lift = this.coLift(E.munMat, ids[i], fresh.get(r), j);
          }
        });
      }
      if (tags.includes("S3") && step < 6) {
        const [a, b] = bans(0, 6);
        const tier = new Set(E.champNames.map((_, j) => j).filter(j => M.pres[j] > 0)
          .sort((j, k) => M.pres[k] - M.pres[j]).slice(0, 6));
        const left = ids.filter(j => tier.has(j)).length;
        const tpick = this.S.teams[this.g.teams[this.side]]?.tpick || {};
        const targets = ids.map(j => ({id: j, weight: (tpick[j]?.[0] || 0) + 4 * (M.pres[j] || 0) / M.G}))
          .filter(t => t.weight > 0).sort((a, b) => b.weight - a.weight).slice(0, 3);
        for (const t of targets) t.role = this.bestRole(t.id, this.side).role;
        rows.forEach((f, i) => {
          const ci = ids[i], r = this.roleProbs(ci).tot > 0 ? this.mainRole(ci) : null;
          f.b1_role_ban_own = count(a, r);
          f.b1_role_ban_opp = count(b, r);
          let sum = 0, denominator = 0;
          for (const t of targets) if (t.id !== ci) {
            const mat = roles[i] === t.role ? E.clearLane : E.clearCross;
            sum += mat[ci * E.nChamps + t.id] * t.weight;
            denominator += t.weight;
          }
          f.b1_self_clear = sum / Math.max(1e-12, denominator);
          f.b1_s_tier_open = left;
          f.b1_s_tier_last = +(step >= 4 && tier.has(ci));
          f.b1_s_tier_trade = left * f.b1_s_tier_last;
        });
      }
      if (tags.includes("S4")) {
        const legal = new Set(ids);
        const pools = ROLES.map((_, r) => {
          let total = 0, left = 0;
          const tier = [];
          for (let j = 0; j < E.nChamps; j++) {
            const mass = M.role[j]?.[r] || 0;
            if (!mass) continue;
            total += mass;
            if (legal.has(j)) {
              left += mass;
              tier.push({id: j, score: (M.pres[j] || 0) * (mass / (M.picks[j] || mass)) / M.G});
            }
          }
          tier.sort((a, b) => b.score - a.score || cmpStrDesc(E.champNames[a.id], E.champNames[b.id]));
          return {frac: total ? left / total : 1, gap: (tier[0]?.score || 0) - (tier[1]?.score || 0),
                  top: new Set(tier.slice(0, 2).filter(t => t.score > 0).map(t => t.id))};
        });
        rows.forEach((f, i) => {
          const p = pools[ROLE_IDX[roles[i]]];
          f.role_meta_avail_frac = p.frac;
          f.role_meta_tier_gap = p.gap;
          f.role_cliff_urgency = p.top.has(ids[i]) ? 1 - p.frac : 0;
        });
      }
    }

    flexFeatures(ci, side, f) {
      const variant = this.E.model.flex;
      const st = this.flex[side], own = this.flex[this.side], opp = this.flex[this.other];
      const { role, scores } = this.chooseFlex(ci, side);
      const { probs } = this.roleProbs(ci);
      const ri = ROLE_IDX[role];
      f.flex_shift_cost = st.bestWithout[role] - st.bestExisting;
      f.is_flex_slide = +this.rolesTaken[side].has(role);
      f.soft_open_prob = Math.log(st.open[ri]);
      f.soft_role_fit_sum = Math.log(probs.reduce((s, p, i) => s + p * st.open[i], 0));
      if (variant.includes("2")) {
        f.own_flex_entropy = own.entropy;
        f.opp_flex_entropy = opp.entropy;
        const weights = scores.map((s, i) => st.open[i] * Math.exp(s));
        const total = weights.reduce((a, b) => a + b, 0);
        let h = 0, compat = 0, sum = 0;
        for (let i = 0; i < 5; i++) {
          if (!weights[i]) continue;
          const q = weights[i] / total;
          h += q * (st.conditional[i] - Math.log(q));
          const p = this.g.roster[side][ROLES[i]];
          const n = this.S.players[p]?.pc[ci]?.[1] || 0;
          const mass = probs[i] * st.open[i] * (1 - Math.exp(-n));
          compat += 2 * sum * mass;
          sum += mass;
        }
        f.flex_ambiguity_gain = h - st.entropy;
        f.flex_pool_compat = compat;
      }
      if (!variant.includes("3")) return;
      f.bot_half_own = own.half;
      f.bot_half_opp = opp.half;
      f.bot_half_own_hard = own.hardHalf;
      f.bot_half_opp_hard = opp.hardHalf;
      const half = this.flexView(ci, side).pickPairs[side].filter(([, r]) => BOT_PAIR[r]);
      const complete = half.length === 1 && ri >= 3;
      const lift = complete ? this.roleLift(ci, ri, half[0][0], half[0][2]) : 0;
      if (this.kind === "P") {
        let best = 0;
        if (half.length === 1) {
          const [a, r, i] = half[0], key = a * 5 + i;
          if (!this.maxLifts.has(key)) {
            let max = -Infinity;
            for (const [b, j] of this.E.corList[key] || []) {
              if (j === ROLE_IDX[BOT_PAIR[r]] && !this.unavailIdx.has(b))
                max = Math.max(max, this.roleLift(b, j, a, i));
            }
            this.maxLifts.set(key, Number.isFinite(max) ? max : 0);
          }
          best = this.maxLifts.get(key);
        }
        f.completes_bot_duo = +complete;
        f.max_duo_lift = best;
        f.bot_split_synergy_gap = complete ? lift - best : 0;
        f.bot_dependency_complete = complete ? best : 0;
        f.bot_defer_upper = +(this.step < 12 && half.length === 1 && ri < 3);
      } else if (this.step >= 12 && complete) {
        const p = this.g.roster[side][role];
        const n = this.S.players[p]?.pc[ci]?.[1] || 0;
        f.opp_bot_pinch_duo = opp.half * lift;
        f.opp_bot_pinch_pool = opp.half * (n / (this._availTotal(p, 1) + 1)) / this.poolEff(p);
      }
    }

    bestRole(ci, side) {
      if (this.flex) return this.chooseFlex(ci, side);
      const { probs, tot } = this.roleProbs(ci);
      let bestR = null;
      let bestScore = -Infinity;
      let bestRp = 0;
      for (let ri = 0; ri < 5; ri++) {
        const r = ROLES[ri];
        if (this.rolesTaken[side].has(r)) continue;
        const p = this.g.roster[side][r];
        const pset = this.E.playerChampSets[p];
        const bonus = pset && pset.has(ci) ? 1.0 : 0.0;
        const sc = Math.log(probs[ri]) + bonus;
        if (sc > bestScore) {
          bestScore = sc;
          bestR = r;
          bestRp = probs[ri];
        }
      }
      return { role: bestR, rp: bestRp, tot };
    }

    jointRoles(side, champs, fixed) {
      // 최대 5!개 배정에서 역할 로그확률과 선수 경험 합이 가장 큰 배정을 고른다.
      const roles = ROLES.filter(r => !Object.values(fixed).includes(r));
      const free = champs.filter(c => !fixed[c]);
      const scores = free.map(c => {
        const ci = this.E.c2i.get(c);
        const { probs } = this.roleProbs(ci);
        return ROLES.map((r, i) => {
          const seen = this.E.playerChampSets[this.g.roster[side][r]];
          return Math.log(probs[i]) + (seen && seen.has(ci) ? 1 : 0);
        });
      });
      let best = -Infinity, assignment = [];
      function visit(order, total) {
        if (order.length === free.length) {
          const rounded = Math.round(total * 1e10);
          if (rounded > best) { best = rounded; assignment = order; }
          return;
        }
        for (const r of roles) {
          if (!order.includes(r)) visit([...order, r], total + scores[order.length][ROLE_IDX[r]]);
        }
      }
      visit([], 0);
      return Object.fromEntries(champs.map(c => [c, fixed[c] || assignment[free.indexOf(c)]]));
    }

    mainRole(ci) {
      const { probs } = this.roleProbs(ci);
      let best = 0;
      for (let ri = 1; ri < 5; ri++) if (probs[ri] > probs[best]) best = ri;
      return ROLES[best];
    }

    _availTotal(p, tauIdx) {
      const k = `at:${p}:${tauIdx}`;
      let v = this._cache.get(k);
      if (v !== undefined) return v;
      const pInfo = this.S.players[p];
      if (!pInfo) { this._cache.set(k, 0); return 0; }
      const pset = this.E.playerChampSets[p];
      let gone = 0;
      for (const ci of this.unavailIdx) {
        if (pset.has(ci)) {
          const pv = pInfo.pc[ci];
          if (pv) gone += pv[tauIdx];
        }
      }
      v = Math.max(pInfo.n[tauIdx] - gone, 0.0);
      this._cache.set(k, v);
      return v;
    }

    roleLift(ci, rci, ai, rai) {
      const cs = this.S.c;
      const tot = Math.max(cs.cn_games || 0, 1.0);
      const cnC = (cs.cn_role[ci] && cs.cn_role[ci][rci]) || 0;
      const pC = Math.max(cnC / tot, FLOOR);
      const nA = (cs.cn_role[ai] && cs.cn_role[ai][rai]) || 0;
      const mp = this.E.corMap[ci * 5 + rci];
      const nCA = mp ? (mp.get(ai * 5 + rai) || 0) : 0;
      return Math.log((nCA + 3 * pC) / (nA + 3) / pC);
    }

    coh(ci, side) {
      const vec = this.E.embVec[ci];
      if (!vec) return 0.0;
      const arr = this.pickIdx[side];
      if (!arr.length) return 0.0;
      const m = new Float64Array(8);
      let cnt = 0;
      for (let i = 0; i < arr.length; i++) {
        const v = this.E.embVec[arr[i]];
        if (!v) continue;
        for (let d = 0; d < 8; d++) m[d] += v[d];
        cnt++;
      }
      if (!cnt) return 0.0;
      let dot = 0, norm2 = 0;
      for (let d = 0; d < 8; d++) {
        const md = m[d] / cnt;
        dot += vec[d] * md;
        norm2 += md * md;
      }
      return dot / (Math.sqrt(norm2) + 1e-9);
    }

    topMeta(k = 3) {
      let cached = this._cache.get("top_meta");
      if (cached) return cached;
      const cand = [];
      for (const [ciStr, v] of Object.entries(this.lpc)) {
        const ci = Number(ciStr);
        if (!this.unavailIdx.has(ci)) cand.push([v, this.E.champNames[ci], ci]);
      }
      cand.sort((a, b) => (b[0] - a[0]) || cmpStrDesc(a[1], b[1]));
      cached = cand.slice(0, k).map((x) => x[2]);
      this._cache.set("top_meta", cached);
      return cached;
    }

    teamTop(side, k = 3) {
      const key = `tt:${side}`;
      let cached = this._cache.get(key);
      if (cached) return cached;
      const ts = this.S.teams[this.g.teams[side]];
      const cand = [];
      for (let ci = 0; ci < this.E.nChamps; ci++) {
        if (this.unavailIdx.has(ci)) continue;
        const tv = ts && ts.tpick[ci];
        const v = tv ? tv[0] : 0;
        if (v > 0) cand.push([v, this.E.champNames[ci], ci]);
      }
      cand.sort((a, b) => (b[0] - a[0]) || cmpStrDesc(a[1], b[1]));
      cached = cand.slice(0, k).map((x) => x[2]);
      this._cache.set(key, cached);
      return cached;
    }

    poolEff(p) {
      const key = `eff:${p}`;
      let v = this._cache.get(key);
      if (v !== undefined) return v;
      const pInfo = this.S.players[p];
      if (!pInfo) { this._cache.set(key, 1.0); return 1.0; }
      const vals = [];
      for (let i = 0; i < pInfo.c.length; i++) {
        const ci = pInfo.c[i];
        if (!this.unavailIdx.has(ci)) {
          const pv = pInfo.pc[ci];
          vals.push(pv ? pv[1] : 0);
        }
      }
      v = vals.length ? Math.exp(entropyArr(vals)) : 1.0;
      this._cache.set(key, v);
      return v;
    }

    poolRank(p, ci) {
      const key = `rk:${p}`;
      let mp = this._cache.get(key);
      if (!mp) {
        mp = new Map();
        const pInfo = this.S.players[p];
        if (pInfo) {
          const pool = [];
          for (let i = 0; i < pInfo.c.length; i++) {
            const x = pInfo.c[i];
            if (!this.unavailIdx.has(x)) {
              const pv = pInfo.pc[x];
              pool.push([pv ? pv[1] : 0, this.E.champNames[x], x]);
            }
          }
          pool.sort((a, b) => (b[0] - a[0]) || cmpStrDesc(a[1], b[1]));
          for (let i = 0; i < pool.length; i++) mp.set(pool[i][2], i + 1);
        }
        this._cache.set(key, mp);
      }
      return mp.get(ci) || 60;
    }

    poolLeft(p, k = 8) {
      const key = `left:${p}`;
      let res = this._cache.get(key);
      if (res) return res;
      const pInfo = this.S.players[p];
      if (!pInfo) {
        res = [0.0, 0.0, 1.0];
        this._cache.set(key, res);
        return res;
      }
      const pool = [];
      for (let i = 0; i < pInfo.c.length; i++) {
        const x = pInfo.c[i];
        const pv = pInfo.pc[x];
        pool.push([pv ? pv[1] : 0, this.E.champNames[x], x]);
      }
      pool.sort((a, b) => (b[0] - a[0]) || cmpStrDesc(a[1], b[1]));
      const top = [];
      for (let i = 0; i < Math.min(k, pool.length); i++) {
        if (pool[i][0] >= 0.5) top.push(pool[i][2]);
      }
      let left = 0;
      for (let i = 0; i < top.length; i++) if (!this.unavailIdx.has(top[i])) left++;
      const tot = pInfo.n[1];
      const frac = tot > 0 ? this._availTotal(p, 1) / tot : 1.0;
      res = [Math.log1p(left), Math.log1p(top.length - left), Math.min(Math.max(frac, 0.0), 1.0)];
      this._cache.set(key, res);
      return res;
    }

    roleSeq(side, role) {
      const key = `rs:${side}:${role}`;
      let out = this._cache.get(key);
      if (out) return out;
      const rseq = this.S.rseq;
      const oth = side === "blue" ? "red" : "blue";
      const st_ = side === "blue" ? "f" : "s";
      const T = roleMask(this.rolesTaken[side]);
      const O = roleMask(this.rolesTaken[oth]);
      const team = this.g.teams[side];
      const ri = ROLE_IDX[role];
      const nOpen = Math.max(5 - this.rolesTaken[side].size, 1);

      const P = (prefix, prior, a) => {
        const num = (rseq[`${prefix}:${ri}`] || 0) + a * prior;
        const den = (rseq[prefix] || 0) + a;
        return num / den;
      };
      const pg = P(`g:${st_}:${T}`, 1.0 / nOpen, 2);
      const pl = P(`l:${this.g.league}:${st_}:${T}`, pg, 8);
      const po = P(`go:${st_}:${T}:${O}`, pl, 8);
      const pt = P(`t:${team}:${st_}:${T}`, pl, 6);
      const ptk = P(`tk:${team}:${T}`, pl, 6);
      const lpl = Math.log(pl), lpo = Math.log(po), lpt = Math.log(pt);
      out = {
        rs_glob: lpl,
        rs_opp: lpo,
        rs_team: lpt,
        rs_team_any: Math.log(ptk),
        rs_mix: lpt + lpo - lpl,
      };
      this._cache.set(key, out);
      return out;
    }

    roleOrd(side) {
      const key = `rord:${side}`;
      let out = this._cache.get(key);
      if (out) return out;
      const v = {};
      let sum = 0;
      for (const r of ROLES) {
        if (!this.rolesTaken[side].has(r)) {
          const e = Math.exp(this.roleSeq(side, r).rs_mix);
          v[r] = e;
          sum += e;
        }
      }
      if (!sum) sum = 1.0;
      out = {};
      for (const r of Object.keys(v)) out[r] = v[r] / sum;
      this._cache.set(key, out);
      return out;
    }

    seriesState(side) {
      const team = this.g.teams[side];
      const opp = this.g.teams[side === "blue" ? "red" : "blue"];
      const sw = this.g.series_wins || {};
      const pw = this.g.prev_winner;
      return {
        lost_prev: pw !== null && pw !== team ? 1.0 : 0.0,
        won_prev: pw !== null && pw === team ? 1.0 : 0.0,
        series_diff: (sw[team] || 0) - (sw[opp] || 0),
      };
    }

    flexMix(ci, side, role, shareRole) {
      const { probs } = this.roleProbs(ci);
      const openRoles = ROLES.filter((r) => !this.rolesTaken[side].has(r));
      let mass = 0;
      const use = [];
      for (const r of openRoles) {
        const pr = probs[ROLE_IDX[r]];
        mass += pr;
        if (r === role || pr >= 0.05) use.push(r);
      }
      let mix = 0;
      for (const r of use) {
        const sh = r === role ? shareRole : this.playerFeats(side, r, ci).share_avail;
        mix += probs[ROLE_IDX[r]] * Math.exp(sh);
      }
      return { mass, mix, use, probs };
    }

    playerFeats(side, role, ci) {
      const team = this.g.teams[side];
      const p = this.g.roster[side][role];
      const pInfo = this.S.players[p];
      const pv = pInfo && pInfo.pc[ci];
      const pn = pInfo ? pInfo.n : [0, 0, 0, 0];
      const ri = ROLE_IDX[role];
      const G = this.M.G;
      const mRoleVal = (this.M.role[ci] && this.M.role[ci][ri]) || 0;
      const mRole = Math.max(mRoleVal / G, FLOOR);

      const nS = pv ? pv[0] : 0;
      const nM = pv ? pv[1] : 0;
      const nL = pv ? pv[2] : 0;
      const nC = pv ? pv[3] : 0;
      const pcx = pv ? pv[4] : 0;
      const pcgd = pv ? pv[5] : 0;
      const gdn = pv ? pv[6] : 0;

      const cgdN = this.M.cgdn[ci] || 0;
      const cGd = cgdN ? (this.M.cgd[ci] || 0) / cgdN : 0.0;
      const mTeam = Math.max((this.M.picks[ci] || 0) / (2 * G), FLOOR);
      const ts = this.S.teams[team];
      const tp = ts && ts.tpick[ci];
      const tn = ts ? ts.tn : [0, 0, 0];
      const pset = this.E.playerChampSets[p];

      return {
        share_recent: Math.log((nS + 4 * mRole) / (pn[0] + 4)),
        share: Math.log((nM + 10 * mRole) / (pn[1] + 10)),
        share_long: Math.log((nL + 15 * mRole) / (pn[2] + 15)),
        share_avail: Math.log((nM + 10 * mRole) / (this._availTotal(p, 1) + 10)),
        exp: 1 - Math.exp(-nL / 5),
        share_career: Math.log((nC + 15 * mRole) / (pn[3] + 15)),
        exp_career: 1 - Math.exp(-nC / 10),
        ever: pset && pset.has(ci) ? 1.0 : 0.0,
        perf: pcx / (nM + 8),
        gd: (pcgd - cGd * gdn) / (gdn + 5) / 1000,
        tshare_recent: Math.log(((tp ? tp[0] : 0) + 4 * mTeam) / (tn[0] + 4)),
        tshare: Math.log(((tp ? tp[1] : 0) + 10 * mTeam) / (tn[1] + 10)),
      };
    }

    metaFeats(ci) {
      const M = this.M;
      const G = M.G;
      const n = M.picks[ci] || 0;
      const cgdN = M.cgdn[ci] || 0;
      const { tot } = this.roleProbs(ci);
      const pres = M.pres[ci] || 0;
      const gpres = pres / G;
      const cls = SLOT_CLASS[this.step];
      const gslot = ((M.slot[ci] && M.slot[ci][cls]) || 0) / G;
      const lslotV = (this.lslot[ci] && this.lslot[ci][cls]) || 0;
      let flex = 0.0;
      if (tot >= 3) {
        const cr = M.role[ci];
        if (cr) {
          const vals = [cr[0] || 0, cr[1] || 0, cr[2] || 0, cr[3] || 0, cr[4] || 0];
          flex = entropyArr(vals);
        }
      }
      const bans = M.bans[ci] || 0;
      const cs = this.S.c;
      return {
        presence: Math.log((pres + 0.5) / (G + 5)),
        l_presence: Math.log(((this.lp[ci] || 0) + 3 * gpres + 0.3) / (this.LG + 5)),
        l_presence_cur: Math.log(((this.lpc[ci] || 0) + 3 * gpres + 0.3) / (this.LGc + 5)),
        slot_rate: Math.log((lslotV + 3 * gslot + 0.2) / (this.LG + 5)),
        meta_wr: (M.wrx[ci] || 0) / (n + 20),
        early_gd: (M.cgd[ci] || 0) / (cgdN + 10) / 1000,
        flex,
        pick_open_rate: Math.log((n + 0.5) / (Math.max(G - bans, 1.0) + 5)),
        ban_rate: Math.log((bans + 0.5) / (G + 5)),
        map_blue: (this.g.map_blue || "blue") === this.side ? 1.0 : 0.0,
        late_rate: Math.log(((cs.late[ci] || 0) + 3 * gpres + 0.2) / ((cs.late_n || 0) + 3)),
      };
    }

    homeFeats(ci) {
      const gpres = (this.M.pres[ci] || 0) / this.M.G;
      const own = this.home[this.side];
      const opp = this.home[this.other];
      return {
        h_pres_own: Math.log(((own.pres[ci] || 0) + 3 * gpres + 0.3) / (own.G + 5)),
        h_pres_opp: Math.log(((opp.pres[ci] || 0) + 3 * gpres + 0.3) / (opp.G + 5)),
      };
    }

    matchup(ci, ei) {
      const idx = ci * this.E.nChamps + ei;
      const n = this.E.munMat[idx];
      return [this.E.muxMat[idx] / (n + 10), this.E.mugdMat[idx] / (this.E.mugdnMat[idx] + 10) / 1000];
    }

    coLift(mat, ci, ai, roleIdx) {
      const cs = this.S.c;
      const tot = Math.max(cs.cn_games || 0, 1.0);
      const cnC = roleIdx !== null && roleIdx !== undefined
        ? ((cs.cn_role[ci] && cs.cn_role[ci][roleIdx]) || 0)
        : (cs.cn[ci] || 0);
      const pC = Math.max(cnC / tot, FLOOR);
      const nA = cs.cn[ai] || 0;
      const nCA = mat[ci * this.E.nChamps + ai];
      return Math.log((nCA + 5 * pC) / (nA + 5) / pC);
    }

    seqLift(relO, kcB, kaB, ci, ai) {
      const cs = this.S.c;
      const tg = Math.max(cs.kn_tg || 0, 1.0);
      const knC = (kcB ? cs.knB[ci] : cs.knP[ci]) || 0;
      const pC = Math.max(knC / tg, FLOOR);
      const nA = (kaB ? cs.knB[ai] : cs.knP[ai]) || 0;
      const N = this.E.nChamps;
      const b = relO * 4 + kcB * 2 + kaB;
      const val = this.E.seqMat[(b * N + ai) * N + ci];
      return Math.log((val + 5 * pC) / (nA + 5) / pC);
    }

    seqFeats(c, ci, kcB) {
      const own = this.side, opp = this.other;
      const f = {};
      let bSame = 0, bOpp = 0;
      for (let i = 0; i < this.banPairs.length; i++) {
        const [s_, bi] = this.banPairs[i];
        if (s_ === own) bSame += this.seqLift(0, kcB, 1, ci, bi);
        else if (s_ === opp) bOpp += this.seqLift(1, kcB, 1, ci, bi);
      }
      const preB = kcB === 0 ? "bp" : "bb";
      f[preB + "_same"] = bSame;
      f[preB + "_opp"] = bOpp;

      let pSame = 0, pOpp = 0;
      const ownP = this.pickIdx[own], oppP = this.pickIdx[opp];
      for (let i = 0; i < ownP.length; i++) pSame += this.seqLift(0, kcB, 0, ci, ownP[i]);
      for (let i = 0; i < oppP.length; i++) pOpp += this.seqLift(1, kcB, 0, ci, oppP[i]);
      const preP = kcB === 0 ? "pp" : "pb";
      f[preP + "_same"] = pSame;
      f[preP + "_opp"] = pOpp;

      const pb = this.g.prev_bans || {};
      const ownSet = pb[this.g.teams[own]];
      const oppSet = pb[this.g.teams[opp]];
      f.prev_self_ban = ownSet && ownSet.has(c) ? 1.0 : 0.0;
      f.prev_opp_ban = oppSet && oppSet.has(c) ? 1.0 : 0.0;
      return f;
    }

    nOppBeforeNext() {
      let n = 0;
      for (let i = this.step + 1; i < ORDER.length; i++) {
        if (ORDER[i][0] !== "P") continue;
        if (ORDER[i][1] === this.side) return n;
        n++;
      }
      return n;
    }

    perspective(ci, side, prefix) {
      const view = this.flex ? this.flexView(ci, side) : this;
      return view.perspectiveFeatures(ci, side, prefix);
    }

    perspectiveFeatures(ci, side, prefix) {
      const oth = side === "blue" ? "red" : "blue";
      const { role, rp } = this.bestRole(ci, side);
      if (!role) {
        return {
          [`${prefix}_open`]: LOG_0005,
          [`${prefix}_share_avail`]: LOG_FLOOR,
          [`${prefix}_tshare_recent`]: LOG_FLOOR,
          [`${prefix}_rs_mix`]: LOG_001,
          [`${prefix}_syn_co`]: 0.0,
          [`${prefix}_duo`]: 0.0,
          [`${prefix}_counter_co`]: 0.0,
          [`${prefix}_pool_rank`]: LOG_60,
        };
      }
      const ri = ROLE_IDX[role];
      const pf = this.playerFeats(side, role, ci);
      let synCo = 0, duo = 0;
      const sidePairs = this.pickPairs[side];
      for (let i = 0; i < sidePairs.length; i++) {
        const [ai, ra, rai] = sidePairs[i];
        synCo += this.coLift(this.E.coMat, ci, ai, null);
        if (BOT_PAIR[role] === ra || (UPPER.has(role) && UPPER.has(ra))) {
          duo += this.roleLift(ci, ri, ai, rai);
        }
      }
      let counterCo = 0;
      const othPairs = this.pickPairs[oth];
      for (let i = 0; i < othPairs.length; i++) {
        const [ei, er] = othPairs[i];
        if (er === role) counterCo += this.coLift(this.E.munMat, ci, ei, ri);
      }
      return {
        [`${prefix}_open`]: Math.log(rp),
        [`${prefix}_share_avail`]: pf.share_avail,
        [`${prefix}_tshare_recent`]: pf.tshare_recent,
        [`${prefix}_rs_mix`]: this.roleSeq(side, role).rs_mix,
        [`${prefix}_syn_co`]: synCo,
        [`${prefix}_duo`]: duo,
        [`${prefix}_counter_co`]: counterCo,
        [`${prefix}_pool_rank`]: Math.log(this.poolRank(this.g.roster[side][role], ci)),
      };
    }

    comp(c) {
      const info = this.E.champFlags[c];
      if (!info) return 0.0;
      const mine = Object.keys(this.picks[this.side]);
      let hasF = false, hasAp = false, hasAd = false;
      for (let i = 0; i < mine.length; i++) {
        const x = this.E.champFlags[mine[i]];
        if (!x) continue;
        if (x[0]) hasF = true;
        if (x[1]) hasAp = true;
        if (x[2]) hasAd = true;
      }
      const need = [!hasF, !hasAp, !hasAd];
      let fills = 0, unmetAfter = 0;
      for (let k = 0; k < 3; k++) {
        if (need[k]) {
          if (info[k]) fills++;
          else unmetAfter++;
        }
      }
      const bad = Math.max(0, unmetAfter - (5 - mine.length - 1));
      return fills - 2 * bad;
    }

    pickFeatures(c) {
      const ci = this.E.c2i.get(c);
      const { role, rp } = this.bestRole(ci, this.side);
      if (!role) return null;
      const ri = ROLE_IDX[role];
      const f = Object.assign(
        {
          role_fit: Math.log(rp),
          role_order: Math.log((this._roleOrder[this.side][role] || 1e-3) + 1e-3),
        },
        this.metaFeats(ci),
        this.homeFeats(ci)
      );
      const pf = this.playerFeats(this.side, role, ci);
      f.p_exp = pf.exp; f.p_ever = pf.ever; f.p_share = pf.share;
      f.p_share_recent = pf.share_recent; f.p_share_long = pf.share_long;
      f.p_share_avail = pf.share_avail; f.p_perf = pf.perf; f.p_gd = pf.gd;
      f.team_share = pf.tshare; f.team_share_recent = pf.tshare_recent;
      f.p_share_career = pf.share_career; f.p_exp_career = pf.exp_career;
      f.p_career_gap = pf.share_career - pf.share;

      let cw = 0, cg = 0, cco = 0, revealed = false;
      const othPairs = this.pickPairs[this.other];
      for (let i = 0; i < othPairs.length; i++) {
        const [ei, er] = othPairs[i];
        if (er === role) {
          revealed = true;
          const [a, b] = this.matchup(ci, ei);
          cw += a; cg += b;
          cco += this.coLift(this.E.munMat, ci, ei, ri);
        }
      }
      f.counter_wr = cw; f.counter_gd = cg; f.counter_co = cco;

      let syn = 0, sco = 0, duoB = 0, duoU = 0;
      const N = this.E.nChamps;
      const sidePairs = this.pickPairs[this.side];
      for (let i = 0; i < sidePairs.length; i++) {
        const [ai, ra, rai] = sidePairs[i];
        const idx = ci * N + ai;
        syn += this.E.synxMat[idx] / (this.E.coMat[idx] + 15);
        sco += this.coLift(this.E.coMat, ci, ai, null);
        const lift = this.roleLift(ci, ri, ai, rai);
        if (BOT_PAIR[role] === ra) duoB += lift;
        else if (UPPER.has(role) && UPPER.has(ra)) duoU += lift;
      }
      f.synergy = syn; f.syn_co = sco;
      f.comp = this.comp(c);
      f.save = pf.exp * (this.bestOf - this.gameNo) / this.bestOf;

      const team = this.g.teams[this.side], opp = this.g.teams[this.other];
      const sb = this.g.series_bans || {};
      f.s_opp_banned = sb[opp] && sb[opp].has(c) ? 1.0 : 0.0;
      f.p_pool_rank = Math.log(this.poolRank(this.g.roster[this.side][role], ci));

      const G = this.M.G;
      const mTeam = Math.max((this.M.picks[ci] || 0) / (2 * G), FLOOR);
      const mb = Math.max((this.M.bans[ci] || 0) / (2 * G), FLOOR);
      const ph = String(phase(this.step));
      const ts = this.S.teams[team];
      const os = this.S.teams[opp];
      const tpickphV = (ts && ts.tpickph[ph] && ts.tpickph[ph][ci]) || 0;
      f.team_phase = Math.log((tpickphV + 10 * mTeam) / (((ts && ts.tpickph_n) || 0) + 10));
      const h2hP = (ts && ts.h2hpick[opp] && ts.h2hpick[opp][ci]) || 0;
      const h2hPn = (ts && ts.h2hpick_n[opp]) || 0;
      f.h2h_pick = Math.log((h2hP + 3 * mTeam) / (h2hPn + 3));
      const oppBan = (os && os.tban[ci]) ? os.tban[ci][0] : 0;
      f.opp_bans_it = Math.log((oppBan + 4 * mb) / ((os ? os.tn[0] : 0) + 4));

      const cs = this.S.c;
      const cpv = cs.cp[ci];
      const ncp = cpv ? cpv[0] : 0, nbl = cpv ? cpv[1] : 0;
      const ratio = (ncp + 1) / (ncp + nbl + 2);
      f.enemy_role_revealed = revealed ? 1.0 : 0.0;
      f.cp_fit = revealed ? Math.log(ratio) : Math.log(1 - ratio);

      const scv = cs.scal[ci];
      f.scaling = (scv ? scv[0] : 0) / ((scv ? scv[1] : 0) + 20);
      const tl = ts ? ts.tlen : [0, 0];
      f.team_len = tl[0] / (tl[1] + 5);
      f.style_match = f.scaling * f.team_len;
      f.duo_bot = duoB; f.duo_upper = duoU;

      let pot = 0.0;
      if (BOT_PAIR[role] && !this.rolesTaken[this.side].has(BOT_PAIR[role])) {
        const targetRi = ROLE_IDX[BOT_PAIR[role]];
        const plist = this.E.corList[ci * 5 + ri];
        if (plist) {
          let best = -Infinity;
          for (let i = 0; i < plist.length; i++) {
            const [ai, rai] = plist[i];
            if (rai === targetRi && !this.unavailIdx.has(ai)) {
              const v = this.roleLift(ci, ri, ai, rai);
              if (v > best) best = v;
            }
          }
          if (best > -Infinity) pot = best;
        }
      }
      f.duo_potential = pot;

      const { role: orole, rp: orp } = this.bestRole(ci, this.other);
      if (orole) {
        const opf = this.playerFeats(this.other, orole, ci);
        f.deny_want = opf.share_avail + Math.log(orp);
        f.deny_team = opf.tshare_recent;
      } else {
        f.deny_want = LOG_FLOOR * 2;
        f.deny_team = LOG_FLOOR * 2;
      }

      f.p_pool_eff = Math.log(this.poolEff(this.g.roster[this.side][role]));
      f.cp_star = f.enemy_role_revealed * f.p_pool_eff;
      f.comp_coh = this.coh(ci, this.side);
      f.enemy_coh = this.coh(ci, this.other);
      Object.assign(f, this.seqFeats(c, ci, 0));
      Object.assign(f, this.roleSeq(this.side, role));
      Object.assign(f, this.perspective(ci, this.other, "op"));

      const nb = this.nOppBeforeNext();
      f.n_opp_before = nb;
      f.contest = nb * Math.exp(Math.min(f.deny_want, 0.0));

      const { mass, mix, use, probs } = this.flexMix(ci, this.side, role, pf.share_avail);
      const ords = this.roleOrd(this.side);
      f.role_fit_sum = Math.log(mass);
      f.mix_share = Math.log(mix);
      let rsSum = 0;
      for (let i = 0; i < use.length; i++) {
        const r = use[i];
        rsSum += probs[ROLE_IDX[r]] * ords[r];
      }
      f.mix_rs = Math.log(rsSum / mass + 1e-9);
      f.flex_open = 1.0 - probs[ri] / mass;

      const ss = this.seriesState(this.side);
      Object.assign(f, ss);
      const prev = (this.g.prev_order && this.g.prev_order[team]) || [];
      const k = Object.keys(this.picks[this.side]).length;
      f.prev_order_match = k < prev.length && prev[k] === role ? 1.0 : 0.0;
      f.lost_x_order = ss.lost_prev * f.prev_order_match;
      const [pl, plt, paf] = this.poolLeft(this.g.roster[this.side][role]);
      f.p_left = pl; f.p_lost_top = plt; f.p_avail_frac = paf;
      return { role, f };
    }

    banFeatures(c) {
      const ci = this.E.c2i.get(c);
      const f = Object.assign({}, this.metaFeats(ci), this.homeFeats(ci));
      const { role, rp } = this.bestRole(ci, this.other);
      f.o_open = role ? Math.log(rp) : LOG_0005;
      if (role) {
        const pf = this.playerFeats(this.other, role, ci);
        f.o_exp = pf.exp; f.o_share = pf.share; f.o_share_recent = pf.share_recent;
        f.o_share_avail = pf.share_avail; f.o_perf = pf.perf; f.o_tshare = pf.tshare;
        f.o_tshare_recent = pf.tshare_recent; f.o_share_career = pf.share_career;
        f.o_exp_career = pf.exp_career;
      } else {
        f.o_exp = 0.0; f.o_share = LOG_FLOOR; f.o_share_recent = LOG_FLOOR;
        f.o_share_avail = LOG_FLOOR; f.o_perf = 0.0; f.o_tshare = LOG_FLOOR;
        f.o_tshare_recent = LOG_FLOOR; f.o_share_career = LOG_FLOOR; f.o_exp_career = 0.0;
      }

      const team = this.g.teams[this.side], opp = this.g.teams[this.other];
      const ts = this.S.teams[team];
      const os = this.S.teams[opp];
      const G = this.M.G;
      const mb = Math.max((this.M.bans[ci] || 0) / (2 * G), FLOOR);
      const tb = ts && ts.tban[ci];
      const tn = ts ? ts.tn : [0, 0, 0];
      f.team_bshare_recent = Math.log(((tb ? tb[0] : 0) + 4 * mb) / (tn[0] + 4));
      f.team_bshare = Math.log(((tb ? tb[1] : 0) + 10 * mb) / (tn[1] + 10));

      const ph = String(phase(this.step));
      const tbph = ts && ts.tbanph[ph] && ts.tbanph[ph][ci];
      const tbphN = ts ? ts.tbanph_n : [0, 0];
      f.team_bphase = Math.log(((tbph ? tbph[0] : 0) + 4 * mb) / (tbphN[0] + 4));
      f.team_bphase_mid = Math.log(((tbph ? tbph[1] : 0) + 10 * mb) / (tbphN[1] + 10));

      let thr = 0, tco = 0;
      const sidePairs = this.pickPairs[this.side];
      for (let i = 0; i < sidePairs.length; i++) {
        const [ai, ar, ari] = sidePairs[i];
        if (role === null || role === ar) {
          thr += this.matchup(ci, ai)[0];
          tco += this.coLift(this.E.munMat, ci, ai, ari);
        }
      }
      f.threat = thr; f.threat_co = tco;

      let osyn = 0, od = 0;
      const othPairs = this.pickPairs[this.other];
      const ri = role ? ROLE_IDX[role] : -1;
      for (let i = 0; i < othPairs.length; i++) {
        const [ai, ra, rai] = othPairs[i];
        osyn += this.coLift(this.E.coMat, ci, ai, null);
        if (role && (BOT_PAIR[role] === ra || (UPPER.has(role) && UPPER.has(ra)))) {
          od += this.roleLift(ci, ri, ai, rai);
        }
      }
      f.o_syn_co = osyn;
      f.o_duo = od;

      const sb = this.g.series_bans || {};
      f.s_self_ban = sb[team] && sb[team].has(c) ? 1.0 : 0.0;
      f.s_opp_ban = sb[opp] && sb[opp].has(c) ? 1.0 : 0.0;
      f.o_pool_rank = role ? Math.log(this.poolRank(this.g.roster[this.other][role], ci)) : LOG_60;

      const h2hB = (ts && ts.h2hban[opp] && ts.h2hban[opp][ci]) || 0;
      const h2hBn = (ts && ts.h2hban_n[opp]) || 0;
      f.h2h_ban = Math.log((h2hB + 3 * mb) / (h2hBn + 3));
      const oppBan = (os && os.tban[ci]) ? os.tban[ci][0] : 0;
      f.o_bans_it = Math.log((oppBan + 4 * mb) / ((os ? os.tn[0] : 0) + 4));

      f.o_comp_coh = this.coh(ci, this.other);
      f.my_comp_threat = this.coh(ci, this.side);

      const tops = this.topMeta();
      f.is_top_meta = tops.length > 0 && tops[0] === ci ? 1.0 : 0.0;
      let pMeta = 0;
      for (let i = 0; i < tops.length; i++) {
        const mi = tops[i];
        if (mi !== ci) pMeta += this.coLift(this.E.munMat, ci, mi, ROLE_IDX[this.mainRole(mi)]);
      }
      f.protect_meta = pMeta;
      const tTops = this.teamTop(this.side);
      let pOwn = 0;
      for (let i = 0; i < tTops.length; i++) {
        const mi = tTops[i];
        if (mi !== ci) pOwn += this.coLift(this.E.munMat, ci, mi, ROLE_IDX[this.mainRole(mi)]);
      }
      f.protect_own = pOwn;

      if (role) {
        const tbr = (ts && ts.tbanrole[ri]) || 0;
        const tbrN = (ts && ts.tbanrole_n) || 0;
        f.team_lane_ban = Math.log((tbr + 10 * 0.2) / (tbrN + 10));
        const op = this.g.roster[this.other][role];
        const eff = this.poolEff(op);
        f.o_pool_eff = Math.log(eff);
        f.o_pool_conc = f.o_share_avail - f.o_pool_eff;
        let stk = 0;
        for (let i = 0; i < this.banPairs.length; i++) {
          const [bs, bi] = this.banPairs[i];
          if (bs === this.side) {
            const { role: br } = this.bestRole(bi, this.other);
            if (br === role) stk++;
          }
        }
        f.target_stack = stk;
      } else {
        f.team_lane_ban = LOG_02;
        f.o_pool_eff = 0.0;
        f.o_pool_conc = LOG_FLOOR;
        f.target_stack = 0.0;
      }

      Object.assign(f, this.seqFeats(c, ci, 1));
      if (role && this.rolesTaken[this.other].size < 5) {
        const rs = this.roleSeq(this.other, role);
        f.o_rs_mix = rs.rs_mix;
        f.o_rs_team = rs.rs_team;
      } else {
        f.o_rs_mix = LOG_001;
        f.o_rs_team = LOG_001;
      }
      Object.assign(f, this.perspective(ci, this.side, "s"));

      if (role) {
        const { mass, mix } = this.flexMix(ci, this.other, role, f.o_share_avail);
        f.o_role_fit_sum = Math.log(mass);
        f.o_mix_share = Math.log(mix);
      } else {
        f.o_role_fit_sum = LOG_0005;
        f.o_mix_share = LOG_FLOOR * 2;
      }

      const ss = this.seriesState(this.side);
      Object.assign(f, ss);
      f.lost_x_pban = ss.lost_prev * f.prev_self_ban;
      if (role) {
        const [ol, olt, oaf] = this.poolLeft(this.g.roster[this.other][role]);
        f.o_left = ol; f.o_lost_top = olt; f.o_avail_frac = oaf;
      } else {
        f.o_left = 0.0; f.o_lost_top = 0.0; f.o_avail_frac = 1.0;
      }
      return { role, f };
    }
  }

  /**
   * gzip 또는 일반 JSON 응답을 자동으로 풀어 번들을 로드한다.
   * (일부 정적 호스팅이 Content-Encoding: gzip을 붙여 자동 해제하는 경우까지 안전하게 처리)
   */
  async function loadFromUrl(url, onProgress) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`데이터를 불러오지 못했습니다 (${resp.status})`);
    let buf;
    if (onProgress && resp.body && resp.headers.get("Content-Length")) {
      const total = Number(resp.headers.get("Content-Length"));
      const reader = resp.body.getReader();
      const chunks = [];
      let got = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        got += value.byteLength;
        onProgress(got, total);
      }
      const merged = new Uint8Array(got);
      let off = 0;
      for (const ch of chunks) { merged.set(ch, off); off += ch.byteLength; }
      buf = merged;
    } else {
      buf = new Uint8Array(await resp.arrayBuffer());
    }
    let text;
    if (buf.length >= 2 && buf[0] === 0x1f && buf[1] === 0x8b) {
      if (typeof DecompressionStream === "undefined") {
        throw new Error("이 브라우저는 gzip 해제를 지원하지 않습니다. 최신 Chrome/Safari를 사용해 주세요.");
      }
      const ds = new DecompressionStream("gzip");
      const stream = new Blob([buf]).stream().pipeThrough(ds);
      text = await new Response(stream).text();
    } else {
      text = new TextDecoder("utf-8").decode(buf);
    }
    return new Engine(JSON.parse(text));
  }

  return { Engine, loadFromUrl };
});
