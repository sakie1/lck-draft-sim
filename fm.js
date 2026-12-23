"use strict";

// The draft is read only here. A changed draft lineup seeds a fresh comparison.
const openFM = (() => {
  const roles = { Top: "TOP", Jungle: "JUG", Mid: "MID", Bot: "BOT", Support: "SUP" };
  const short = id => id.split(" (")[0];
  const letters = ["A", "B"];
  let data, loading, seed, draftScroll = 0;
  let role = "Top", league = "LCK", scale = "fm", mode = "compare", solo = 0;
  let sides = [];
  const visibleTeams = () => Object.keys(data.teams).filter(t => !league || data.teams[t].league === league);
  const idAt = i => sides[i].roster[role];
  const playerAt = i => data.players.find(p => p.role === role && p.id === idAt(i));
  const pickTeam = team => ({ team, roster: { ...data.teams[team].roster } });
  const color = i => i ? "var(--opp)" : "var(--me)";
  const score = (p, j) => !p || p.missing?.includes(j) ? "—" : p[scale][j];
  const div = (cls, ...kids) => el("div", { class: cls }, ...kids);

  function sync(team, position) {
    const first = S.first === "me" ? [S.me, S.opp] : [S.opp, S.me];
    const pair = S.game ? [S.game.blue, S.game.red] : first;
    const lineup = pair.map((t, i) => {
      if (!data.teams[t]) t = i ? "T1" : "Gen.G";
      return { team: t, roster: { ...data.teams[t].roster, ...S.rosters[t] } };
    });
    const key = JSON.stringify(lineup);
    if (team || key !== seed) {
      seed = key;
      sides = lineup;
      const [a, b] = sides.map(s => data.teams[s.team].league);
      league = a === b ? a : "";
      mode = team ? "solo" : "compare";
      solo = Number(team === sides[1].team);
      if (position) role = position;
    }
  }

  function showStrength() {
    const info = data.international;
    const years = Object.entries(info.year_weights).map(([y,w]) => y + "년 ×" + w);
    $("fmInternational").textContent = "월즈(플레이인 포함), MSI, 퍼스트 스탠드, EWC, 데마시아컵 글로벌 인비테이셔널 등 " +
      info.games + "세트 · " + years.join(" · ") + " · LLA 상대 " + info.auxiliary.LLA.games + "세트 포함";
    for (const [league, r] of Object.entries(data.league_weights)) {
      const cells = [league, r.games, r.wins + "–" + r.losses, r.wr.toFixed(2) + "%",
        r.elo.toFixed(2), (r.weight > 0 ? "+" : "") + r.weight.toFixed(3)];
      $("fmStrength").append(el("tr", {}, ...cells.map((text, i) =>
        i ? el("td", { text }) : el("th", { scope: "row", text }))));
    }
    $("fmAdjustment").textContent = "표의 보정값은 리그 평균 팀을 상대할 때의 예시입니다. 개인 지표의 보정값은 " +
      "(해당 지표의 평균 상대 Elo − " + info.reference_elo + ") ÷ " + info.elo_per_z.toFixed(2) +
      "입니다. 기준은 2026년 전체 경기의 평균 상대 Elo입니다.";
  }

  function bind() {
    showStrength();
    const leagues = new Set(Object.values(data.teams).map(t => t.league));
    for (const lg of new Set(["LCK", "LPL", "LEC", "LCS", "LCP", "CBLOL", ...leagues])) {
      if (leagues.has(lg)) $("fmLeague").add(new Option(lg, lg));
    }
    $("fmLeague").add(new Option("전체", ""));
    $("fmLeague").onchange = e => {
      league = e.target.value;
      const teams = visibleTeams();
      for (const i of [0, 1]) {
        if (!teams.includes(sides[i].team)) {
          sides[i] = pickTeam(teams.find(t => t !== sides[1-i].team) || teams[0]);
        }
      }
      render();
    };
    for (const [key, text] of Object.entries(roles)) {
      $("fmRoles").append(el("button", { "data-v": key, text, title: ROLE_KO[key] }));
    }
    segInit("fmRoles", null, v => { role = v; $("fmAllRoles").checked = false; render(); });
    segInit("fmScale", null, v => { scale = v; render(); });
    segInit("fmMode", null, v => { mode = v; render(); });
    $("fmSearch").oninput = ranking;
    $("fmAllRoles").onchange = render;
    $("fmCoverage").textContent = data.year + "년 " + leagues.size + "개 리그와 국제 대회 등 " +
      data.games.toLocaleString("ko-KR") + "세트에서 같은 포지션으로 " + data.minimum +
      "세트 이상 출전한 " + data.players.length + "개 선수·포지션 기록을 비교합니다.";
  }

  async function open(team, position) {
    if (!$("draftView").hidden) draftScroll = window.scrollY;
    $("draftView").hidden = true;
    $("fmView").hidden = false;
    $("newSeries").hidden = true;
    segSet("views", "fm");
    window.scrollTo(0, 0);
    if (!data) {
      $("fmStatus").textContent = "선수 기록을 불러오는 중…";
      try {
        loading ??= fetch("./players_fm.json").then(r => {
          if (!r.ok) throw new Error("HTTP " + r.status);
          return r.json();
        });
        const result = await loading;
        if (!data) { data = result; bind(); }
      } catch (err) {
        loading = null;
        $("fmStatus").replaceChildren("선수 기록을 불러오지 못했습니다. ",
          el("button", { text: "다시 시도", onclick: () => open(team, position) }));
        return;
      }
    }
    sync(team, position);
    $("fmStatus").hidden = true;
    $("fmContent").hidden = false;
    render();
  }

  segInit("views", null, view => {
    if (view === "fm") return open();
    if ($("fmView").hidden) return;
    $("draftView").hidden = false;
    $("newSeries").hidden = !S.game;
    $("fmView").hidden = true;
    window.scrollTo(0, draftScroll);
  });

  function selector(i) {
    const side = sides[i], label = letters[i];
    const team = el("select", { id: "fmTeam" + label, "aria-label": "팀 " + label });
    for (const t of visibleTeams().sort((a,b) => a.localeCompare(b))) {
      team.add(new Option((league ? "" : data.teams[t].league + " · ") + t, t));
    }
    team.value = side.team;
    team.onchange = () => { sides[i] = pickTeam(team.value); solo = i; render(); };
    const player = el("select", { id: "fmPlayer" + label, "aria-label": "선수 " + label });
    const last = data.teams[side.team].roster[role];
    const ids = new Set([last, ...data.players.filter(p => p.team === side.team && p.role === role).map(p => p.id), idAt(i)]);
    for (const id of ids) {
      const rated = data.players.some(p => p.id === id && p.role === role);
      player.add(new Option(short(id) + (rated ? "" : " · 표본 부족"), id));
    }
    player.value = idAt(i);
    player.onchange = () => { side.roster[role] = player.value; solo = i; render(); };
    const mark = el("b", { style: "color:" + color(i), text: label });
    return div("fm-selector", mark, team, player);
  }

  function profile(i) {
    const p = playerAt(i), team = sides[i].team;
    const box = div("fm-person fm-" + letters[i]);
    box.append(div("sub", data.teams[team].league + " · " + team + " · " + roles[role]));
    const name = el("strong", { text: short(idAt(i)) });
    if (!p) {
      box.append(name, div("sub", "표본 부족 · 이 포지션에서 " + data.minimum + "세트 미만 출전"));
      return box;
    }
    const raw = p.raw;
    const gd = raw.gd == null ? "—" : (raw.gd > 0 ? "+" : "") + raw.gd;
    const facts = [
      role === "Support" ? ["분당 시야", raw.vision] : ["보정 GD15", gd],
      ["챔피언", raw.pool + "종"],
      role === "Support" ? ["데스당 도움", raw.ad ?? "—"] :
        role === "Jungle" ? ["분당 시야", raw.vision] : ["피해 비중", raw.damage + "%"]
    ];
    box.append(div("fm-heading", name, div("fm-total", scale === "fm" ? "CA " + p.ca : "OVR " + p.ovr)),
      div("sub", p.games + "세트 · 승률 " + p.wr + "% · ", el("span", { text: "팀 Elo " + data.teams[team].elo })),
      div("fm-traits", ...p.traits.map(text => el("span", { text }))),
      div("fm-facts", ...facts.map(([k,v]) => div("", div("sub", k), el("b", { text: v })))),
      div("fm-signatures", ...p.top3.map(([ko,n,wr]) =>
        div("", el("b", { text: ko }), el("span", { class: "sub", text: n + "세트 · " + wr + "%" })))));
    return box;
  }

  function radar(indices) {
    const svg = (tag, attrs, text = "") => {
      const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
      node.textContent = text;
      return node;
    };
    const [min, max] = scale === "fm" ? [1,20] : [60,98];
    const axes = data.schema[role];
    const root = svg("svg", { viewBox: "-172 -133 344 266", role: "img", "aria-label": ROLE_KO[role] + " 6개 영역 비교" });
    function point(j, radius) {
      const angle = j * Math.PI / 3;
      return [Math.sin(angle) * radius, -Math.cos(angle) * radius];
    }
    const points = radius => axes.map((_, j) => point(j, radius(j)).join(",")).join(" ");
    for (const r of [22,44,66,88]) {
      root.append(svg("polygon", { points: points(() => r), fill: "none", stroke: "var(--grid)" }));
    }
    axes.forEach(([label], j) => {
      const [x2,y2] = point(j, 88);
      root.append(svg("line", { x2, y2, stroke: "var(--grid)" }));
      const [x,y] = point(j, j % 3 ? 107 : 113);
      root.append(svg("text", { x: j % 3 ? Math.sign(x)*119 : 0, y: y+5, "text-anchor": "middle",
        fill: "var(--ink)", "font-size": 13 }, label));
    });
    for (const i of indices) {
      const p = playerAt(i);
      if (!p) continue;
      const radius = j => 88 * (p[scale][j] - min) / (max - min);
      root.append(svg("polygon", { points: points(radius), stroke: color(i), "stroke-width": 2,
        fill: color(i), "fill-opacity": .14, "stroke-dasharray": i && indices.length > 1 ? "5 3" : "none" }));
      axes.forEach((_, j) => {
        const [cx,cy] = point(j, radius(j));
        root.append(svg("circle", { cx, cy, r: 3, fill: color(i) }));
      });
    }
    return div("fm-radar", root);
  }

  function sheet(indices) {
    function value(i, j) {
      const v = score(playerAt(i), j);
      const width = v === "—" ? 0 : scale === "fm" ? v * 5 : 100 * (v - 60) / 38;
      return el("span", { class: "fm-value fm-" + letters[i], style: "--width:" + width + "%", text: v });
    }
    const row = (title, j) => div("fm-row", indices.length === 2 ? value(0,j) : null,
      el("span", { text: title }), value(indices.at(-1),j));
    return div("fm-grid", ...data.schema[role].map(([title, attrs, weight], axis) => {
      const head = row(title, axis);
      head.title = "종합 점수 가중치 " + weight + "%";
      return div("card fm-axis", head, ...attrs.map((attr, k) => row(attr, 6 + axis*3 + k)));
    }));
  }

  function selectPlayer(p, i, single) {
    role = p.role;
    sides[i] = pickTeam(p.team);
    sides[i].roster[role] = p.id;
    mode = single ? "solo" : "compare";
    solo = i;
    render();
    window.scrollTo(0, 0);
  }

  function ranking() {
    const query = $("fmSearch").value.trim().toLowerCase();
    const all = $("fmAllRoles").checked;
    const list = data.players.filter(p => (all || p.role === role) && (!league || data.teams[p.team].league === league));
    const primary = scale === "fm" ? "ca" : "ovr";
    list.sort((a,b) => b[primary] - a[primary] || b.ca - a.ca || b.ovr - a.ovr || b.games - a.games || a.id.localeCompare(b.id));
    const rows = [];
    let rank = 0;
    list.forEach((p, j) => {
      if (!j || list[j-1][primary] !== p[primary]) rank = j+1;
      if (!(p.id + " " + p.team).toLowerCase().includes(query)) return;
      const name = short(p.id);
      const cell = (...items) => el("td", {}, ...items);
      rows.push(el("tr", {}, cell(String(rank)),
        cell(el("button", { class: "fm-link", text: name, onclick: () => selectPlayer(p,0,true) }),
          div("sub", roles[p.role] + " · " + data.teams[p.team].league + " · " + p.team)),
        el("td", { class: "d-only", text: p.games }),
        ...["ca", "ovr"].map(k => el("td", { class: k === primary ? "fm-sort" : "", text: p[k] })),
        cell(...letters.map((letter,i) => el("button", { class: "fm-add fm-"+letter, text: letter,
          "aria-label": name + " 선수 " + letter + "에 배치", onclick: () => selectPlayer(p,i,false) })))));
    });
    $("fmRankTitle").textContent = (all ? "전체 포지션" : roles[role]) + " · " + primary.toUpperCase() +
      " 순위 · " + rows.length + "명";
    $("fmRows").replaceChildren(...rows);
    $("fmEmpty").hidden = !!rows.length;
  }

  function render() {
    $("fmLeague").value = league;
    const rank = mode === "rank";
    segSet("fmRoles", rank && $("fmAllRoles").checked ? "" : role);
    segSet("fmMode", mode);
    segSet("fmScale", scale);
    $("fmRank").hidden = !rank;
    $("fmProfile").hidden = rank;
    $("fmTeams").replaceChildren(selector(0), selector(1));
    $("fmSamples").hidden = rank;
    if (rank) return ranking();
    const indices = mode === "solo" ? [solo] : [0,1];
    const panel = $("fmProfile");
    panel.classList.toggle("fm-solo", mode === "solo");
    const hero = div("card fm-hero", profile(indices[0]), radar(indices), mode === "solo" ? null : profile(1));
    const legend = div("fm-legend", ...indices.map(i => el("b", {
      class: "fm-" + letters[i], text: letters[i] + " · " + short(idAt(i)) })));
    if (mode === "solo") {
      const toggle = div("seg", ...letters.map((text,i) => el("button", {
        text: text + " 시트", "aria-pressed": String(solo === i), onclick: () => { solo = i; render(); } })));
      legend.append(toggle);
    }
    $("fmSamples").replaceChildren(...indices.map(playerAt).filter(Boolean).map(p => {
      const r = p.raw;
      return div("", short(p.id) + " · 15분 골드 " + r.lane + "세트 · 15분 킬·데스 " + r.early +
        "세트 · 와드 설치·제거 " + r.wards + "세트 · 통산 국제전·PO " + r.big + "세트 · 평균 상대 Elo " + r.opp);
    }));
    panel.replaceChildren(...(mode === "solo" ? [legend, hero] : [hero, legend]), sheet(indices));
  }

  return open;
})();
