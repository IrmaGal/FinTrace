(() => {
    "use strict";

    const main = document.querySelector("main");
    const patterns = document.getElementById("ftlab");

    if (!main || !patterns) return;

    const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[c]);

    const pct = n => (100 * n).toFixed(1).replace(".", ",") + "%";

    const methods = {
        score: [
            "Score-only",
            "Rangiranje prema individualnom skoru. Veze ne utiču na odabir."
        ],
        leiden: [
            "Leiden",
            "Otkrivanje zajednica prema vezama i rangiranje zajednica prema skoru njihovih članova."
        ],
        fintrace: [
            "FinTrace F3",
            "Proširivanje od početnih transakcija s visokim skorom prema povezanim čvorovima. Rangirane grupe popunjavaju budžet."
        ]
    };

    const sim = {
        method: "score",
        budget: 12,
        signal: 4,
        seed: 42,
        data: null,
        loading: false,
        error: "",
        request: 0,
        showTargets: true,
        node: null,
        shown: null,
        timer: null
    };

    // Navigacija laboratorija

    const tabs = document.createElement("div");
    tabs.id = "ft-lab-switcher";
    tabs.hidden = true;
    tabs.innerHTML = `
        <button data-lab-topic="patterns">Prepoznavanje obrazaca</button>
        <button data-lab-topic="network">Otkrivanje mreža</button>
    `;

    main.insertBefore(tabs, patterns);

    const root = document.createElement("section");
    root.id = "ft-network-lab";
    root.hidden = true;
    main.appendChild(root);

    function stopAnimation() {
        if (sim.timer !== null) clearInterval(sim.timer);
        sim.timer = null;
        sim.shown = null;
    }

    const previousNavigate = navigate;

    navigate = function (page) {
        stopAnimation();
        root.hidden = true;
        document.body.classList.remove("ft-network-active");

        if (page === "lab-network") {
            state.page = "lab";
            document.body.classList.add("ft-lab-active", "ft-network-active");
            patterns.hidden = true;
            root.hidden = false;
            tabs.hidden = false;

            document.getElementById("ft-history-pages").hidden = true;
            document.getElementById("ft-history-nav").classList.remove("active");
            document.getElementById("ft-lab-nav").classList.add("active");

            updateTabs(true);

            if (!sim.data && !sim.loading) load();
            else render();

            window.scrollTo(0, 0);
            return;
        }

        previousNavigate(page);
        tabs.hidden = page !== "lab";
        updateTabs(false);
    };

    function updateTabs(network) {
        tabs.querySelectorAll("button").forEach(b => {
            const active = b.dataset.labTopic === (network ? "network" : "patterns");
            b.classList.toggle("active", active);
            b.setAttribute("aria-pressed", String(active));
        });
    }

    tabs.addEventListener("click", e => {
        const b = e.target.closest("[data-lab-topic]");

        if (b) {
            navigate(b.dataset.labTopic === "network" ? "lab-network" : "lab");
        }
    });

    // Komunikacija s backendom

    async function load() {
        const id = ++sim.request;

        stopAnimation();
        sim.loading = true;
        sim.error = "";
        sim.node = null;
        sim.data = null;
        render();

        try {
            const data = await api("/api/lab/network", {
                seed: sim.seed,
                budget: sim.budget,
                signal: sim.signal
            });

            if (id === sim.request) sim.data = data;
        } catch (e) {
            if (id === sim.request) sim.error = e.message;
        } finally {
            if (id === sim.request) {
                sim.loading = false;
                render();
            }
        }
    }

    function choices(items, action, current) {
        return `
            <div class="ftlab-choices">
                ${items.map(([v, label]) => `
                    <button class="ftlab-choice ${String(v) === String(current) ? "active" : ""}"
                        data-action="${action}"
                        data-value="${v}"
                        aria-pressed="${String(v) === String(current)}">
                        ${esc(label)}
                    </button>
                `).join("")}
            </div>
        `;
    }

    // Vizualizacija mreže

    function graph() {
        const d = sim.data;

        if (!d) return "";

        const result = d.methods[sim.method];
        const ids = new Set(
            result.selected.slice(
                0,
                sim.shown === null ? result.selected.length : sim.shown
            )
        );

        const byId = new Map(d.nodes.map(n => [n.id, n]));

        const lines = d.edges.map(edge => {
            const a = byId.get(edge.source);
            const b = byId.get(edge.target);
            const dx = b.x - a.x;
            const dy = b.y - a.y;
            const len = Math.hypot(dx, dy) || 1;
            const active = ids.has(a.id) && ids.has(b.id);
            const direct = edge.kind === "tt";

            return `
                <line
                    x1="${a.x + 13 * dx / len}"
                    y1="${a.y + 13 * dy / len}"
                    x2="${b.x - 18 * dx / len}"
                    y2="${b.y - 18 * dy / len}"
                    class="ftnet-edge ${active ? "chosen" : ""} ${direct ? "" : "address"}"
                    ${direct ? 'marker-end="url(#ftnet-arrow)"' : ""}>
                    <title>${direct ? "Direktna veza" : "Zajednička adresa (simulacija)"}</title>
                </line>
            `;
        }).join("");

        const circles = d.nodes.map(n => `
            <g data-node="${n.id}" tabindex="0" role="button" aria-label="${esc(n.label)}">
                ${sim.showTargets && n.target ? `
                    <circle cx="${n.x}" cy="${n.y}" r="18" class="ftnet-target"/>
                ` : ""}
                <circle cx="${n.x}" cy="${n.y}" r="13"
                    class="ftnet-circle ${ids.has(n.id) ? "chosen" : ""} ${sim.node === n.id ? "focus" : ""}"/>
                <text x="${n.x}" y="${n.y + 3}" class="${ids.has(n.id) ? "chosen" : ""}">
                    ${esc(n.label)}
                </text>
                <title>${esc(n.label)} | Simulirani skor: ${n.score.toFixed(3)}</title>
            </g>
        `).join("");

        return `
            <svg viewBox="0 0 850 420" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <marker id="ftnet-arrow" orient="auto" markerWidth="6"
                        markerHeight="6" refX="5" refY="3">
                        <path d="M0 0L6 3L0 6Z" fill="#91afa3"/>
                    </marker>
                </defs>
                ${lines}
                ${circles}
            </svg>
        `;
    }

    function details() {
        if (sim.node === null || !sim.data) {
            return `
                <span class="ftlab-muted">
                    Odaberi transakciju za prikaz skora i statusa odabira.
                </span>
            `;
        }

        const n = sim.data.nodes.find(n => n.id === sim.node);

        if (!n) return "";

        const entry = sim.data.methods[sim.method].entries.find(e => e.id === n.id);

        let extra = "";

        if (sim.method === "leiden") {
            extra = ` · Zajednica ${n.community + 1}`;
        }

        if (sim.method === "fintrace" && entry) {
            extra = entry.source === "fill"
                ? " · Dopuna budžeta"
                : ` · Udaljenost od početnog čvora: ${entry.hop}`;
        }

        return `
            <strong>${esc(n.label)}</strong>
            · Skor ${n.score.toFixed(3)}
            · ${entry ? "Rang " + entry.rank : "Nije odabrana"}
            ${extra}
            ${sim.showTargets && n.target ? " · Član referentne mreže" : ""}
        `;
    }

    // Poređenje metoda

    function results() {
        if (!sim.data) {
            return `<p class="ftlab-muted">Rezultati će biti prikazani nakon analize.</p>`;
        }

        const d = sim.data;
        const r = d.methods[sim.method];

        return `
            <h2>${esc(methods[sim.method][0])}</h2>
            <p>${esc(methods[sim.method][1])}</p>

            <div class="ftnet-stat">
                <div>
                    <small>Odabrano</small>
                    <strong>${r.selected.length}</strong>
                </div>
                <div>
                    <small>Članovi mreža</small>
                    <strong>${r.hits}/${d.target_count}</strong>
                </div>
            </div>

            <h3>Poređenje metoda</h3>

            <div class="ftnet-table">
                <div class="ftnet-table-head">
                    <span>Metoda</span>
                    <span>Članovi</span>
                    <span>Pokrivenost</span>
                </div>
                ${Object.entries(methods).map(([id, [name]]) => {
                    const x = d.methods[id];

                    return `
                        <div class="${id === sim.method ? "active" : ""}">
                            <span>${esc(name)}</span>
                            <strong>${x.hits}/${d.target_count}</strong>
                            <span>${pct(x.recall)}</span>
                        </div>
                    `;
                }).join("")}
            </div>

            <div class="ftlab-insight">
                <strong>Pokrivenost veza: ${pct(r.edge_recall)}</strong>
                <p>Udio originalnih veza referentnih mreža čija su oba kraja odabrana.</p>
            </div>

            <p class="ftlab-note">
                Simulirani skorovi, konstantni embeddingi.
                Rezultati opisuju konkretan sintetički primjer.
            </p>
        `;
    }

    // Glavni prikaz

    function render() {
        if (root.hidden) return;

        root.innerHTML = `
            <header class="ftlab-header">
                <div>
                    <h1>Otkrivanje mreža</h1>
                    <p>Poređenje metoda odabira pod ograničenim budžetom</p>
                </div>
                <button class="ftlab-small" data-help="ftnet-info">
                    ? O eksperimentu
                </button>
            </header>

            <section class="ftlab-workspace">
                <div class="ftlab-controls">
                    <div class="ftlab-control">
                        <label>Metoda</label>
                        ${choices(
                            Object.entries(methods).map(([k, v]) => [k, v[0]]),
                            "method",
                            sim.method
                        )}
                    </div>

                    <div class="ftlab-control">
                        <label>Budžet pregleda</label>
                        ${choices([
                            [6, "6"],
                            [12, "12"],
                            [18, "18"]
                        ], "budget", sim.budget)}
                    </div>

                    <div class="ftlab-control">
                        <label>
                            Pojačani signal po mreži
                            <button class="ftlab-help" data-help="ftnet-signal">?</button>
                        </label>
                        ${choices([
                            [2, "2/6"],
                            [4, "4/6"],
                            [6, "6/6"]
                        ], "signal", sim.signal)}
                    </div>

                    <button class="ftlab-small" data-action="new">
                        ↻ Novi primjer
                    </button>
                </div>

                ${sim.error ? `
                    <div class="ftlab-error">
                        ${esc(sim.error)}
                        <button class="ftlab-small" data-action="retry">
                            Pokušaj ponovo
                        </button>
                    </div>
                ` : ""}

                <div class="ftlab-workspace-grid">
                    <div class="ftlab-visual">
                        <div class="ftlab-graph-header">
                            <strong>
                                Sintetička mreža
                                ${sim.data ? "· " + sim.data.nodes.length + " transakcija" : ""}
                            </strong>
                            <button class="ftlab-small" data-action="animate"
                                ${!sim.data || sim.loading ? "disabled" : ""}>
                                ${sim.timer !== null
                                    ? "Zaustavi prikaz"
                                    : "▷ Redoslijed odabira"}
                            </button>
                        </div>

                        <div class="ftlab-graph ftnet-graph" id="ftnet-svg">
                            ${sim.loading
                                ? '<span class="ftlab-loading">Obrada mreže...</span>'
                                : graph()}
                        </div>

                        <div class="ftnet-legend">
                            <span><i class="ftlab-dot"></i> Odabrano</span>
                            <span><i class="ftlab-dot extra"></i> Ostalo</span>
                            <label>
                                <input type="checkbox" data-targets
                                    ${sim.showTargets ? "checked" : ""}>
                                Referentne mreže
                            </label>
                            <span class="ftnet-dashed">Zajednička adresa</span>
                        </div>

                        <div id="ftnet-details">${details()}</div>
                    </div>

                    <aside class="ftlab-explanation">
                        <div class="ftlab-reading">
                            ${sim.loading
                                ? '<p class="ftlab-muted">Obrada metoda...</p>'
                                : results()}
                        </div>
                    </aside>
                </div>
            </section>

            <p class="ftlab-note ftnet-footer">
                Referentne mreže su poznate samo za evaluaciju.
                Algoritmi ih ne koriste pri odabiru.
            </p>
        `;
    }

    // Animacija konačnog redoslijeda odabira

    function animate() {
        if (!sim.data) return;

        if (sim.timer !== null) {
            stopAnimation();
            render();
            return;
        }

        sim.shown = 0;

        sim.timer = setInterval(() => {
            sim.shown++;

            if (sim.shown >= sim.data.methods[sim.method].selected.length) {
                stopAnimation();
                render();
            } else {
                document.getElementById("ftnet-svg").innerHTML = graph();
            }
        }, 320);

        render();
    }

    // Interakcije

    root.addEventListener("click", e => {
        const n = e.target.closest("[data-node]");

        if (n) {
            sim.node = Number(n.dataset.node);
            document.getElementById("ftnet-svg").innerHTML = graph();
            document.getElementById("ftnet-details").innerHTML = details();
            return;
        }

        const b = e.target.closest("[data-action]");

        if (!b) return;

        const action = b.dataset.action;
        const value = b.dataset.value;

        if (action === "animate") return animate();

        if (action === "method") {
            stopAnimation();
            sim.method = value;
            render();
            return;
        }

        if (action === "budget") {
            sim.budget = Number(value);
        } else if (action === "signal") {
            sim.signal = Number(value);
        } else if (action === "new") {
            sim.seed = Math.floor(Math.random() * 1e9);
        } else if (action !== "retry") {
            return;
        }

        load();
    });

    root.addEventListener("change", e => {
        if (e.target.matches("[data-targets]")) {
            sim.showTargets = e.target.checked;
            render();
        }
    });

    root.addEventListener("keydown", e => {
        const n = e.target.closest("[data-node]");

        if (n && (e.key === "Enter" || e.key === " ")) {
            e.preventDefault();
            sim.node = Number(n.dataset.node);
            document.getElementById("ftnet-svg").innerHTML = graph();
            document.getElementById("ftnet-details").innerHTML = details();
        }
    });

    // Informativni prozori

    help["ftnet-info"] = [
        "Eksperiment 7",
        [
            [
                "Odabir",
                "Koriste se originalne metode Score-only, Leiden i zaključana konfiguracija FinTrace F3 iz sedmog eksperimenta."
            ],
            [
                "Sintetička mreža",
                "Tri umetnute strukture po šest transakcija i dvanaest pozadinskih transakcija. Direktne veze su usmjerene, veze preko zajedničke adrese su neusmjerene."
            ],
            [
                "Ograničenja",
                "Skorovi su simulirani. Embeddingi su identični, pa sličnost ne utiče na redoslijed proširivanja. Ovo nije procjena zakonitosti transakcija."
            ],
            [
                "Redoslijed",
                "Animacija prati konačnu rangiranu listu odabranih transakcija, a ne sve interne korake algoritma."
            ]
        ]
    ];

    help["ftnet-signal"] = [
        "Pojačani signal",
        [
            [
                "2/6, 4/6, 6/6",
                "Broj članova svake referentne mreže kojima generator povećava logit za 2.0."
            ],
            [
                "Poređenje",
                "Pri promjeni budžeta ili signala za isti seed struktura grafa ostaje jednaka. Promjena signala mijenja samo skorove."
            ]
        ]
    ];

    // Stilovi

    const style = document.createElement("style");

    style.textContent = `
        .ft-lab-active main > #ft-lab-switcher:not([hidden]) {
            display: flex !important;
        }
        .ft-network-active main > #ft-network-lab:not([hidden]) {
            display: block !important;
        }
        #ft-lab-switcher {
            gap: 20px;
            border-bottom: 1px solid #dce5df;
            margin-bottom: 20px;
        }
        #ft-lab-switcher button {
            background: none;
            color: #60777e;
            padding: 9px 4px 12px;
            border-bottom: 2px solid transparent;
            border-radius: 0;
            font-size: 13px;
            font-weight: 600;
        }
        #ft-lab-switcher button.active {
            color: #146d62;
            border-color: #146d62;
        }
        #ft-network-lab {
            --ft-ink: #182e38;
            --ft-muted: #60777e;
            --ft-green: #146d62;
            --ft-line: #dce5df;
            color: var(--ft-ink);
        }
        #ft-network-lab h1,
        #ft-network-lab h2,
        #ft-network-lab h3,
        #ft-network-lab p {
            margin: 0;
        }
        #ft-network-lab .ftlab-header {
            margin-bottom: 16px;
        }
        .ftnet-graph {
            height: clamp(260px, 38vh, 390px);
        }
        .ftnet-edge {
            stroke: #a7bcb3;
            stroke-width: 1.4;
        }
        .ftnet-edge.address {
            stroke-dasharray: 4 4;
        }
        .ftnet-edge.chosen {
            stroke: #13796a;
            stroke-width: 2.8;
        }
        .ftnet-circle {
            fill: #b2c3bc;
            stroke: white;
            stroke-width: 1.5;
        }
        .ftnet-circle.chosen {
            fill: #16796b;
        }
        .ftnet-circle.focus {
            stroke: #234a58;
            stroke-width: 3;
        }
        .ftnet-target {
            fill: none;
            stroke: #ae854b;
            stroke-width: 1.5;
            stroke-dasharray: 3 3;
        }
        .ftnet-graph g[data-node] {
            cursor: pointer;
        }
        .ftnet-graph text {
            text-anchor: middle;
            font-size: 9px;
            font-weight: 600;
            fill: #34554c;
            pointer-events: none;
        }
        .ftnet-graph text.chosen {
            fill: white;
        }
        .ftnet-legend {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 12px;
            font-size: 11px;
            color: #60777e;
            padding: 10px 0;
        }
        .ftnet-legend label {
            display: flex;
            align-items: center;
            gap: 4px;
        }
        .ftnet-dashed::before {
            content: "";
            display: inline-block;
            width: 16px;
            border-top: 1px dashed #91afa3;
            vertical-align: middle;
            margin-right: 5px;
        }
        #ftnet-details {
            min-height: 36px;
            padding-top: 10px;
            border-top: 1px solid #e9eeea;
            font-size: 12px;
            color: #60777e;
        }
        .ftnet-stat {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            padding: 12px 0;
            border-top: 1px solid #e9eeea;
            border-bottom: 1px solid #e9eeea;
        }
        .ftnet-stat small,
        .ftnet-stat strong {
            display: block;
        }
        .ftnet-stat small {
            color: #60777e;
            font-size: 11px;
        }
        .ftnet-stat strong {
            font-size: 24px;
            color: #146d62;
        }
        .ftnet-table > div {
            display: grid;
            grid-template-columns: 1.2fr .7fr .9fr;
            gap: 8px;
            font-size: 12px;
            padding: 8px 5px;
            border-bottom: 1px solid #e9eeea;
        }
        .ftnet-table .active {
            background: #edf5ef;
            color: #146d62;
        }
        .ftnet-table .ftnet-table-head {
            font-size: 11px;
            color: #60777e;
        }
        .ftnet-footer {
            margin-top: 12px !important;
        }
    `;

    document.head.appendChild(style);
})();