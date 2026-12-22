(() => {
    "use strict";

    const main = document.querySelector("main");
    const sidebar = document.querySelector(".sidebar");

    const patterns = {
        chain: {
            name: "Chain",
            title: "Lanac transakcija",
            description: "Sekvencijalna struktura u kojoj su transakcije povezane u usmjereni lanac.",
            insight: "Većina unutrašnjih transakcija ima jednu dolaznu i jednu odlaznu vezu."
        },
        fan_in: {
            name: "Fan-in",
            title: "Prikupljanje",
            description: "Više transakcija povezano je s jednim zajedničkim čvorom.",
            insight: "Centralna transakcija ima veliki broj dolaznih veza."
        },
        fan_out: {
            name: "Fan-out",
            title: "Raspodjela",
            description: "Veze iz jedne transakcije granaju se prema više drugih transakcija.",
            insight: "Centralna transakcija ima veliki broj odlaznih veza."
        },
        diamond: {
            name: "Diamond",
            title: "Grananje i spajanje",
            description: "Struktura koja kombinuje grananje i ponovno spajanje transakcijskih veza.",
            insight: "Graf istovremeno sadrži grananje i prikupljanje."
        }
    };

    const lessons = [
        {
            title: "Struktura mreže",
            description: "Osnovne strukture usmjerenih transakcijskih grafova."
        },
        {
            title: "Uticaj smjera veza",
            description: "Uticaj smjera veza na klasifikaciju grafova."
        },
        {
            title: "Otpornost na šum",
            description: "Analiza predikcija na grafovima s izmijenjenom strukturom."
        }
    ];

    const modelNames = {
        s1_directed: "XGBoost (S1)",
        s1_undirected: "XGBoost bez smjera (S1)",
        s3_graphsage: "GraphSAGE (S3)",
        "S1 XGBoost": "XGBoost (S1)",
        "S1 bez smjera": "XGBoost bez smjera (S1)",
        "S3 GraphSAGE": "GraphSAGE (S3)"
    };

    const modelDescriptions = {
        s1_directed: "Usmjerene karakteristike grafa",
        s1_undirected: "Neusmjerene karakteristike grafa",
        s3_graphsage: "Usmjereno susjedstvo čvorova",
        "S1 XGBoost": "Usmjerene karakteristike grafa",
        "S1 bez smjera": "Neusmjerene karakteristike grafa",
        "S3 GraphSAGE": "Usmjereno susjedstvo čvorova"
    };

    const lab = {
        lesson: 0,
        pattern: "fan_in",
        noise: 0,
        seed: 814527,
        graph: null,
        clean: null,
        pair: null,
        reveal: false,
        animate: false,
        selected: null,
        loading: false,
        error: "",
        request: 0
    };

    const escape = value => String(value ?? "").replace(/[&<>"']/g, c => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[c]);

    const percent = value => {
        if (value === null || value === undefined) return "Nije dostupno";
        return (Number(value) * 100).toFixed(1).replace(".", ",") + "%";
    };

    const patternKey = value => String(value ?? "").toLowerCase().replace(/-/g, "_").replace(/\s+/g, "_");
    const patternName = value => patterns[patternKey(value)]?.name || value;
    const newSeed = () => Math.floor(Math.random() * 900000000) + 100000000;

    // Inicijalizacija laboratorija

    const root = document.createElement("section");
    root.id = "ftlab";
    root.hidden = true;
    main.appendChild(root);

    document.querySelectorAll("#lab, #lab-page, #labPage, .lab-page").forEach(element => {
        if (element !== root) element.hidden = true;
    });

    // Navigacija

    const navigation = document.createElement("nav");
    navigation.id = "ft-navigation";
    navigation.innerHTML = `
        <button class="nav" data-page="overview" id="ft-history-nav">
            <span class="nav-icon">▤</span>
            Historijski podaci
        </button>
        <div id="ft-history-pages">
            <button class="nav" data-page="overview">Pregled</button>
            <button class="nav" data-page="transactions">Transakcije</button>
            <button class="nav" data-page="networks">Mreže</button>
            <button class="nav" data-page="comparison">Poređenje</button>
        </div>
        <button class="nav" data-page="lab" id="ft-lab-nav">
            <span class="nav-icon">◇</span>
            Laboratorij
        </button>
    `;

    const about = sidebar.querySelector(".about");

    if (about && about.parentElement === sidebar) {
        sidebar.insertBefore(navigation, about);
    } else {
        sidebar.appendChild(navigation);
    }

    sidebar.classList.add("ft-navigation-ready");

    const originalNavigate = navigate;

    navigate = function (page) {
        if (page === "lab") {
            state.page = "lab";
            document.body.classList.add("ft-lab-active");
            root.hidden = false;
            updateNavigation("lab");

            if (!lab.graph && !lab.loading) {
                loadExperiment();
            } else {
                render();
            }

            window.scrollTo(0, 0);
            return;
        }

        document.body.classList.remove("ft-lab-active");
        root.hidden = true;
        originalNavigate(page);
        updateNavigation(page);
    };

    function updateNavigation(page) {
        const isLab = page === "lab";

        document.getElementById("ft-history-pages").hidden = isLab;
        document.getElementById("ft-history-nav").classList.toggle("active", !isLab);
        document.getElementById("ft-lab-nav").classList.toggle("active", isLab);

        navigation.querySelectorAll("#ft-history-pages .nav").forEach(button => {
            button.classList.toggle("active", button.dataset.page === page);
        });
    }

    // Komunikacija s backendom

    async function generate(pattern, noise, seed) {
        return await api("/api/lab/generate", {
            pattern,
            size: 8,
            noise,
            seed
        });
    }

    async function loadExperiment() {
        const request = ++lab.request;
        lab.loading = true;
        lab.error = "";
        lab.selected = null;
        lab.animate = false;
        render();

        try {
            let graph;
            let pair = null;
            let clean = null;

            if (lab.lesson === 0) {
                graph = await generate(lab.pattern, 0, lab.seed);
            } else if (lab.lesson === 1) {
                const [fanIn, fanOut] = await Promise.all([
                    generate("fan_in", 0, lab.seed),
                    generate("fan_out", 0, lab.seed)
                ]);

                pair = {
                    fan_in: fanIn,
                    fan_out: fanOut
                };

                graph = pair[lab.pattern];
            } else {
                clean = await generate(lab.pattern, 0, lab.seed);
                graph = lab.noise === 0
                    ? clean
                    : await generate(lab.pattern, lab.noise, lab.seed);
            }

            if (request !== lab.request) return;

            lab.graph = graph;
            lab.pair = pair;
            lab.clean = clean;
        } catch (error) {
            if (request !== lab.request) return;

            lab.error = error.message;
            lab.graph = null;
        } finally {
            if (request === lab.request) {
                lab.loading = false;
                render();
            }
        }
    }

    function selectLesson(index) {
        if (index < 0 || index >= lessons.length) return;

        lab.lesson = index;
        lab.pattern = "fan_in";
        lab.noise = 0;
        lab.reveal = false;
        lab.graph = null;
        lab.pair = null;
        lab.clean = null;

        loadExperiment();
    }

    // Priprema podataka grafa

    function graphData(graph) {
        const nodes = (graph.nodes || []).map((node, index) => ({
            ...node,
            id: String(node.id ?? index),
            label: node.label || (
                String(node.id).startsWith("T")
                    ? String(node.id)
                    : "T" + (index + 1)
            ),
            index,
            x: Number(node.x),
            y: Number(node.y),
            incoming: 0,
            outgoing: 0
        }));

        const byId = new Map(nodes.map(node => [node.id, node]));

        function findNode(value) {
            if (value && typeof value === "object") value = value.id;
            return byId.get(String(value)) || nodes[Number(value)];
        }

        const edges = [];

        for (const edge of graph.edges || []) {
            const source = findNode(edge.source ?? edge.src ?? edge.from ?? edge[0]);
            const target = findNode(edge.target ?? edge.dst ?? edge.to ?? edge[1]);

            if (!source || !target) continue;

            source.outgoing++;
            target.incoming++;
            edges.push({ source, target });
        }

        return { nodes, edges };
    }

    function positionNodes(nodes) {
        const width = 700;
        const height = 340;
        const margin = 42;

        if (lab.lesson === 1 && nodes.length > 1) {
            const center = [...nodes].sort((a, b) =>
                (b.incoming + b.outgoing) - (a.incoming + a.outgoing)
            )[0];

            const outer = nodes.filter(node => node !== center);

            center.x = 165;
            center.y = height / 2;

            outer.forEach((node, index) => {
                node.x = width - 165;
                node.y = margin + index * (height - 2 * margin) / Math.max(1, outer.length - 1);
            });

            return;
        }

        const valid = nodes.every(node => Number.isFinite(node.x) && Number.isFinite(node.y));

        if (!valid) {
            nodes.forEach((node, index) => {
                const angle = 2 * Math.PI * index / nodes.length;
                node.x = width / 2 + 230 * Math.cos(angle);
                node.y = height / 2 + 125 * Math.sin(angle);
            });

            return;
        }

        const minX = Math.min(...nodes.map(n => n.x));
        const maxX = Math.max(...nodes.map(n => n.x));
        const minY = Math.min(...nodes.map(n => n.y));
        const maxY = Math.max(...nodes.map(n => n.y));

        const spanX = maxX - minX;
        const spanY = maxY - minY;

        nodes.forEach(node => {
            node.x = spanX > 0
                ? margin + (node.x - minX) / spanX * (width - 2 * margin)
                : width / 2;

            node.y = spanY > 0
                ? margin + (node.y - minY) / spanY * (height - 2 * margin)
                : height / 2;
        });
    }

    // Vizualizacija grafa

    function renderGraph() {
        if (!lab.graph) return "";

        const { nodes, edges } = graphData(lab.graph);

        if (!nodes.length) return "";

        positionNodes(nodes);

        const radius = nodes.length > 14 ? 14 : 18;

        const edgeLines = edges.map(({ source, target }) => {
            const dx = target.x - source.x;
            const dy = target.y - source.y;
            const distance = Math.hypot(dx, dy) || 1;

            const x1 = source.x + radius * dx / distance;
            const y1 = source.y + radius * dy / distance;
            const x2 = target.x - (radius + 7) * dx / distance;
            const y2 = target.y - (radius + 7) * dy / distance;

            const highlighted = lab.selected !== null && (
                source.id === lab.selected || target.id === lab.selected
            );

            return `
                <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"
                    class="ftlab-edge ${highlighted ? "highlighted" : ""} ${lab.animate ? "moving" : ""}"
                    marker-end="url(#ftlab-arrow)" />
            `;
        }).join("");

        const circles = nodes.map(node => {
            const selected = node.id === lab.selected;
            const extra = node.original === false || node.original === 0;

            return `
                <g class="ftlab-node ${extra ? "extra" : ""} ${selected ? "selected" : ""}"
                    data-node="${escape(node.id)}" role="button" tabindex="0"
                    aria-label="${escape(node.label)}">
                    <circle cx="${node.x}" cy="${node.y}" r="${radius + 4}" class="ftlab-node-halo" />
                    <circle cx="${node.x}" cy="${node.y}" r="${radius}" class="ftlab-node-circle" />
                    <text x="${node.x}" y="${node.y + 4}" text-anchor="middle">${escape(node.label)}</text>
                    <title>${escape(node.label)} | Dolazne veze: ${node.incoming} | Odlazne veze: ${node.outgoing}</title>
                </g>
            `;
        }).join("");

        return `
            <svg viewBox="0 0 700 340" preserveAspectRatio="xMidYMid meet"
                xmlns="http://www.w3.org/2000/svg" aria-label="Graf sintetičkih transakcija">
                <defs>
                    <marker id="ftlab-arrow" markerWidth="7" markerHeight="7"
                        refX="6" refY="3.5" orient="auto">
                        <path d="M0 0 L7 3.5 L0 7 Z" fill="#71998c" />
                    </marker>
                </defs>
                ${edgeLines}
                ${circles}
            </svg>
        `;
    }

    function nodeInformation() {
        if (!lab.graph || lab.selected === null) {
            return `<span class="ftlab-muted">Odaberi čvor za pregled dolaznih i odlaznih veza.</span>`;
        }

        const { nodes } = graphData(lab.graph);
        const node = nodes.find(n => n.id === lab.selected);

        if (!node) return "";

        return `
            <div class="ftlab-node-info">
                <strong>${escape(node.label)}</strong>
                <span>${node.incoming} dolaznih veza</span>
                <span>${node.outgoing} odlaznih veza</span>
                <button class="ftlab-small" data-action="clear-node">Zatvori</button>
            </div>
        `;
    }

    // Kontrole laboratorija

    function choiceButtons(items, action, current) {
        return `
            <div class="ftlab-choices">
                ${items.map(([value, label]) => `
                    <button class="ftlab-choice ${String(current) === String(value) ? "active" : ""}"
                        data-action="${action}" data-value="${value}"
                        aria-pressed="${String(current) === String(value)}">
                        ${escape(label)}
                    </button>
                `).join("")}
            </div>
        `;
    }

    function controls() {
        if (lab.lesson === 1) {
            return `
                <div class="ftlab-control">
                    <label>Smjer veza</label>
                    ${choiceButtons([
                        ["fan_in", "Fan-in"],
                        ["fan_out", "Fan-out"]
                    ], "pattern", lab.pattern)}
                </div>
            `;
        }

        const patternChoices = Object.entries(patterns).map(([key, value]) => [key, value.name]);

        return `
            <div class="ftlab-control">
                <label>Obrazac</label>
                ${choiceButtons(patternChoices, "pattern", lab.pattern)}
            </div>
            ${lab.lesson === 2 ? `
                <div class="ftlab-control">
                    <label>
                        Nivo šuma
                        <button class="ftlab-help" data-help="ftlab-noise">?</button>
                    </label>
                    ${choiceButtons([
                        [0, "Bez šuma"],
                        [0.3, "30%"],
                        [0.6, "60%"]
                    ], "noise", lab.noise)}
                </div>
                <button class="ftlab-small" data-action="regenerate">↻ Novi primjer</button>
            ` : ""}
        `;
    }

    // Predikcije modela

    function predictionValue(prediction) {
        if (!prediction) {
            return `<span class="ftlab-muted">Nije dostupno</span>`;
        }

        return `
            <strong>${escape(patternName(prediction.prediction))}</strong>
            <small>${escape(percent(prediction.score))}</small>
        `;
    }

    function comparisonRows(first, second, titles) {
        const left = first?.predictions || [];
        const right = second?.predictions || [];

        if (!left.length || !right.length) {
            const message = first?.prediction_error ||
                second?.prediction_error ||
                "Predikcije nisu dostupne. Provjeri jesu li modeli istrenirani.";

            return `<div class="ftlab-error">${escape(message)}</div>`;
        }

        return `
            <div class="ftlab-comparison-head">
                <span>Model</span>
                <span>${escape(titles[0])}</span>
                <span>${escape(titles[1])}</span>
            </div>
            ${left.map(item => {
                const other = right.find(p => p.model === item.model);

                return `
                    <div class="ftlab-comparison-row">
                        <div class="ftlab-model-name">
                            <strong>${escape(modelNames[item.model] || item.model)}</strong>
                            <small>${escape(modelDescriptions[item.model] || "")}</small>
                        </div>
                        <div>${predictionValue(item)}</div>
                        <div>${predictionValue(other)}</div>
                    </div>
                `;
            }).join("")}
        `;
    }

    // Struktura mreže

    function lessonOne() {
        const pattern = patterns[lab.pattern];

        return `
            <div class="ftlab-reading">
                <span class="ftlab-eyebrow">${escape(pattern.name)}</span>
                <h2>${escape(pattern.title)}</h2>
                <p class="ftlab-description">${escape(pattern.description)}</p>
                <div class="ftlab-insight">
                    <strong>Karakteristike obrasca</strong>
                    <p>${escape(pattern.insight)}</p>
                </div>
                <h3>Strukturne razlike</h3>
                <p>Obrasci se razlikuju prema rasporedu veza, stepenu grananja i smjeru povezanosti čvorova. Ove karakteristike koriste se pri klasifikaciji transakcijskih mreža.</p>
                <div class="ftlab-note">
                    Obrazac opisuje strukturu mreže, a ne zakonitost transakcija.
                </div>
            </div>
        `;
    }

    // Uticaj smjera veza

    function lessonTwo() {
        if (!lab.reveal) {
            return `
                <div class="ftlab-reading">
                    <h2>Usmjerena struktura grafa</h2>
                    <p class="ftlab-description">
                        Fan-in i Fan-out imaju identičnu neusmjerenu topologiju, ali različite smjerove transakcijskih veza.
                    </p>
                    <div class="ftlab-insight">
                        <strong>Značaj smjera veza</strong>
                        <p>Model koji ne koristi smjer veza ne može razlikovati ova dva čista obrasca na osnovu njihove topologije.</p>
                    </div>
                    <p>Poređenjem predikcija ispitujemo doprinos smjera veza pri klasifikaciji grafova.</p>
                    <button class="ftlab-primary" data-action="reveal">Uporedi predikcije →</button>
                </div>
            `;
        }

        return `
            <div class="ftlab-reading">
                <div class="ftlab-heading">
                    <h2>Poređenje predikcija</h2>
                    <button class="ftlab-help" data-help="ftlab-models">?</button>
                </div>
                <p class="ftlab-muted">Predikcije za dva čista grafa.</p>
                ${comparisonRows(lab.pair?.fan_in, lab.pair?.fan_out, ["Fan-in graf", "Fan-out graf"])}
                <div class="ftlab-insight">
                    <strong>Interpretacija rezultata</strong>
                    <p>Neusmjereni XGBoost dobija jednake strukturne karakteristike za oba grafa. Usmjereni XGBoost i GraphSAGE mogu koristiti razliku u smjeru veza, ali ispravna klasifikacija nije zagarantovana.</p>
                </div>
            </div>
        `;
    }

    // Otpornost na šum

    function lessonThree() {
        return `
            <div class="ftlab-reading">
                <div class="ftlab-heading">
                    <h2>Klasifikacija pri različitim nivoima šuma</h2>
                    <button class="ftlab-help" data-help="ftlab-score">?</button>
                </div>
                <p class="ftlab-muted">
                    Originalni obrazac: <strong>${escape(patternName(lab.pattern))}</strong>
                </p>
                ${comparisonRows(lab.clean, lab.graph, [
                    "Čisti graf",
                    lab.noise === 0 ? "Trenutni graf" : "Graf sa šumom"
                ])}
                <div class="ftlab-insight">
                    <strong>${lab.noise === 0 ? "Uticaj šuma" : "Interpretacija rezultata"}</strong>
                    <p>${lab.noise === 0
                        ? "Promjena nivoa šuma omogućava analizu stabilnosti predikcija."
                        : "Poređenje s čistim grafom pokazuje eventualne promjene predviđene klase i pripadajućeg skora."
                    }</p>
                </div>
                <div class="ftlab-note">
                    Prikazani skor odnosi se na predviđenu klasu ovog grafa, a ne na ukupnu tačnost modela.
                </div>
            </div>
        `;
    }

    // Glavni prikaz laboratorija

    function render() {
        if (root.hidden) return;

        const lesson = lessons[lab.lesson];
        const pattern = patterns[lab.pattern];

        root.innerHTML = `
            <header class="ftlab-header">
                <div>
                    <h1>FinTrace laboratorij</h1>
                    <p>Simulacija i analiza transakcijskih mreža</p>
                </div>
                <button class="ftlab-small" data-help="ftlab-about">◇ O laboratoriju</button>
            </header>

            <nav class="ftlab-lessons" aria-label="Lekcije laboratorija">
                ${lessons.map((item, index) => `
                    <button class="ftlab-lesson ${lab.lesson === index ? "active" : ""}"
                        data-action="lesson" data-value="${index}"
                        aria-pressed="${lab.lesson === index}">
                        <span class="ftlab-step">${index + 1}</span>
                        <span>${escape(item.title)}</span>
                    </button>
                `).join("")}
            </nav>

            <section class="ftlab-workspace">
                <div class="ftlab-workspace-heading">
                    <div>
                        <h2>${escape(lesson.title)}</h2>
                        <p>${escape(lesson.description)}</p>
                    </div>
                </div>

                <div class="ftlab-controls">${controls()}</div>

                ${lab.error ? `
                    <div class="ftlab-error">
                        ${escape(lab.error)}
                        <button class="ftlab-small" data-action="retry">Pokušaj ponovo</button>
                    </div>
                ` : ""}

                <div class="ftlab-workspace-grid">
                    <div class="ftlab-visual">
                        <div class="ftlab-graph-header">
                            <div>
                                <strong>${escape(pattern.name)}</strong>
                                <span class="ftlab-muted">
                                    ${lab.graph && !lab.loading ? lab.graph.nodes.length + " transakcija" : ""}
                                </span>
                            </div>
                            <div class="ftlab-graph-actions">
                                <button class="ftlab-small" data-action="animate" aria-pressed="${lab.animate}">
                                    ${lab.animate ? "Ⅱ Zaustavi" : "▷ Animiraj veze"}
                                </button>
                            </div>
                        </div>

                        <div id="ftlab-graph" class="ftlab-graph">
                            ${lab.loading ? `
                                <div class="ftlab-loading">
                                    <span class="ftlab-spinner"></span>
                                    Priprema grafa...
                                </div>
                            ` : renderGraph()}
                        </div>

                        <div class="ftlab-graph-footer">
                            <span><i class="ftlab-dot"></i> Osnovna transakcija</span>
                            ${lab.lesson === 2 && lab.noise > 0 ? `
                                <span><i class="ftlab-dot extra"></i> Dodatna transakcija</span>
                            ` : ""}
                        </div>

                        <div id="ftlab-node-information">${nodeInformation()}</div>
                    </div>

                    <aside class="ftlab-explanation">
                        ${lab.loading
                            ? `<div class="ftlab-loading">Obrada grafa...</div>`
                            : lab.lesson === 0
                                ? lessonOne()
                                : lab.lesson === 1
                                    ? lessonTwo()
                                    : lessonThree()
                        }
                    </aside>
                </div>
            </section>

            <div class="ftlab-bottom">
                <button class="ftlab-small" data-action="lesson" data-value="${lab.lesson - 1}"
                    ${lab.lesson === 0 ? "disabled" : ""}>
                    ← Prethodna
                </button>

                <div class="ftlab-progress">
                    ${lessons.map((item, index) => `
                        <span class="${index <= lab.lesson ? "complete" : ""}"></span>
                    `).join("")}
                </div>

                <button class="ftlab-primary" data-action="lesson"
                    data-value="${lab.lesson === 2 ? 0 : lab.lesson + 1}">
                    ${lab.lesson === 2 ? "Povratak na početak" : "Sljedeća lekcija →"}
                </button>
            </div>
        `;
    }

    // Interakcija s grafom

    function selectNode(id) {
        lab.selected = String(id);

        document.getElementById("ftlab-graph").innerHTML = renderGraph();
        document.getElementById("ftlab-node-information").innerHTML = nodeInformation();
    }

    root.addEventListener("click", event => {
        const node = event.target.closest("[data-node]");

        if (node) {
            selectNode(node.dataset.node);
            return;
        }

        const button = event.target.closest("[data-action]");

        if (!button) return;

        const action = button.dataset.action;
        const value = button.dataset.value;

        if (action === "lesson") {
            selectLesson(Number(value));
            return;
        }

        if (action === "reveal") {
            lab.reveal = true;
            render();
            return;
        }

        if (action === "animate") {
            lab.animate = !lab.animate;
            render();
            return;
        }

        if (action === "clear-node") {
            lab.selected = null;
            render();
            return;
        }

        if (action === "retry") {
            loadExperiment();
            return;
        }

        if (action === "pattern") {
            if (value === lab.pattern) return;

            lab.pattern = value;
            lab.selected = null;

            if (lab.lesson === 1 && lab.pair && !lab.loading) {
                lab.graph = lab.pair[value];
                render();
            } else {
                loadExperiment();
            }

            return;
        }

        if (action === "noise") {
            lab.noise = Number(value);
            loadExperiment();
            return;
        }

        if (action === "regenerate") {
            lab.seed = newSeed();
            loadExperiment();
        }
    });

    root.addEventListener("keydown", event => {
        const node = event.target.closest("[data-node]");

        if (node && (event.key === "Enter" || event.key === " ")) {
            event.preventDefault();
            selectNode(node.dataset.node);
        }
    });

    // Informativni prozori

    help["ftlab-about"] = [
        "O laboratoriju",
        [
            ["Sintetički podaci",
                "Transakcijske mreže generisane su pomoću generatora iz osmog eksperimenta projekta FinTrace."],
            ["Cilj",
                "Ispitati mogu li modeli prepoznati različite grafovske strukture."],
            ["Modeli",
                "Laboratorij koristi lokalno istrenirane modele na odvojenim sintetičkim podacima. Ne koristi modele za klasifikaciju historijskih Bitcoin transakcija."],
            ["Animacija",
                "Animirane veze služe za vizuelni prikaz smjera. Ne predstavljaju stvarno kretanje novca niti unutrašnje izračune modela."]
        ]
    ];

    help["ftlab-noise"] = [
        "Šum u grafu",
        [
            ["Bez šuma",
                "Graf sadrži samo čisti osnovni obrazac."],
            ["30% i 60%",
                "Generator dodaje transakcije u odnosu na veličinu osnovnog obrasca. Može dodati i ukloniti pojedine veze."],
            ["Cilj",
                "Analiza sposobnosti modela da prepozna osnovnu strukturu i nakon izmjena grafa."]
        ]
    ];

    help["ftlab-models"] = [
        "Modeli za klasifikaciju grafova",
        [
            ["XGBoost (S1)",
                "Koristi izračunate karakteristike cijelog grafa, uključujući broj veza i dolazne i odlazne stepene čvorova."],
            ["XGBoost bez smjera (S1)",
                "Koristi karakteristike grafa koje ne zavise od smjera veza."],
            ["GraphSAGE (S3)",
                "Uči reprezentacije čvorova koristeći njihova dolazna i odlazna susjedstva. Zatim objedinjuje informacije na nivou cijelog grafa."],
            ["Prikazane vrijednosti",
                "Modeli vraćaju predviđenu klasu i skor te klase za konkretan graf."]
        ]
    ];

    help["ftlab-score"] = [
        "Interpretacija predikcija",
        [
            ["Predikcija",
                "Obrazac koji je model odabrao među četiri moguće klase."],
            ["Skor",
                "Vrijednost koju model dodjeljuje predviđenoj klasi. Visok skor ne garantuje ispravnu predikciju."],
            ["Tačnost",
                "Ukupna tačnost modela računa se na posebnom testnom skupu i ne može se procijeniti na osnovu samo jednog generisanog grafa."]
        ]
    ];

    // Stilovi laboratorija

    const style = document.createElement("style");

    style.textContent = `
        .sidebar.ft-navigation-ready > :not(.brand):not(.about):not(#ft-navigation) {
            display: none !important;
        }
        #ft-navigation {
            display: grid;
            gap: 7px;
            margin: 0;
        }
        #ft-history-pages {
            display: grid;
            gap: 3px;
            margin: 3px 0 8px 22px;
            padding-left: 10px;
            border-left: 1px solid #3e565e;
        }
        #ft-history-pages .nav {
            padding: 9px 12px;
            font-size: 13px;
        }
        .ft-lab-active main > :not(#ftlab) {
            display: none !important;
        }
        .ft-lab-active main {
            width: 100%;
            max-width: 1440px;
            padding: 26px 32px;
            margin: 0 auto;
        }
        #ftlab {
            --ft-ink: #182e38;
            --ft-muted: #60777e;
            --ft-green: #146d62;
            --ft-line: #dce5df;
            --ft-soft: #eef4ef;
            color: var(--ft-ink);
        }
        #ftlab * {
            box-sizing: border-box;
        }
        #ftlab h1, #ftlab h2, #ftlab h3, #ftlab p {
            margin: 0;
        }
        .ftlab-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 15px;
            margin-bottom: 22px;
        }
        .ftlab-header h1 {
            font-size: 29px;
            font-weight: 680;
            letter-spacing: -1px;
        }
        .ftlab-header p {
            color: var(--ft-muted);
            font-size: 13px;
            margin-top: 5px !important;
        }
        .ftlab-lessons {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 8px;
            margin-bottom: 16px;
        }
        .ftlab-lesson {
            display: flex;
            align-items: center;
            gap: 10px;
            background: #e9eeea;
            color: #60777e;
            padding: 12px 15px;
            font-size: 13px;
            text-align: left;
            border-radius: 8px;
            font-weight: 600;
        }
        .ftlab-lesson.active {
            background: #dcece4;
            color: #146454;
        }
        .ftlab-step {
            width: 26px;
            height: 26px;
            display: grid;
            flex-shrink: 0;
            place-items: center;
            background: #d6dfd9;
            color: #62796f;
            border-radius: 50%;
            font-size: 12px;
        }
        .ftlab-lesson.active .ftlab-step {
            background: #146d62;
            color: white;
        }
        .ftlab-workspace {
            background: #fff;
            border: 1px solid var(--ft-line);
            border-radius: 13px;
            padding: 20px;
        }
        .ftlab-workspace-heading {
            margin-bottom: 16px;
        }
        .ftlab-workspace-heading h2 {
            font-size: 21px;
            letter-spacing: -.5px;
        }
        .ftlab-workspace-heading p {
            font-size: 13px;
            color: var(--ft-muted);
            margin-top: 4px !important;
        }
        .ftlab-controls {
            display: flex;
            flex-wrap: wrap;
            align-items: flex-end;
            gap: 12px 24px;
            padding-bottom: 16px;
            border-bottom: 1px solid #e9eeea;
        }
        .ftlab-control label {
            display: flex;
            align-items: center;
            gap: 7px;
            color: var(--ft-muted);
            font-size: 11px;
            margin-bottom: 6px;
        }
        .ftlab-choices {
            display: flex;
            gap: 3px;
            border-radius: 7px;
            padding: 3px;
            background: #eff3ef;
        }
        .ftlab-choice {
            background: transparent;
            border: 1px solid transparent;
            color: #657a7a;
            padding: 6px 12px;
            font-size: 12px;
            border-radius: 5px;
            white-space: nowrap;
        }
        .ftlab-choice.active {
            background: #fff;
            color: #146d62;
            border-color: #dce7df;
            font-weight: 650;
            box-shadow: 0 1px 3px #183b2010;
        }
        .ftlab-workspace-grid {
            display: grid;
            grid-template-columns: minmax(0, 1.3fr) minmax(320px, 1fr);
            gap: 22px;
            margin-top: 16px;
            align-items: start;
        }
        .ftlab-visual {
            min-width: 0;
        }
        .ftlab-graph-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 10px;
            font-size: 13px;
        }
        .ftlab-graph-header strong {
            margin-right: 8px;
        }
        .ftlab-graph-actions {
            display: flex;
            gap: 6px;
        }
        .ftlab-small, .ftlab-primary {
            font: inherit;
            font-size: 12px;
            font-weight: 600;
            border-radius: 6px;
            padding: 10px 13px;
            min-height: 34px;
            cursor: pointer;
        }
        .ftlab-small {
            background: white;
            border: 1px solid #dce5df;
            color: #526e71;
        }
        .ftlab-small:hover {
            background: #f0f5f0;
        }
        .ftlab-primary {
            border: 1px solid var(--ft-green);
            background: var(--ft-green);
            color: white;
        }
        .ftlab-primary:hover {
            background: #10594f;
        }
        .ftlab-graph {
            background-color: #f6f8f5;
            background-image: radial-gradient(#d7e2dc 1px, transparent 1px);
            background-size: 18px 18px;
            border: 1px solid #e2eae4;
            border-radius: 9px;
            height: clamp(210px, 32vh, 320px);
            display: flex;
            justify-content: center;
            align-items: center;
            overflow: hidden;
        }
        .ftlab-graph svg {
            display: block;
            width: 100%;
            height: 100%;
        }
        .ftlab-edge {
            stroke: #91afa3;
            stroke-width: 1.8;
            stroke-linecap: round;
        }
        .ftlab-edge.highlighted {
            stroke: #176d61;
            stroke-width: 3;
        }
        .ftlab-edge.moving {
            stroke-dasharray: 7 5;
            animation: ftlabFlow 1s linear infinite;
        }
        @keyframes ftlabFlow {
            to { stroke-dashoffset: -24; }
        }
        .ftlab-node {
            cursor: pointer;
            outline: none;
        }
        .ftlab-node-circle {
            fill: #16796b;
            stroke: white;
            stroke-width: 2;
        }
        .ftlab-node-halo {
            fill: transparent;
        }
        .ftlab-node.extra .ftlab-node-circle {
            fill: #a6b9b0;
        }
        .ftlab-node.selected .ftlab-node-halo,
        .ftlab-node:hover .ftlab-node-halo,
        .ftlab-node:focus .ftlab-node-halo {
            fill: #c7e2d5;
        }
        .ftlab-node text {
            fill: white;
            font-size: 11px;
            font-weight: 600;
            pointer-events: none;
        }
        .ftlab-node.extra text {
            fill: #294940;
        }
        .ftlab-graph-footer {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 15px;
            font-size: 11px;
            color: var(--ft-muted);
            margin: 10px 0;
        }
        .ftlab-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            background: #16796b;
            border-radius: 50%;
            margin-right: 4px;
        }
        .ftlab-dot.extra {
            background: #a6b9b0;
        }
        #ftlab-node-information {
            display: flex;
            align-items: center;
            min-height: 38px;
            border-top: 1px solid #e9eeea;
            padding-top: 10px;
            font-size: 12px;
        }
        .ftlab-node-info {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
            align-items: center;
        }
        .ftlab-node-info span {
            color: var(--ft-muted);
        }
        .ftlab-explanation {
            border-left: 1px solid #e5ebe6;
            padding-left: 20px;
            min-width: 0;
        }
        .ftlab-reading {
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        .ftlab-eyebrow {
            color: var(--ft-green);
            font-size: 12px;
            font-weight: 650;
        }
        .ftlab-reading h2 {
            font-size: 23px;
            line-height: 1.2;
            letter-spacing: -.5px;
        }
        .ftlab-reading h3 {
            font-size: 14px;
            margin-top: 2px !important;
        }
        .ftlab-reading p {
            font-size: 13px;
            line-height: 1.55;
            color: #52696f;
        }
        .ftlab-reading .ftlab-description {
            font-size: 15px;
        }
        .ftlab-reading .ftlab-primary {
            align-self: flex-start;
        }
        .ftlab-insight {
            background: #edf5ef;
            padding: 13px 15px;
            border-left: 3px solid #81b8a5;
            border-radius: 5px;
        }
        .ftlab-insight strong {
            color: #24675a;
            font-size: 13px;
        }
        .ftlab-insight p {
            margin-top: 5px !important;
        }
        .ftlab-note {
            font-size: 11px;
            line-height: 1.5;
            color: var(--ft-muted);
        }
        .ftlab-muted {
            color: var(--ft-muted);
            font-size: 12px;
        }
        .ftlab-heading {
            display: flex;
            justify-content: space-between;
            gap: 10px;
        }
        .ftlab-help {
            flex-shrink: 0;
            border-radius: 50%;
            border: 1px solid #bed0c7;
            width: 19px;
            height: 19px;
            background: transparent;
            color: #5a7d71;
            font-size: 11px;
            padding: 0;
            cursor: pointer;
        }
        .ftlab-comparison-head, .ftlab-comparison-row {
            display: grid;
            grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr) minmax(0, 1fr);
            gap: 10px;
            align-items: start;
            font-size: 12px;
        }
        .ftlab-comparison-head {
            padding: 8px 0;
            border-bottom: 1px solid #dce5df;
            color: var(--ft-muted);
            font-size: 11px;
        }
        .ftlab-comparison-row {
            padding: 8px 0;
            border-bottom: 1px solid #e9eeea;
        }
        .ftlab-comparison-row strong {
            color: #285f55;
            font-weight: 650;
        }
        .ftlab-model-name strong {
            color: var(--ft-ink);
        }
        .ftlab-comparison-row small {
            display: block;
            color: var(--ft-muted);
            font-size: 11px;
            margin-top: 3px;
        }
        .ftlab-bottom {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 15px;
            gap: 12px;
        }
        .ftlab-progress {
            display: flex;
            gap: 5px;
        }
        .ftlab-progress span {
            background: #dce5df;
            width: 21px;
            height: 4px;
            border-radius: 3px;
        }
        .ftlab-progress span.complete {
            background: #16796b;
        }
        .ftlab-loading {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 10px;
            padding: 20px;
            color: var(--ft-muted);
            font-size: 13px;
        }
        .ftlab-spinner {
            width: 20px;
            height: 20px;
            border: 2px solid #d8e5dd;
            border-top-color: #16796b;
            border-radius: 50%;
            animation: ftlabSpin .8s linear infinite;
        }
        @keyframes ftlabSpin {
            to { transform: rotate(360deg); }
        }
        .ftlab-error {
            padding: 12px;
            border-radius: 6px;
            color: #9d513a;
            background: #fdf0ea;
            font-size: 12px;
            margin-top: 10px;
        }
        @media (max-height: 800px) and (min-width: 1051px) {
            .ft-lab-active main {
                padding-top: 17px;
                padding-bottom: 15px;
            }
            .ftlab-header {
                margin-bottom: 13px;
            }
            .ftlab-workspace {
                padding: 16px;
            }
            .ftlab-reading {
                gap: 8px;
            }
            .ftlab-model-name small {
                display: none;
            }
        }
        @media (max-width: 1100px) {
            .ftlab-workspace-grid {
                grid-template-columns: minmax(0, 1fr) minmax(265px, .95fr);
                gap: 16px;
            }
            .ft-lab-active main {
                padding: 20px;
            }
            .ftlab-lesson {
                font-size: 12px;
                padding: 10px;
            }
            .ftlab-explanation {
                padding-left: 15px;
            }
        }
        @media (max-width: 900px) {
            .ftlab-workspace-grid {
                grid-template-columns: minmax(0, 1fr);
            }
            .ftlab-explanation {
                padding-left: 0;
                padding-top: 16px;
                border-left: 0;
                border-top: 1px solid #e5ebe6;
            }
            .ftlab-lessons {
                grid-template-columns: minmax(0, 1fr);
            }
            .ftlab-header h1 {
                font-size: 25px;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            .ftlab-edge.moving {
                animation: none;
            }
            .ftlab-spinner {
                animation: none;
            }
        }
    `;

    document.head.appendChild(style);
    updateNavigation(state.page || "overview");
})();