(() => {
    "use strict";

    const main = document.querySelector("main");
    const nav = document.getElementById("ft-history-pages");

    if (!main || !nav) return;

    const link = document.createElement("button");
    link.className = "nav";
    link.dataset.page = "model-evaluation";
    link.textContent = "Testiranje modela";
    nav.appendChild(link);

    const root = document.createElement("section");
    root.id = "ft-model-evaluation";
    root.hidden = true;

    root.innerHTML = `
        <header class="fte-header">
            <div>
                <h1>Testiranje modela</h1>
                <p>Elliptic++ · Eksperiment 6 · seed 42</p>
            </div>
            <button class="secondary" data-help="fte-models">
                ? O evaluaciji
            </button>
        </header>

        <div class="fte-controls">
            <label>
                Model
                <select id="fte-model"></select>
            </label>

            <label>
                Period
                <select id="fte-period">
                    <option value="all">
                        Kompletan test (42–49)
                    </option>
                    <option value="early">
                        Rani period (42)
                    </option>
                    <option value="late">
                        Kasni period (43–49)
                    </option>
                </select>
            </label>

            <label>
                Prag klasifikacije
                <select id="fte-mode">
                    <option value="original">Originalni pragovi</option>
                    <option value="manual">Ručni prag</option>
                </select>
            </label>

            <label>
                Ručni prag
                <output id="fte-value">0,50</output>
                <input id="fte-slider"
                       type="range"
                       min="0"
                       max="100"
                       step="1"
                       value="50">
            </label>
        </div>

        <p id="fte-status" role="status"></p>

        <div id="fte-content" hidden>
            <div class="fte-grid">
                <section class="fte-panel">
                    <div class="fte-heading">
                        <h2>Rezultat klasifikacije</h2>
                        <button class="help"
                                data-help="fte-errors"
                                aria-label="Objašnjenje klasifikacije">
                            ?
                        </button>
                    </div>
                    <div id="fte-outcomes"></div>
                    <div id="fte-unknown"></div>
                </section>

                <section class="fte-panel">
                    <div class="fte-heading">
                        <h2>Poređenje modela</h2>
                        <button class="help"
                                data-help="fte-metrics"
                                aria-label="Objašnjenje metrika">
                            ?
                        </button>
                    </div>
                    <div id="fte-comparison"></div>
                </section>
            </div>

            <div id="fte-temporal" class="fte-temporal"></div>

            <p class="fte-note">
                Evaluacija koristi poznate oznake.
                Ručni prag služi istraživanju rezultata,
                a ne ponovnom odabiru praga na testnom skupu.
            </p>
        </div>
    `;

    main.appendChild(root);

    const get = id => document.getElementById("fte-" + id);
    const controls = ["model", "period", "mode", "slider"].map(get);

    let data = null;
    let loading = false;

    const previousNavigate = navigate;

    navigate = function(page, ...args) {
        root.hidden = true;
        document.body.classList.remove("ft-evaluation");

        if (page !== "model-evaluation") {
            return previousNavigate(page, ...args);
        }

        previousNavigate("overview");
        state.page = page;

        document.body.classList.add("ft-evaluation");
        root.hidden = false;

        nav.querySelectorAll(".nav").forEach(button => {
            button.classList.toggle("active", button === link);
        });

        window.scrollTo(0, 0);

        if (!data) {
            load();
        } else {
            render();
        }
    };

    const number = n => n.toLocaleString("bs-BA");

    const percent = x =>
        x == null
            ? "–"
            : (x * 100).toFixed(1).replace(".", ",") + "%";

    const thresholdText = x =>
        x == null
            ? "iz izvoza"
            : x.toFixed(4).replace(".", ",");

    async function load() {
        if (loading) return;

        loading = true;
        controls.forEach(control => control.disabled = true);

        get("status").textContent = "Učitavanje stvarnih predikcija...";

        try {
            data = await api("/api/model-evaluation");

            get("model").replaceChildren(
                ...data.models.map((model, index) =>
                    new Option(model.name, index)
                )
            );

            get("model").value = String(data.models.length - 1);

            const original = data.models.every(model =>
                Object.values(model.periods).every(
                    period => period.original !== null
                )
            );

            get("mode").options[0].disabled = !original;
            get("mode").value = original ? "original" : "manual";

            controls.forEach(control => control.disabled = false);

            get("content").hidden = false;
            render();

        } catch (error) {
            data = null;

            get("status").textContent = "Greška: " + error.message;

            const retry = document.createElement("button");
            retry.className = "secondary";
            retry.textContent = "Pokušaj ponovo";
            retry.addEventListener("click", load);

            get("status").append(" ", retry);

        } finally {
            loading = false;
        }
    }

    function selected(period) {
        if (get("mode").value === "original") {
            return period.original;
        }

        return period.manual[Number(get("slider").value)];
    }

    function outcome(
        title,
        first,
        second,
        firstLabel,
        secondLabel,
        firstGood
    ) {
        const total = first + second;
        const width = total ? 100 * first / total : 0;

        return `
            <div class="fte-outcome">
                <div class="fte-row">
                    <strong>${title}</strong>
                    <span>${number(total)}</span>
                </div>

                <div class="fte-track" aria-hidden="true">
                    <span class="${firstGood ? "good" : "bad"}"
                          style="width:${width}%">
                    </span>
                    <span class="${firstGood ? "bad" : "good"}"
                          style="width:${total ? 100 - width : 0}%">
                    </span>
                </div>

                <div class="fte-row fte-labels">
                    <span>
                        ${firstLabel}
                        <strong>${number(first)}</strong>
                    </span>
                    <span>
                        ${secondLabel}
                        <strong>${number(second)}</strong>
                    </span>
                </div>
            </div>
        `;
    }

    function render() {
        if (!data) return;

        const index = Number(get("model").value);
        const model = data.models[index];
        const key = get("period").value;
        const period = model.periods[key];
        const c = selected(period);

        const manual = get("mode").value === "manual";

        get("slider").disabled = !manual;

        get("value").textContent = manual
            ? (Number(get("slider").value) / 100)
                .toFixed(2)
                .replace(".", ",")
            : "–";

        get("status").textContent =
            `${number(period.total)} transakcija · ` +
            `${number(period.total - period.unknown)} s poznatom oznakom`;

        get("outcomes").innerHTML =
            outcome(
                "Poznate illicit",
                c.tp,
                c.fn,
                "Otkrivene",
                "Propuštene",
                true
            ) +
            outcome(
                "Poznate licit",
                c.fp,
                c.tn,
                "Lažni alarmi",
                "Ispravno neoznačene",
                false
            );

        get("unknown").innerHTML = `
            <div class="fte-row">
                <span>Ukupno označeno za provjeru</span>
                <strong>${number(c.flagged)}</strong>
            </div>
            <div class="fte-row">
                <span>Od toga nepoznat status</span>
                <strong>${number(c.unknown_flagged)}</strong>
            </div>
        `;

        get("comparison").innerHTML = `
            <table>
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>AP</th>
                        <th>Recall</th>
                        <th>Precision</th>
                    </tr>
                </thead>
                <tbody>
                    ${data.models.map((m, i) => {
                        const p = m.periods[key];
                        const x = selected(p);

                        const t = manual
                            ? get("value").textContent
                            : thresholdText(m.threshold);

                        return `
                            <tr class="${i === index ? "active" : ""}">
                                <th scope="row">
                                    ${m.name}
                                    <small>Prag: ${t}</small>
                                </th>
                                <td>${percent(p.ap)}</td>
                                <td>${percent(x.recall)}</td>
                                <td>${percent(x.precision)}</td>
                            </tr>
                        `;
                    }).join("")}
                </tbody>
            </table>
        `;

        get("temporal").innerHTML = `
            <strong>${model.name} · AP po periodima</strong>
            <span>
                Korak 42
                <b>${percent(model.periods.early.ap)}</b>
            </span>
            <span>
                Koraci 43–49
                <b>${percent(model.periods.late.ap)}</b>
            </span>
        `;
    }

    ["model", "period", "mode"].forEach(id => {
        get(id).addEventListener("change", render);
    });

    get("slider").addEventListener("input", render);

    help["fte-models"] = [
        "Evaluacija modela",
        [
            [
                "Izvor",
                "Izvezene predikcije tri modela iz Eksperimenta 6, seed 42. Modeli se ne treniraju ponovo."
            ],
            [
                "Originalni pragovi",
                "Koriste se sačuvane klasifikacije iz eksperimenta, s pragovima odabranim na validaciji."
            ],
            [
                "Ručni prag",
                "Transakcija se označava ako je skor veći ili jednak pragu. Isti broj ne mora imati jednako značenje kod različitih modela."
            ],
            [
                "Period",
                "Test obuhvata korake 42 do 49. Moguće je ispitati ranije i kasnije rezultate."
            ]
        ]
    ];

    help["fte-errors"] = [
        "Rezultat klasifikacije",
        [
            [
                "Illicit",
                "Otkrivene su poznate illicit iznad ili na pragu. Propuštene su ispod praga."
            ],
            [
                "Licit",
                "Lažni alarmi su poznate licit iznad ili na pragu."
            ],
            [
                "Nepoznat status",
                "Označene unknown transakcije ulaze u obim pregleda, ali ne u metrike tačnosti."
            ]
        ]
    ];

    help["fte-metrics"] = [
        "Metrike",
        [
            [
                "AP",
                "Average precision, mjera rangiranja poznatih oznaka. U projektu se prikazuje kao PR-AUC. Ne mijenja se s odabirom praga."
            ],
            [
                "Recall",
                "Udio otkrivenih među svim poznatim illicit transakcijama."
            ],
            [
                "Precision",
                "Udio illicit među označenim transakcijama s poznatom oznakom. Crtica znači da se metrika ne može izračunati."
            ]
        ]
    ];

    const style = document.createElement("style");

    style.textContent = `
        body.ft-evaluation main > :not(#ft-model-evaluation) {
            display: none !important;
        }

        body.ft-evaluation .sidebar .settings {
            display: none !important;
        }

        body.ft-evaluation main {
            padding: 22px 27px !important;
            max-width: 1300px;
        }

        #ft-model-evaluation {
            color: #182e38;
            font-size: 13px;
        }

        .fte-header,
        .fte-heading,
        .fte-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }

        .fte-header {
            margin-bottom: 20px;
        }

        .fte-header h1 {
            font-size: 27px;
            line-height: 1.2;
            letter-spacing: -.7px;
            margin: 0;
        }

        .fte-header p {
            margin: 5px 0 0;
            color: #60777e;
        }

        .fte-controls {
            display: grid;
            grid-template-columns: 1fr 1.2fr 1fr 1fr;
            gap: 16px;
            align-items: end;
        }

        .fte-controls label {
            display: block;
            color: #60777e;
            font-size: 12px;
            min-width: 0;
        }

        .fte-controls select {
            display: block;
            width: 100%;
            margin-top: 5px;
            height: 37px;
            padding: 5px 8px;
        }

        .fte-controls output {
            float: right;
            color: #146d62;
            font-weight: 650;
        }

        .fte-controls input {
            display: block;
            width: 100%;
            height: 37px;
            margin: 5px 0 0;
            accent-color: #146d62;
        }

        #fte-status {
            font-size: 12px;
            color: #60777e;
            margin: 14px 0;
        }

        .fte-grid {
            display: grid;
            grid-template-columns: 1fr 1.12fr;
            gap: 16px;
            align-items: stretch;
        }

        .fte-panel {
            background: white;
            border: 1px solid #dce5df;
            border-radius: 10px;
            padding: 18px;
            min-width: 0;
        }

        .fte-heading {
            margin-bottom: 17px;
        }

        .fte-heading h2 {
            font-size: 16px;
            margin: 0;
        }

        .fte-outcome {
            margin-bottom: 20px;
        }

        .fte-row span {
            color: #60777e;
        }

        .fte-track {
            display: flex;
            overflow: hidden;
            height: 10px;
            border-radius: 5px;
            background: #edf1ee;
            margin: 8px 0;
        }

        .fte-track .good {
            background: #458d7c;
        }

        .fte-track .bad {
            background: #c17b56;
        }

        .fte-labels {
            align-items: start;
            font-size: 11px;
        }

        .fte-labels strong {
            display: block;
            font-size: 22px;
            color: #182e38;
        }

        .fte-labels span:last-child {
            text-align: right;
        }

        #fte-unknown {
            padding-top: 10px;
            border-top: 1px solid #e4ebe7;
            font-size: 12px;
        }

        #fte-unknown .fte-row + .fte-row {
            margin-top: 8px;
        }

        #fte-comparison table {
            border-collapse: collapse;
            width: 100%;
            font-size: 12px;
        }

        #fte-comparison th,
        #fte-comparison td {
            text-align: right;
            padding: 12px 7px;
            border-bottom: 1px solid #e4ebe7;
        }

        #fte-comparison th:first-child {
            text-align: left;
            overflow-wrap: anywhere;
        }

        #fte-comparison thead th {
            font-size: 11px;
            color: #60777e;
        }

        #fte-comparison tbody th {
            font-weight: 600;
        }

        #fte-comparison small {
            display: block;
            color: #60777e;
            font-size: 10px;
            font-weight: 400;
            margin-top: 3px;
        }

        #fte-comparison tr.active {
            background: #edf5ef;
            color: #146d62;
        }

        .fte-temporal {
            display: flex;
            gap: 18px;
            flex-wrap: wrap;
            align-items: center;
            border-bottom: 1px solid #dce5df;
            padding: 16px 0;
        }

        .fte-temporal strong {
            margin-right: auto;
        }

        .fte-temporal b {
            margin-left: 5px;
            color: #146d62;
        }

        .fte-note {
            font-size: 11px;
            color: #60777e;
            margin: 12px 0 0;
        }

        @media (max-width: 1050px) {
            .fte-controls {
                grid-template-columns: 1fr 1fr;
            }
        }

        @media (max-width: 850px) {
            .fte-grid {
                grid-template-columns: 1fr;
            }
        }
    `;

    document.head.appendChild(style);
})();