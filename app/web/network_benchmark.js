(() => {
    "use strict";

    const root = document.getElementById("ft-network-lab");
    if (!root) return;

    const names = {
        score: "Score-only",
        leiden: "Leiden",
        fintrace: "FinTrace F3"
    };

    const percent = value =>
        (100 * value).toFixed(1).replace(".", ",") + "%";

    const points = value =>
        (100 * value).toFixed(1).replace(".", ",");

    const dialog = document.createElement("dialog");
    dialog.id = "ft-benchmark";
    dialog.setAttribute("aria-labelledby", "ft-benchmark-title");

    dialog.innerHTML = `
        <header class="ftb-header">
            <div>
                <h2 id="ft-benchmark-title">Serijsko testiranje</h2>
                <p>100 sintetičkih grafova za svaku metodu</p>
            </div>
            <button type="button"
                    class="ftb-close"
                    aria-label="Zatvori">×</button>
        </header>

        <form class="ftb-controls">
            <label>
                Budžet pregleda
                <select name="budget">
                    <option value="6">6 transakcija</option>
                    <option value="12" selected>12 transakcija</option>
                    <option value="18">18 transakcija</option>
                </select>
            </label>

            <label>
                Pojačani signal po mreži
                <select name="signal">
                    <option value="2">2 od 6</option>
                    <option value="4" selected>4 od 6</option>
                    <option value="6">6 od 6</option>
                </select>
            </label>

            <button type="submit" class="ftb-run">
                Pokreni testiranje
            </button>
        </form>

        <div class="ftb-status"
             role="status"
             aria-live="polite"></div>

        <div class="ftb-results" hidden></div>

        <p class="ftb-note">
            Metode koriste jednake grafove i budžet.
            Skorovi su simulirani, a embeddingi identični.
        </p>
    `;

    document.body.appendChild(dialog);

    const form = dialog.querySelector("form");
    const budget = form.elements.budget;
    const signal = form.elements.signal;
    const run = form.querySelector("button");
    const status = dialog.querySelector(".ftb-status");
    const results = dialog.querySelector(".ftb-results");

    let busy = false;
    let initialized = false;

    function clearResults() {
        results.hidden = true;
        results.innerHTML = "";
        status.textContent = "Odaberi uslove i pokreni testiranje.";
        status.classList.remove("error");
    }

    function openBenchmark() {
        if (!initialized) {
            const currentBudget = root.querySelector(
                '[data-action="budget"].active'
            );

            const currentSignal = root.querySelector(
                '[data-action="signal"].active'
            );

            if (currentBudget) {
                budget.value = currentBudget.dataset.value;
            }

            if (currentSignal) {
                signal.value = currentSignal.dataset.value;
            }

            clearResults();
            initialized = true;
        }

        if (!dialog.open) {
            dialog.showModal();
        }
    }

    function addButton() {
        const header = root.querySelector(".ftlab-header");

        if (!header || header.querySelector(".ftb-open")) {
            return;
        }

        const actions = document.createElement("div");
        actions.className = "ftb-actions";

        const button = document.createElement("button");
        button.type = "button";
        button.className = "ftb-open";
        button.textContent = "Serijsko testiranje";

        button.addEventListener("click", openBenchmark);
        actions.appendChild(button);

        const helpButton = header.querySelector("[data-help]");

        if (helpButton) {
            actions.appendChild(helpButton);
        }

        header.appendChild(actions);
    }

    new MutationObserver(addButton).observe(root, {
        childList: true,
        subtree: true
    });

    addButton();

    function bar(value, type) {
        return `
            <div class="ftb-metric">
                <strong>${percent(value)}</strong>
                <div class="ftb-track" aria-hidden="true">
                    <span class="${type}"
                          style="width:${100 * value}%">
                    </span>
                </div>
            </div>
        `;
    }

    function render(data) {
        results.innerHTML = `
            <table>
                <thead>
                    <tr>
                        <th scope="col">Metoda</th>
                        <th scope="col">Transakcije</th>
                        <th scope="col">Veze</th>
                        <th scope="col">
                            Prvo mjesto<br>po vezama
                        </th>
                    </tr>
                </thead>

                <tbody>
                    ${data.methods.map(row => `
                        <tr>
                            <th scope="row">
                                ${names[row.id]}
                            </th>

                            <td>
                                ${bar(row.node_mean, "nodes")}
                            </td>

                            <td>
                                ${bar(row.edge_mean, "edges")}
                                <small>
                                    SD ${points(row.edge_std)} p. p.
                                </small>
                            </td>

                            <td>
                                <strong>${row.wins}</strong> samostalno
                                <small>${row.ties} izjednačeno</small>
                            </td>
                        </tr>
                    `).join("")}
                </tbody>
            </table>

            <p class="ftb-explanation">
                Transakcije i veze: prosječna pokrivenost
                referentnih mreža. SD je standardna devijacija
                pokrivenosti veza u postotnim poenima.
                Manja SD znači stabilnije rezultate, ali
                ne nužno bolje.
            </p>
        `;

        results.hidden = false;
    }

    dialog.querySelector(".ftb-close").addEventListener(
        "click",
        () => dialog.close()
    );

    budget.addEventListener("change", clearResults);
    signal.addEventListener("change", clearResults);

    form.addEventListener("submit", async event => {
        event.preventDefault();

        if (busy) return;

        clearResults();
        busy = true;

        budget.disabled = true;
        signal.disabled = true;
        run.disabled = true;

        run.textContent = "Testiranje...";
        status.textContent =
            "Pokretanje metoda na 100 grafova. Sačekaj rezultate.";

        try {
            const data = await api("/api/lab/benchmark", {
                budget: Number(budget.value),
                signal: Number(signal.value)
            });

            render(data);

            status.textContent =
                `${data.count} grafova · ` +
                `${data.budget} transakcija po grafu · ` +
                `signal ${data.signal}/6`;

        } catch (error) {
            status.textContent = "Greška: " + error.message;
            status.classList.add("error");

        } finally {
            busy = false;

            budget.disabled = false;
            signal.disabled = false;
            run.disabled = false;

            run.textContent = "Pokreni testiranje";
        }
    });

    const style = document.createElement("style");

    style.textContent = `
        .ftb-actions {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }

        .ftb-open,
        .ftb-run {
            background: #146d62;
            color: white;
            border: 1px solid #146d62;
            border-radius: 6px;
            padding: 8px 13px;
            font-size: 13px;
            font-weight: 600;
        }

        .ftb-open:hover,
        .ftb-run:hover {
            background: #10594f;
        }

        #ft-benchmark {
            width: min(820px, calc(100vw - 32px));
            max-width: none;
            max-height: calc(100dvh - 32px);
            padding: 24px;
            border: 1px solid #dce5df;
            border-radius: 12px;
            background: white;
            color: #182e38;
            font-size: 13px;
        }

        #ft-benchmark::backdrop {
            background: #172d3670;
        }

        .ftb-header {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 16px;
            margin-bottom: 20px;
        }

        .ftb-header h2 {
            font-size: 23px;
            margin: 0;
            line-height: 1.2;
        }

        .ftb-header p {
            margin: 5px 0 0;
            color: #60777e;
        }

        .ftb-close {
            background: none;
            color: #60777e;
            font-size: 25px;
            line-height: 1;
            padding: 4px 8px;
        }

        .ftb-controls {
            display: grid;
            grid-template-columns: 1fr 1fr auto;
            gap: 12px;
            align-items: end;
            padding-bottom: 18px;
            border-bottom: 1px solid #e4ebe7;
        }

        .ftb-controls label {
            display: grid;
            gap: 5px;
            color: #526e71;
            font-size: 12px;
        }

        .ftb-controls select {
            width: 100%;
            min-width: 0;
            border: 1px solid #dce5df;
            border-radius: 6px;
            background: #f5f7f5;
            color: #182e38;
            padding: 8px 10px;
            font-size: 13px;
        }

        .ftb-run {
            min-height: 36px;
            white-space: nowrap;
        }

        .ftb-status {
            margin: 14px 0;
            color: #60777e;
        }

        .ftb-status.error {
            color: #9c4534;
            padding: 8px;
        }

        .ftb-results table {
            width: 100%;
            border-collapse: collapse;
            table-layout: fixed;
        }

        .ftb-results th,
        .ftb-results td {
            text-align: left;
            vertical-align: middle;
            padding: 13px 9px;
            border-bottom: 1px solid #e4ebe7;
            overflow-wrap: anywhere;
        }

        .ftb-results thead th {
            font-weight: 500;
            color: #60777e;
            font-size: 12px;
        }

        .ftb-results tbody th {
            font-weight: 650;
        }

        .ftb-results strong {
            font-weight: 650;
            font-variant-numeric: tabular-nums;
        }

        .ftb-results small {
            display: block;
            color: #60777e;
            margin-top: 5px;
            font-size: 11px;
        }

        .ftb-metric {
            display: grid;
            gap: 6px;
        }

        .ftb-track {
            height: 6px;
            background: #eaf0ec;
            border-radius: 4px;
            overflow: hidden;
        }

        .ftb-track span {
            display: block;
            height: 100%;
            border-radius: 4px;
        }

        .ftb-track .nodes {
            background: #91b7a8;
        }

        .ftb-track .edges {
            background: #146d62;
        }

        .ftb-explanation,
        .ftb-note {
            font-size: 11px;
            color: #60777e;
            line-height: 1.5;
        }

        .ftb-explanation {
            margin: 13px 0 0;
        }

        .ftb-note {
            margin: 10px 0 0;
        }

        @media (max-width: 600px) {
            #ft-benchmark {
                padding: 16px;
            }

            .ftb-controls {
                grid-template-columns: 1fr 1fr;
            }

            .ftb-run {
                grid-column: 1 / -1;
            }

            .ftb-results th,
            .ftb-results td {
                padding: 10px 4px;
            }

            .ftb-results thead th {
                font-size: 10px;
            }

            .ftb-results table {
                font-size: 11px;
            }
        }
    `;

    document.head.appendChild(style);
})();