from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from threading import RLock

import json
import uuid
import webbrowser
import traceback

from analysis import (
    DATA,
    MODELS,
    PERIODS,
    run_investigation,
    transaction_details
)

from synthetic_lab import generate_graph


WEB = Path(__file__).resolve().parent / "web"

CACHE = OrderedDict()

LOCK = RLock()


def records(df):

    return json.loads(
        df.to_json(
            orient="records",
            force_ascii=False
        )
    )


def run(model, period, budget):

    key = (model, period, budget)

    with LOCK:

        for aid, item in CACHE.items():

            if item["key"] == key:

                CACHE.move_to_end(aid)

                return aid, item

        selections, summary = run_investigation(
            model,
            period,
            budget
        )

        aid = uuid.uuid4().hex

        item = {

            "key": key,
            "selections": selections,
            "summary": records(summary),
            "details": {},
            "graphs": {}

        }

        CACHE[aid] = item

        while len(CACHE) > 5:

            CACHE.popitem(last=False)

        return aid, item


def get_item(aid):

    if aid not in CACHE:

        raise ValueError(
            "Analiza više nije dostupna. Pokreni je ponovo."
        )

    return CACHE[aid]


def get_details(item, method):

    if method not in item["selections"]:

        raise ValueError(
            "Metoda nije dostupna za ovaj model."
        )

    if method not in item["details"]:

        details = transaction_details(
            item["selections"][method],
            item["key"][0]
        )

        item["details"][method] = details

    return item["details"][method]


class Handler(BaseHTTPRequestHandler):

    def send_data(
        self,
        data,
        content_type="application/json; charset=utf-8",
        status=200
    ):

        if not isinstance(data, bytes):

            data = json.dumps(
                data,
                ensure_ascii=False,
                allow_nan=False
            ).encode("utf-8")

        self.send_response(status)

        self.send_header(
            "Content-Type",
            content_type
        )

        self.send_header(
            "Content-Length",
            str(len(data))
        )

        self.send_header(
            "Cache-Control",
            "no-store"
        )

        self.send_header(
            "X-Content-Type-Options",
            "nosniff"
        )

        self.end_headers()

        self.wfile.write(data)


    def do_GET(self):

        path = urlsplit(self.path)

        try:

            assets = {

                "/": (
                    "index.html",
                    "text/html"
                ),

                "/style.css": (
                    "style.css",
                    "text/css"
                ),

                "/app.js": (
                    "app.js",
                    "application/javascript"
                ),

                "/lab.js": (
                    "lab.js",
                    "application/javascript"
                ),

                "/lab.css": (
                    "lab.css",
                    "text/css"
                )

            }


            if path.path in assets:

                name, mime = assets[path.path]

                return self.send_data(

                    (WEB / name).read_bytes(),

                    mime + "; charset=utf-8"

                )


            if path.path == "/plotly.js":

                from plotly.offline import get_plotlyjs

                return self.send_data(

                    get_plotlyjs().encode(),

                    "application/javascript"

                )


            if path.path == "/api/options":

                return self.send_data({

                    "models": list(MODELS),

                    "periods": list(PERIODS),

                    "data_ready": DATA.is_dir()

                })


            if path.path == "/api/details":

                q = parse_qs(path.query)

                with LOCK:

                    item = get_item(
                        q.get("id", [""])[0]
                    )

                    df = get_details(
                        item,
                        q.get("method", [""])[0]
                    )

                    cols = [

                        c for c in (

                            "rank",
                            "tx_global",
                            "txId",
                            "step",
                            "score",
                            "logit",
                            "network_id",
                            "status"

                        )

                        if c in df

                    ]

                    return self.send_data({

                        "rows": records(df[cols])

                    })


            self.send_data(
                {"error": "Stranica nije pronađena."},
                status=404
            )


        except ValueError as exc:

            self.send_data(
                {"error": str(exc)},
                status=400
            )


        except Exception as exc:

            traceback.print_exc()

            self.send_data(
                {"error": str(exc)},
                status=500
            )


    def do_POST(self):

        try:

            if self.headers.get("Origin") not in (

                None,

                "http://127.0.0.1:8501",

                "http://localhost:8501"

            ):

                return self.send_data(
                    {"error": "Zahtjev nije dozvoljen."},
                    status=403
                )


            size = int(
                self.headers.get("Content-Length", "0")
            )

            if not 0 < size <= 16384:

                raise ValueError(
                    "Neispravan zahtjev."
                )


            body = json.loads(
                self.rfile.read(size)
            )


            if self.path == "/api/lab/generate":

                result = generate_graph(

                    pattern=body["pattern"],

                    size=int(body["size"]),

                    noise=float(body["noise"]),

                    seed=int(body["seed"])

                )

                return self.send_data(result)


            if self.path == "/api/analyze":

                model = body["model"]

                period = body["period"]

                budget = body["budget"]


                if (

                    model not in MODELS

                    or period not in PERIODS

                    or budget not in (100, 500, 1000)

                ):

                    raise ValueError(
                        "Provjeri postavke analize."
                    )


                aid, item = run(
                    model,
                    period,
                    budget
                )


                return self.send_data({

                    "id": aid,

                    "methods": list(item["selections"]),

                    "summary": item["summary"]

                })


            if self.path == "/api/network":

                from visualization import (
                    prepare_network,
                    focus_nodes,
                    draw_network
                )

                with LOCK:

                    item = get_item(body["id"])

                    method = body["method"]

                    gid = str(body["group"])

                    df = get_details(item, method)


                    if "network_id" not in df:

                        raise ValueError(
                            "Metoda nema mreže."
                        )


                    group = df[

                        df["network_id"].notna()

                        & (
                            df["network_id"].astype(str) == gid
                        )

                    ]


                    if group.empty or not gid:

                        raise ValueError(
                            "Grupa nije pronađena."
                        )


                    cache_key = (method, gid)


                    if cache_key not in item["graphs"]:

                        if len(item["graphs"]) >= 12:

                            item["graphs"].pop(
                                next(iter(item["graphs"]))
                            )


                        item["graphs"][cache_key] = (
                            prepare_network(group)
                        )


                    graph = item["graphs"][cache_key]

                    nodes = focus_nodes(graph)

                    root = next(

                        (

                            n for n in nodes

                            if str(n[1]) == str(
                                body.get("focus")
                            )

                        ),

                        nodes[0]

                    )


                    fig, n_tx, n_addr, n_edges = (
                        draw_network(graph, root)
                    )


                    return self.send_data({

                        "figure": json.loads(
                            fig.to_json()
                        ),

                        "focus": str(root[1]),

                        "nodes": [

                            {

                                "id": str(n[1]),

                                "label": graph.nodes[n]["txid"],

                                "score": graph.nodes[n]["score"],

                                "isolated": graph.degree(n) == 0

                            }

                            for n in nodes

                        ],

                        "tx": n_tx,

                        "addresses": n_addr,

                        "edges": n_edges,

                        "total": len(group)

                    })


            self.send_data(
                {"error": "Stranica nije pronađena."},
                status=404
            )


        except (ValueError, KeyError, TypeError) as exc:

            self.send_data(
                {"error": str(exc)},
                status=400
            )


        except Exception as exc:

            traceback.print_exc()

            self.send_data(
                {"error": str(exc)},
                status=500
            )


def main():

    url = "http://127.0.0.1:8501"

    server = HTTPServer(
        ("127.0.0.1", 8501),
        Handler
    )

    print(f"FinTrace: {url}")

    print("Zaustavi server koristeci Ctrl+C.")

    webbrowser.open(url)

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        pass

    finally:

        server.server_close()


if __name__ == "__main__":

    main()