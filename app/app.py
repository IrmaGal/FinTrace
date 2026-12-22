"""Entry point for the local FinTrace application."""
import json
import traceback
import webbrowser
from http.server import HTTPServer
from urllib.parse import urlsplit

from server import Handler, WEB, DATA, MODELS, PERIODS
from check_ready import missing_historical_files

ASSETS = (
    "network_lab.js",
    "network_benchmark.js",
    "model_evaluation.js"
)

class LabHandler(Handler):
    def do_GET(self):
        path = urlsplit(self.path).path

        if path == "/api/options":
            return self.send_data({
                "models": list(MODELS),
                "periods": list(PERIODS),
                "data_ready": not missing_historical_files()
            })

        if path == "/api/model-evaluation":
            try:
                from model_evaluation import evaluate_models

                return self.send_data(evaluate_models(DATA))

            except (ValueError, FileNotFoundError, KeyError) as exc:
                return self.send_data(
                    {"error": str(exc)},
                    status=400
                )

            except Exception as exc:
                traceback.print_exc()

                return self.send_data(
                    {"error": str(exc)},
                    status=500
                )

        if path[1:] in ASSETS:
            return self.send_data(
                (WEB / path[1:]).read_bytes(),
                "application/javascript; charset=utf-8"
            )

        if path == "/":
            html = (WEB / "index.html").read_text(
                encoding="utf-8"
            )

            scripts = "\n".join(
                f'<script src="/{name}" defer></script>'
                for name in ASSETS
            )

            html = html.replace(
                "</body>",
                scripts + "\n</body>",
                1
            )

            return self.send_data(
                html.encode("utf-8"),
                "text/html; charset=utf-8"
            )

        return super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path

        if path not in (
            "/api/lab/network",
            "/api/lab/benchmark"
        ):
            return super().do_POST()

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

            if not 0 < size <= 4096:
                raise ValueError("Neispravan zahtjev.")

            body = json.loads(self.rfile.read(size))

            if path == "/api/lab/benchmark":
                from network_benchmark import run_network_benchmark

                result = run_network_benchmark(
                    body["budget"],
                    body["signal"]
                )

            else:
                from network_lab import run_network_lab

                result = run_network_lab(
                    body["seed"],
                    body["budget"],
                    body["signal"]
                )

            return self.send_data(result)

        except (ValueError, TypeError, KeyError) as exc:
            return self.send_data(
                {"error": str(exc)},
                status=400
            )

        except Exception as exc:
            traceback.print_exc()

            return self.send_data(
                {"error": str(exc)},
                status=500
            )

def main():
    url = "http://127.0.0.1:8501"

    http = HTTPServer(
        ("127.0.0.1", 8501),
        LabHandler
    )

    print(f"FinTrace: {url}")
    print("Zaustavi server pomoci Ctrl+C.")

    webbrowser.open(url)

    try:
        http.serve_forever()

    except KeyboardInterrupt:
        pass

    finally:
        http.server_close()

if __name__ == "__main__":
    main()