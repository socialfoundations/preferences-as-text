"""A local HTTP server for the tests of the API backend. Standard library only: scripts that tests run in a
subprocess import it too."""
import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def serve(respond, *, daemon_threads=False):
    """Start a server on 127.0.0.1 that answers each POST with `respond(body)`: (HTTP status, a body as JSON), or None
    to send nothing. Returns (its API root, the server)."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            answer = respond(self.rfile.read(int(self.headers["Content-Length"])))
            if answer is None:
                return
            data = json.dumps(answer[1]).encode()
            with contextlib.suppress(OSError):  # the client gave up (its timeout)
                self.send_response(answer[0])
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = daemon_threads
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}/v1", server
