import json
import platform
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import streamlit
from streamlit.testing.v1 import AppTest

from privaud.logs import get_structured_logger, log_structured_event

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
COLD_RUNS = 5
INTERACTIONS = 100
FIRST_RENDER_CODE = (
    "import sys;from streamlit.testing.v1 import AppTest;"
    "a=AppTest.from_file(sys.argv[1],default_timeout=120).run();"
    "sys.exit(1 if a.exception or a.error else 0)"
)

lg = get_structured_logger("privaud.app.measure")


def find_free_local_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def measure_server_start_seconds() -> float:
    n = find_free_local_port()
    u = f"http://127.0.0.1:{n}/_stcore/health"
    c = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.headless=true"]
    t0 = time.perf_counter()
    p = subprocess.Popen(  # noqa: S603
        [*c, f"--server.port={n}", "--server.address=127.0.0.1"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        while time.perf_counter() - t0 < 120:
            if p.poll() is not None:
                raise RuntimeError("streamlit server exited during startup")
            try:
                with urllib.request.urlopen(u, timeout=1) as r:
                    if r.status == 200:
                        return time.perf_counter() - t0
            except (urllib.error.URLError, OSError):
                time.sleep(0.02)
        raise TimeoutError("streamlit server did not become healthy")
    finally:
        p.terminate()
        p.wait(timeout=30)


def measure_first_render_seconds() -> float:
    t0 = time.perf_counter()
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", FIRST_RENDER_CODE, str(APP)],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return time.perf_counter() - t0


def time_app_rerun_ms(at: AppTest) -> float:
    t0 = time.perf_counter()
    at.run()
    v = 1000 * (time.perf_counter() - t0)
    if at.exception or at.error:
        raise RuntimeError("app failed during measurement")
    return v


def summarise_latency_ms(v: list[float]) -> dict[str, float]:
    return {
        "n": len(v),
        "median": round(statistics.median(v), 1),
        "p95": round(float(np.percentile(v, 95)), 1),
        "max": round(max(v), 1),
    }


def summarise_seconds(v: list[float]) -> dict[str, float]:
    return {
        "n": len(v),
        "median": round(statistics.median(v), 2),
        "min": round(min(v), 2),
        "max": round(max(v), 2),
    }


def measure_interactions() -> dict[str, dict[str, float]]:
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    es = ["5", "1", "0.5", "inf"]
    rs, ds, bs = [], [], []
    for i in range(INTERACTIONS):
        at.selectbox(key="record_id").set_value(i + 2)
        rs.append(time_app_rerun_ms(at))
        at.select_slider(key="epsilon").set_value(es[i % 4])
        ds.append(time_app_rerun_ms(at))
        at.button[0].click()
        bs.append(time_app_rerun_ms(at))
    return {
        "change_record": summarise_latency_ms(rs),
        "change_epsilon": summarise_latency_ms(ds),
        "reveal_answer": summarise_latency_ms(bs),
    }


def main() -> None:
    o = {
        "cold_start_seconds": {
            "server_healthy": summarise_seconds(
                [measure_server_start_seconds() for _ in range(COLD_RUNS)]
            ),
            "new_process_to_first_render": summarise_seconds(
                [measure_first_render_seconds() for _ in range(COLD_RUNS)]
            ),
        },
        "interaction_latency_ms": measure_interactions(),
        "environment": {
            "python": platform.python_version(),
            "streamlit": streamlit.__version__,
            "system": platform.system(),
        },
        "notes": "Local machine. Server-side script time via streamlit AppTest; excludes network "
        "and browser drawing. Cold runs use new processes with a warm disk cache.",
    }
    p = ROOT / "results" / "summary" / "app_metrics.json"
    p.write_text(json.dumps(o, indent=2) + "\n", encoding="utf-8", newline="\n")
    log_structured_event(lg, "app_metrics_written", path=str(p))


if __name__ == "__main__":
    main()
