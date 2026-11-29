"""
Single-Click Launcher for the SAR Flood Inundation & Uncertainty Web Dashboard.
Starts the local server and automatically launches the web interface in your default browser.
"""

import sys
import webbrowser
import threading
import time
from pathlib import Path

# Add current folder to sys.path
REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from dashboard.app import main as start_server


def open_browser():
    time.sleep(1.2)
    url = "http://localhost:8501"
    print(f"--> Opening web browser to: {url}")
    webbrowser.open(url)


if __name__ == "__main__":
    threading.Thread(target=open_browser, daemon=True).start()
    try:
        start_server()
    except KeyboardInterrupt:
        print("\n[Dashboard] Server shut down gracefully.")
