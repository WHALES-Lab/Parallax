"""Validate bridge focus and labels against the installed Gephi Java API, headless.

Run after: python network/gephi_bridge_plugin/build_install.py --build-only
"""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from network.gephi_paths import resolve_gephi_app, gephi_runtime_root


def main():
    app = resolve_gephi_app()
    bridge = ROOT / "network/gephi_bridge_plugin/build/org-borrowedsurface-gephi-bridge.jar"
    if not app or not bridge.exists():
        raise SystemExit("Install Gephi and build the bridge before running this validation.")
    with tempfile.TemporaryDirectory() as directory:
        jars = sorted(gephi_runtime_root(app).rglob("*.jar"))
        classpath = os.pathsep.join(map(str, [bridge, *jars, directory]))
        subprocess.run(["javac", "--release", "17", "-proc:none", "-cp", classpath, "-d", directory,
                        str(ROOT / "network/gephi_bridge_plugin/tests/FocusHarness.java")], check=True)
        subprocess.run(["java", "-Djava.awt.headless=true", "-cp", classpath, "FocusHarness", directory], check=True)


if __name__ == "__main__":
    main()
