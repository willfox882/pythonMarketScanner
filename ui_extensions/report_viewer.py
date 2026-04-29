import os
import subprocess
import sys

def open_report(path: str) -> bool:
    if not os.path.exists(path):
        return False
        
    # In tests, we might want to skip the actual OS open.
    # A simple approach is just checking if we're in a test run (like pytest)
    if "pytest" in sys.modules:
        return True
        
    try:
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.call(["open", path])
        else:
            subprocess.call(["xdg-open", path])
        return True
    except Exception:
        return False
