"""Read-only access to the approved sibling model and calibration."""
import json
import os
from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
X5 = Path(os.environ.get('DT1_X5_ROOT', ROOT.parent / 'X5')).resolve()
Y2 = Path(os.environ.get('DT1_Y2_ROOT', ROOT.parent / 'Y2')).resolve()
SDK = Path(os.environ.get('DT1_ORBBEC_SDK', '/home/jason/Applications/Gemini2/sdk')).resolve()


def sibling_paths():
    # Imports below are offline modules only, never X5 launchers/controllers.
    sys.dont_write_bytecode = True
    for path in (X5, Y2):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def load_calibration(path=None):
    # X5 uses system NumPy/SciPy; Y2 uses NumPy 2. Keep those ABIs separate.
    # This invokes ONLY X5's offline validation, not any camera/arm launcher.
    script = '''import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from drum_planner.common import calibration, DEFAULT_CALIBRATION
from camera_calibration.core import digest
p=Path(sys.argv[2] or DEFAULT_CALIBRATION).resolve()
print(json.dumps(dict(value=calibration(p),path=str(p),sha256=digest(p))))
'''
    result = subprocess.run(['/usr/bin/python3', '-B', '-c', script, str(X5), str(path or '')],
                            capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise ValueError('X5 offline calibration validation failed:\n'+result.stderr)
    data = json.loads(result.stdout)
    return data['value'], Path(data['path']), data['sha256']
