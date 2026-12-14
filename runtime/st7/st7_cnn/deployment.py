"""Standard-library-only identity/preflight for X5's four-output CNN bundle."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = Path('experiments/negatives_20261102_verified')
CANDIDATE = 'gated_ensemble'
MODEL_ID = 'st7-local-cnn-n2-20261102'
MODEL_NAME = 'Local CNN ensemble N2'
SELECTION_SHA256 = 'a1be15df787502db9f9598de584f8dc5445a53dbebeffdf9680882b232228c80'
BUNDLE = Path('phase2/finalists/gated_ensemble.json')
LABELS = dict(ride='cymbal_hit', hihat='hihat_close', snare='snare_hit', bass='bass_hit')
SAMPLE_RATE = 16000
MAX_AUDIO_DELAY_SECONDS = .521


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def verify(root=ROOT):
    """Fail closed; never search for another experiment, model or normality file."""
    root = Path(root).resolve()
    experiment = root / EXPERIMENT
    checked = {}

    def check(path, expected):
        if not path.is_file():
            raise RuntimeError(f'{MODEL_NAME} is incomplete; missing {path}')
        if digest(path) != expected:
            raise RuntimeError(f'{MODEL_NAME} checksum mismatch: {path}')
        checked[str(path.relative_to(root))] = expected

    selection = experiment / 'selection_frozen.json'
    check(selection, SELECTION_SHA256)
    frozen = json.loads(selection.read_text())
    check(experiment / BUNDLE, frozen['bundles'][CANDIDATE])
    bundle = json.loads((experiment / BUNDLE).read_text())
    if bundle['legacy_hat'] or bundle['source_model_sha256']:
        raise RuntimeError('Local CNN deployment must not load specialist/legacy weights')
    base = experiment / bundle['base_bundle']
    check(base, bundle['base_bundle_sha256'])
    cnn = json.loads(base.read_text())
    if {m['instrument']: m['label'] for m in cnn['registry'] if m['role'] == 'onset'} != LABELS:
        raise RuntimeError('Local CNN must provide exactly ride, full hi-hat, snare and bass')
    if len(cnn['members']) != 2:
        raise RuntimeError('Local CNN ensemble requires its two frozen CNN members')
    for member in cnn['members']:
        check(experiment / member, cnn['member_sha256'][member])
    for name, expected in frozen['runtime_sources'].items():
        # The conservative specialist adapter is not part of this deployment.
        if name != 'conservative_runtime.py':
            check(experiment / name, expected)
    return dict(model_id=MODEL_ID, model_name=MODEL_NAME, candidate=CANDIDATE,
                bundle=str(experiment / BUNDLE), artifacts=checked,
                instruments=LABELS, normality_enabled=False,
                maximum_audio_delay_seconds=MAX_AUDIO_DELAY_SECONDS)


def load_detector():
    identity = verify()
    experiment = ROOT / EXPERIMENT
    # The frozen experiment uses local module names. Never mix experiment
    # implementations in a long-lived interpreter; the listener is isolated.
    for name in ('common', 'networks', 'features', 'features_hybrid', 'runtime',
                 'guarded_runtime', 'final_gate', 'adaptive_gate', 'transient_gate'):
        module = sys.modules.get(name)
        if module is not None and Path(getattr(module, '__file__', '')).resolve().parent != experiment:
            raise RuntimeError('Another experiment runtime is already loaded: ' + name)
    sys.path.insert(0, str(experiment))
    from guarded_runtime import GuardedDetector
    detector = GuardedDetector(identity['bundle'])
    if detector.legacy is not None or detector.neural.semantic is not None:
        raise RuntimeError('Local CNN unexpectedly loaded a specialist encoder')
    return detector
