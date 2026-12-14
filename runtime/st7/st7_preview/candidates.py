"""Four negative-retrained candidates, with hash-pinned weights and runtime."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / 'experiments/negatives_20261102_verified'
DEFAULT = 'conservative_consensus'
CANDIDATES = {
    DEFAULT: ('Conservative consensus N2', 'New negatives + hi-hat verification · precision first · up to 850 ms buffering'),
    'gated_ensemble_hatv4': ('Guarded ensemble + verified hi-hat N2', 'New negative training · up to 700 ms audio buffering'),
    'gated_single_hatv4': ('Single CNN + verified hi-hat N2', 'New negative training · lower CPU · up to 700 ms buffering'),
    'gated_ensemble': ('Local CNN ensemble N2', 'New negative training · smallest · up to 521 ms buffering'),
}


def bundle_path(candidate):
    if candidate not in CANDIDATES:
        raise ValueError('Unknown candidate: ' + str(candidate))
    if candidate == DEFAULT:
        return EXPERIMENT / 'conservative/bundle.json'
    return EXPERIMENT / 'phase2/finalists' / f'{candidate}.json'


def load_detector(candidate):
    """Only call in the inference child, not Tk or the audio callback."""
    bundle = bundle_path(candidate)
    if candidate == DEFAULT:
        expected = json.loads((EXPERIMENT/'conservative/selection_frozen.json').read_text())['bundle_sha256']
    else:
        expected = json.loads((EXPERIMENT/'phase2/selection_frozen.json').read_text())['bundles'][candidate]
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != expected:
        raise ValueError('Candidate bundle changed since the experiment freeze: ' + str(bundle))
    frozen = json.loads((EXPERIMENT/'selection_frozen.json').read_text())
    for name, expected_source in frozen['runtime_sources'].items():
        if hashlib.sha256((EXPERIMENT/name).read_bytes()).hexdigest() != expected_source:
            raise ValueError('Candidate runtime changed since freeze: ' + name)
    sys.path.insert(0, str(EXPERIMENT))
    if candidate == DEFAULT:
        from conservative_runtime import ConservativeDetector
        return ConservativeDetector(bundle)
    from guarded_runtime import GuardedDetector
    return GuardedDetector(bundle)
