"""Normal generated hardware's ST7 deployment; no ML/device imports here."""
import importlib.util
from pathlib import Path

MODEL_ID = 'st7-local-cnn-n2-20261102'
MODEL_NAME = 'Local CNN ensemble N2'
INSTRUMENTS = ('ride', 'hihat', 'snare', 'bass')


def cnn_command(root, device='pipewire', instruments=INSTRUMENTS):
    root = Path(root).resolve()
    instruments = tuple(instruments)
    if set(instruments) != set(INSTRUMENTS) or len(instruments) != 4:
        raise RuntimeError('Local CNN hardware deployment requires all four instrument channels')
    files = [root/'.venv/bin/python', root/'st7_cnn/deployment.py', root/'st7_cnn/listener.py']
    for path in files:
        if not path.is_file():
            raise RuntimeError(f'{MODEL_NAME} is incomplete; missing {path}')
    spec = importlib.util.spec_from_file_location('x5_st7_cnn_deployment', files[1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    identity = module.verify(root)
    if identity['model_id'] != MODEL_ID:
        raise RuntimeError('Unexpected ST7 Local CNN deployment identity')
    return [str(files[0]), '-m', 'st7_cnn.listener', '--device', device]
