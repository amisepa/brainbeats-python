"""datasets - BrainBeats' sample recordings, for the tutorial.

fetch_sample(name) returns the path of one of the sample datasets of the MATLAB
plugin (EEGLAB .set files, in its sample_data folder on GitHub), downloading it
once into a local folder:

    sub-047_rest.set              63-channel EEG, ECG and PPG at rest, eyes open, 5 min
                                  (ds003838; a clear heartbeat-evoked response), 21 MB
    dataset.set                   the same kind of recording, 4 min, with added
                                  artifacts, 15 MB
    sub-022_ses-2_meditation.set  ECG and respiration of a meditator: 5 min of rest,
                                  then 5 min of slow breathing (ds008836, CC0), 4 MB

The folder is `folder`, else the environment variable BRAINBEATS_DATA, else
~/brainbeats_data. A file already there is not downloaded again (so
BRAINBEATS_DATA can point at the sample_data folder of a BrainBeats clone).
Load the files with eegprep (pip install "brainbeats[hep]"):
eegprep.pop_loadset(fetch_sample('sub-047_rest.set')).
"""
from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path

__all__ = ['fetch_sample', 'SAMPLES']

URL = 'https://raw.githubusercontent.com/amisepa/BrainBeats/main/sample_data/'
SAMPLES = {'sub-047_rest.set': 21070632, 'dataset.set': 15045752,
           'sub-022_ses-2_meditation.set': 4225376}


def fetch_sample(name, folder=None, verbose=True):
    """Path of the sample dataset `name` (see the module help), downloaded
    from the BrainBeats GitHub repository the first time."""
    if name not in SAMPLES:
        raise ValueError(f"Unknown sample dataset '{name}': {', '.join(SAMPLES)}.")
    folder = Path(folder or os.environ.get('BRAINBEATS_DATA') or Path.home() / 'brainbeats_data')
    path = folder / name
    if path.is_file():
        return str(path)
    folder.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f'Downloading {name} ({SAMPLES[name] / 1e6:.0f} MB) into {folder}...')
    tmp = path.with_suffix(path.suffix + '.part')
    with urllib.request.urlopen(URL + name, timeout=60) as r, open(tmp, 'wb') as f:
        shutil.copyfileobj(r, f)
    if tmp.stat().st_size != SAMPLES[name]:
        size = tmp.stat().st_size
        tmp.unlink()
        raise OSError(f'{name}: downloaded {size} bytes, expected {SAMPLES[name]}.')
    tmp.replace(path)
    return str(path)
