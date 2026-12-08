#!/usr/bin/env python3
"""Optional helper to download and verify lightweight ONNX vision models into data/models/vision/."""
import argparse
import hashlib
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from app_paths import DATA

MODELS = {
    'ultraface': {
        'filename': 'ultraface_rfb_320.onnx',
        'url': 'https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/raw/master/models/onnx/version-RFB-320.onnx',
        'description': 'UltraFace-RFB-320 face detector (~1.2 MB, MIT license)',
    },
}


def download_model(name, target_dir):
    info = MODELS[name]
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / info['filename']
    tmp = dest.with_suffix('.tmp')
    print(f"Downloading {info['description']} -> {dest}")
    urllib.request.urlretrieve(info['url'], tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(dest)
    print(f'Saved {dest} ({dest.stat().st_size} bytes, sha256={digest})')
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=tuple(MODELS), default='ultraface')
    parser.add_argument('--dir', type=Path, default=DATA / 'models/vision')
    args = parser.parse_args()
    download_model(args.model, args.dir)


if __name__ == '__main__':
    main()
