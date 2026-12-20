"""Evaluate untouched clips separately; this is not continuous live accuracy."""
import argparse
import json
from pathlib import Path
import numpy as np
from dataset import validate
from recognize import load_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    model, report = load_run(args.model_dir)
    samples, actual = [], []
    for i, label in enumerate(report['labels']):
        for path in sorted((args.data / label).glob('*.npy')):
            sequence = np.load(path, allow_pickle=False).astype(np.float32)
            validate(sequence)
            samples.append(sequence)
            actual.append(i)
    if not samples:
        parser.error("No matching recordings found")
    probs = np.asarray(model(np.stack(samples), training=False))
    pred = probs.argmax(1)
    actual = np.array(actual)
    result = {'count':len(actual),'correct':int((pred==actual).sum()),
              'accuracy':float((pred==actual).mean()),
              'classes':{}}
    for i, label in enumerate(report['labels']):
        which = actual == i
        result['classes'][label] = {'tested':int(which.sum()),
            'correct':int((pred[which]==i).sum()),
            'wrong_as':[report['labels'][j] for j in pred[which] if j != i]}
    print(json.dumps(result,indent=2))
    print("Clip top-1 accuracy only; speech confirmation and continuous false positives are not evaluated.")


if __name__ == '__main__':
    main()
