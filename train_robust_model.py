"""Train an isolated candidate using frozen local splits and held-out public users."""
import json
from pathlib import Path
from datetime import datetime
import numpy as np
from dataset import SIGNS, validate

ROOT = Path(__file__).resolve().parent


def augment(x, rng):
    result = x.copy().reshape(-1, 30, 2, 21, 3)
    for sample in result:
        visible = np.any(sample != 0, axis=(-1, -2))
        theta = rng.uniform(-.12, .12)
        rotation = np.array([[np.cos(theta), -np.sin(theta)],
                             [np.sin(theta), np.cos(theta)]], np.float32)
        xy = (sample[..., :2] - .5) @ rotation.T
        scale = rng.uniform(.85, 1.15)
        sample[..., :2] = xy * scale + .5 + rng.uniform(-.04, .04, (2,))
        sample[..., 2] *= scale
        # MediaPipe wrist z is approximately zero by definition. Adding noise
        # there creates a fake depth trajectory amplified by standardization.
        sample[..., :2] += rng.normal(0, .0015, sample[..., :2].shape).astype(np.float32)
        sample *= visible[..., None, None]
        indices = np.rint(np.linspace(rng.uniform(0, 3), rng.uniform(26, 29), 30)).astype(int)
        sample[:] = sample[indices]
    return result.reshape(-1, 30, 126)


def metrics(model, records):
    if not records:
        return {"count": 0}
    x = np.stack([np.load(ROOT / r["path"], allow_pickle=False) for r in records])
    y = np.array([SIGNS.index(r["label"]) for r in records])
    probs = np.asarray(model(x, training=False))
    conf = np.zeros((len(SIGNS), len(SIGNS)), int)
    np.add.at(conf, (y, probs.argmax(1)), 1)
    return dict(count=len(y), correct=int((probs.argmax(1) == y).sum()),
                accuracy=float(np.mean(probs.argmax(1) == y)), confusion_matrix=conf.tolist(),
                per_class={s: {"tested": int(conf[i].sum()), "correct": int(conf[i, i])}
                           for i, s in enumerate(SIGNS)},
                mean_top_score=float(probs.max(1).mean()))


def main():
    import tensorflow as tf
    from robust_features import CanonicalHandFeatures
    tf.keras.utils.set_random_seed(123)
    baseline_dir = ROOT / "models/15_signs"
    baseline_report = json.loads((baseline_dir / "report.json").read_text())
    public = json.loads((ROOT / "data/external/manifest.json").read_text())
    records = {key: [] for key in ("train", "validation", "test")}
    for split, files in baseline_report["split"].items():
        for f in files:
            records[split].append(dict(path=f, label=Path(f).parent.name, source="local", group="local/session_unknown"))
    for e in public:
        group = e["signer_group"]
        split = ("test" if group in {"ISL500/User014", "ISL500/User015"} else
                 "validation" if group == "ISL500/User013" else "train")
        records[split].append(dict(path=e["feature_path"], label=e["label"], source=e["dataset"], group=group))
    for group in {r['group'] for r in records['test'] if r['source']=='ISL500'}:
        assert all(r['group']!=group for r in records['train']+records['validation'])
    def arrays(split):
        x = np.stack([np.load(ROOT / r["path"], allow_pickle=False) for r in records[split]])
        for a in x:
            validate(a)
        return x.astype(np.float32), np.array([SIGNS.index(r["label"]) for r in records[split]])
    train_x, train_y = arrays("train")
    val_x, val_y = arrays("validation")
    rng = np.random.default_rng(123)
    x = np.concatenate([train_x, augment(train_x, rng), augment(train_x, rng)])
    y = np.tile(train_y, 3)
    feature_layer = CanonicalHandFeatures()
    normalization = tf.keras.layers.Normalization(axis=-1)
    normalization.adapt(np.asarray(feature_layer(train_x)))
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(30, 126)), feature_layer, normalization,
        tf.keras.layers.Conv1D(48, 3, padding="same", activation="relu"),
        tf.keras.layers.Bidirectional(tf.keras.layers.GRU(48)),
        tf.keras.layers.Dropout(.35), tf.keras.layers.Dense(48, activation="relu"),
        tf.keras.layers.Dense(len(SIGNS), activation="softmax")])
    model.compile(optimizer=tf.keras.optimizers.Adam(.0007),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    counts = np.bincount(y, minlength=len(SIGNS))
    weights = {i: len(y) / (len(SIGNS) * n) for i, n in enumerate(counts)}
    # Both local and public validation matter; do not let the larger local set dominate.
    is_public = np.array([r['source']!='local' for r in records['validation']])
    val_weights = np.where(is_public, len(val_y)/(2*max(is_public.sum(),1)),
                           len(val_y)/(2*max((~is_public).sum(),1)))
    print("Original clip counts:", {k:len(v) for k,v in records.items()}, flush=True)
    history = model.fit(x, y, batch_size=24, epochs=100,
        class_weight=weights, validation_data=(val_x,val_y,val_weights),
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=14, restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",patience=6,factor=.5,min_lr=1e-5)],verbose=2)
    output = ROOT / "models" / datetime.now().strftime("robust_%Y%m%d_%H%M%S")
    output.mkdir()
    model.save(output / "isl_lstm.keras")
    from recognize import load_run
    baseline, _ = load_run(baseline_dir)
    groups = {"local_test": [r for r in records['test'] if r['source']=='local'],
              "public_new_users_test": [r for r in records['test'] if r['source']=='ISL500']}
    evaluation = {key:dict(baseline=metrics(baseline, value), candidate=metrics(model, value))
                  for key,value in groups.items()}
    report = dict(labels=SIGNS,input_shape=[30,126],feature_preprocessing="embedded CanonicalHandFeatures v1",
        architecture="Conv1D(48)+Bidirectional GRU(48)+Dense(48)",
        feature_order="Left xyz (63), Right xyz (63); mirrored camera; missing hand = zeros",
        evaluation=evaluation,split={k:[r['path'] for r in v] for k,v in records.items()},
        split_manifest=records,history=history.history,seed=123,
        limitation="Public held-out users cover only available ISL500 classes; local split is not signer-independent. SLEEP and NO_SIGN have no public examples. Real users must retest.")
    (output / 'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print("CANDIDATE",output,flush=True)
    print(json.dumps(evaluation,indent=2),flush=True)


if __name__ == "__main__":
    main()
