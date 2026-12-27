"""Checks that need a pretrained network. PyTorch is optional: the app runs without it."""
import numpy as np
from PIL import Image

from engine.image_core import classes_of, stratum, to_rgb_image

BATCH = 32
_model = None


def _load():
    global _model
    if _model is None:
        try:
            import torch
            import torchvision
        except ImportError:
            raise ValueError("this check needs PyTorch: pip install -r requirements-extra.txt") from None
        try:
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            network = torchvision.models.resnet18(weights=weights)
        except OSError as error:
            raise ValueError(f"could not download the model (about 45 MB): {error}") from None
        network.fc = torch.nn.Identity()  # keep the description, drop the classifier
        _model = network.eval(), weights.transforms()
    return _model


def embed(items):
    """One unit-length description per image; alike pictures get alike descriptions."""
    import torch

    network, prepare = _load()
    out = []
    with torch.no_grad():
        for start in range(0, len(items), BATCH):
            batch = torch.stack([prepare(to_rgb_image(i.render())) for i in items[start:start + BATCH]])
            out.append(network(batch).numpy())
    features = np.concatenate(out) if out else np.zeros((0, 512))
    length = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.where(length == 0, 1, length)


def model_lookalikes(items, similarity=97.0):
    """Same subject, different crop or lighting: beyond what a picture hash catches."""
    if not 50 <= similarity <= 100:
        raise ValueError("similarity must be between 50 and 100")
    features = embed(items)
    kept, gone, chosen = [], [], np.zeros_like(features)
    for index, item in enumerate(items):
        scores = chosen[:len(kept)] @ features[index]
        if len(scores) and scores.max() >= similarity / 100 - 1e-6:
            gone.append((item, f"Very like {kept[int(scores.argmax())].name}"))
            continue
        chosen[len(kept)] = features[index]
        kept.append(item)
    return kept, gone


def mislabelled(items, neighbors=10, agreement=20.0):
    """An image whose closest neighbours nearly all belong to another class."""
    known = [i for i in items if classes_of(i)]
    labels = np.array([stratum(i) for i in known])
    if len(set(labels)) < 2:
        return items, []
    features = embed(known)
    count = min(int(neighbors), len(known) - 1)
    bad = {}
    for start in range(0, len(known), 1000):
        scores = features[start:start + 1000] @ features.T
        for row, found in enumerate(scores):
            index = start + row
            found[index] = -np.inf
            near = labels[np.argpartition(-found, count - 1)[:count]]
            names, totals = np.unique(near, return_counts=True)
            other = names[totals.argmax()]
            same = (near == labels[index]).mean()
            if other != labels[index] and same <= agreement / 100 and totals.max() / count >= 0.6:
                bad[id(known[index])] = f"Looks like {other}, filed as {labels[index]}"
    return ([i for i in items if id(i) not in bad], [(i, bad[id(i)]) for i in items if id(i) in bad])


def odd_ones_out(items, percent=3.0):
    """The images furthest from everything else in their class."""
    if not 0 < percent <= 30:
        raise ValueError("percent must be between 0 and 30")
    features = embed(items)
    labels = np.array([stratum(i) for i in items])
    bad = set()
    for label in set(labels) - {""} or set(labels):  # unlabelled images are not a class
        members = np.flatnonzero(labels == label)
        if len(members) < 10:
            continue
        centre = features[members].mean(axis=0)
        distance = 1 - features[members] @ (centre / (np.linalg.norm(centre) or 1))
        limit = max(np.percentile(distance, 100 - percent), distance.mean() + 2 * distance.std())
        bad.update(int(m) for m, d in zip(members, distance) if d > limit)
    return ([i for n, i in enumerate(items) if n not in bad],
            [(items[n], "Unlike the rest of its class") for n in sorted(bad)])
