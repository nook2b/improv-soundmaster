"""Узнавание людей по внешности (media/reid.py): сеть, вырезки, поток. Без настоящих весов."""

import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_osnet_ain_shapes_and_strict_load(tmp_path):
    from soundmaster.media.reid import AppearanceNet, build_osnet_ain

    net = build_osnet_ain().eval()
    with torch.no_grad():
        out = net(torch.zeros(2, 3, 256, 128))
    assert out.shape == (2, 512)
    sd = {"module." + k: v for k, v in net.state_dict().items()}
    sd["module.classifier.weight"] = torch.zeros(10, 512)  # голова обучения не нужна — отбрасывается
    torch.save(sd, tmp_path / "w.pt")
    an = AppearanceNet(tmp_path / "w.pt", threads=1)
    e = an([np.full((200, 80, 3), 120, np.uint8), np.zeros((150, 60, 3), np.uint8)])
    assert e.shape == (2, 512) and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-4)
    sd.pop("module.conv5.bn.weight")
    torch.save(sd, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError):  # недостающий слой — ошибка, а не тихий мусор
        AppearanceNet(tmp_path / "bad.pt", threads=1)


def test_crop_and_worker_latest_frame_only():
    from soundmaster.media.reid import AppearanceWorker, crop

    full = np.zeros((720, 1280, 3), np.uint8)
    assert crop(full, (0.1, 0.2, 0.2, 0.8)).shape == (432, 128, 3)
    assert crop(full, (0.1, 0.2, 0.105, 0.22)) is None  # слишком мелкий
    got, gate = [], threading.Event()

    def slow_net(crops):
        gate.wait(2)
        return np.ones((len(crops), 4), np.float32)

    w = AppearanceWorker(lambda: slow_net, lambda t, d: got.append((t, sorted(d))))
    for t in (1.0, 2.0, 3.0):
        w.submit(t, full, {7: (0.1, 0.2, 0.2, 0.8), 9: (0.5, 0.2, 0.6, 0.8)})
    gate.set()
    import time

    t0 = time.time()
    while not any(t == 3.0 for t, _ in got) and time.time() - t0 < 5:
        time.sleep(0.01)
    w.stop()
    assert got[-1] == (3.0, [7, 9]) and len(got) <= 2  # не успели — старые кадры выброшены, последний — всегда
