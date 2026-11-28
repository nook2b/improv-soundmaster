"""Узнавание людей по внешности (re-ID) — для состава сцены (`docs/scene-cast-plan.md`, шаги 6–7).

Сеть — OSNet-AIN x1.0 (Zhou и др., «Omni-Scale Feature Learning for Person Re-Identification» и
«Learning Generalisable Omni-Scale Representations…»): обучена на MSMT17, лучше других переносится на
новые условия. Сравнение на записях (2026-11-28): тренировка 26.11 (разная одежда) — AUC 1,00; «Компот 9»
(все в одинаковом чёрном) — AUC 0,92, своего из 4 недавних — 91% по одному кадру (лёгкая OSNet x0.25 — 0,69).

Описание внешности — 512 чисел (длина 1): сходство двух людей — их скалярное произведение. Лиц и имён нет;
описания живут только в памяти на время шоу и на диск не пишутся.

Веса (~17 МБ) скачиваются при первом запуске в models/ (как веса YOLO); без torch — узнавания нет, состав
сцены работает по месту, как раньше.
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Callable

import numpy as np

WEIGHTS = "osnet_ain_x1_0_msmt17.pt"
# Google Drive (веса torchreid / BoxMOT, обучены только на MSMT17 — без отозванного набора DukeMTMC)
WEIGHTS_URL = "https://drive.usercontent.google.com/download?id=1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal&export=download&confirm=t"
INPUT_HW = (256, 128)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def build_osnet_ain():
    """OSNet-AIN x1.0: каналы 64/256/384/512, по два блока на ступень; нормализация по экземпляру (IN) —
    в первом слое и внутри части блоков (это и даёт устойчивость к новому свету и камере)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class ConvLayer(nn.Module):  # свёртка + BN или IN + ReLU
        def __init__(self, cin, cout, k, stride=1, padding=0, groups=1, IN=False):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False, groups=groups)
            self.bn = nn.InstanceNorm2d(cout, affine=True) if IN else nn.BatchNorm2d(cout)

        def forward(self, x):
            return F.relu(self.bn(self.conv(x)))

    class Conv1x1(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, 1, bias=False)
            self.bn = nn.BatchNorm2d(cout)

        def forward(self, x):
            return F.relu(self.bn(self.conv(x)))

    class Conv1x1Linear(nn.Module):  # без ReLU; bn — по желанию
        def __init__(self, cin, cout, bn=True):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, 1, bias=False)
            self.bn = nn.BatchNorm2d(cout) if bn else None

        def forward(self, x):
            x = self.conv(x)
            return self.bn(x) if self.bn is not None else x

    class LightConv3x3(nn.Module):  # 1×1 + поканальная 3×3
        def __init__(self, cin, cout):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 1, bias=False)
            self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False, groups=cout)
            self.bn = nn.BatchNorm2d(cout)

        def forward(self, x):
            return F.relu(self.bn(self.conv2(self.conv1(x))))

    class LightConvStream(nn.Module):  # поток глубины depth — свой масштаб
        def __init__(self, cin, cout, depth):
            super().__init__()
            self.layers = nn.Sequential(*[LightConv3x3(cin if i == 0 else cout, cout) for i in range(depth)])

        def forward(self, x):
            return self.layers(x)

    class ChannelGate(nn.Module):  # общие «ворота»: сколько взять от каждого масштаба
        def __init__(self, c, reduction=16):
            super().__init__()
            self.fc1 = nn.Conv2d(c, c // reduction, 1, bias=True)
            self.fc2 = nn.Conv2d(c // reduction, c, 1, bias=True)

        def forward(self, x):
            g = F.adaptive_avg_pool2d(x, 1)
            return x * torch.sigmoid(self.fc2(F.relu(self.fc1(g))))

    class OSBlock(nn.Module):
        def __init__(self, cin, cout, IN_inside=False, reduction=4, T=4):
            super().__init__()
            mid = cout // reduction
            self.conv1 = Conv1x1(cin, mid)
            self.conv2 = nn.ModuleList([LightConvStream(mid, mid, t) for t in range(1, T + 1)])
            self.gate = ChannelGate(mid)
            self.conv3 = Conv1x1Linear(mid, cout, bn=not IN_inside)
            self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None
            self.IN = nn.InstanceNorm2d(cout, affine=True) if IN_inside else None

        def forward(self, x):
            x1 = self.conv1(x)
            x2 = sum(self.gate(s(x1)) for s in self.conv2)
            x3 = self.conv3(x2)
            if self.IN is not None:
                x3 = self.IN(x3)
            idt = self.downsample(x) if self.downsample is not None else x
            return F.relu(x3 + idt)

    class OSNetAIN(nn.Module):
        def __init__(self):
            super().__init__()
            ch = (64, 256, 384, 512)
            self.conv1 = ConvLayer(3, ch[0], 7, stride=2, padding=3, IN=True)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.conv2 = nn.Sequential(OSBlock(ch[0], ch[1], True), OSBlock(ch[1], ch[1], True))
            self.pool2 = nn.Sequential(Conv1x1(ch[1], ch[1]), nn.AvgPool2d(2, stride=2))
            self.conv3 = nn.Sequential(OSBlock(ch[1], ch[2], False), OSBlock(ch[2], ch[2], True))
            self.pool3 = nn.Sequential(Conv1x1(ch[2], ch[2]), nn.AvgPool2d(2, stride=2))
            self.conv4 = nn.Sequential(OSBlock(ch[2], ch[3], True), OSBlock(ch[3], ch[3], False))
            self.conv5 = Conv1x1(ch[3], ch[3])
            self.fc = nn.Sequential(nn.Linear(ch[3], 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True))

        def forward(self, x):
            x = self.maxpool(self.conv1(x))
            x = self.pool2(self.conv2(x))
            x = self.pool3(self.conv3(x))
            x = self.conv5(self.conv4(x))
            return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))

    return OSNetAIN()


def weights_path(models_dir: Path) -> Path:
    """Файл весов; нет — скачать (один раз, ~17 МБ)."""
    p = models_dir / WEIGHTS
    if not p.exists():
        import urllib.request

        models_dir.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        urllib.request.urlretrieve(WEIGHTS_URL, tmp)
        tmp.replace(p)
    return p


class AppearanceNet:
    """Описание внешности по вырезке человека (RGB uint8, любая высота) → 512 чисел длины 1."""

    def __init__(self, weights: Path, threads: int = 2):
        import torch

        torch.set_num_threads(max(1, threads))  # процессор делим с YOLO, речью и музыкой
        self.torch = torch
        self.net = build_osnet_ain()
        sd = torch.load(str(weights), map_location="cpu", weights_only=True)  # только данные, без кода
        sd = sd.get("state_dict", sd)
        sd = {k.removeprefix("module."): v for k, v in sd.items() if not k.removeprefix("module.").startswith("classifier.")}
        self.net.load_state_dict(sd, strict=True)  # любой лишний или недостающий слой — ошибка, а не тихий мусор
        self.net.eval()
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.net.to(self.device)

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        import cv2

        if not crops:
            return np.zeros((0, 512), np.float32)
        h, w = INPUT_HW
        x = np.stack([(cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255 - MEAN) / STD
                      for c in crops]).transpose(0, 3, 1, 2)
        with self.torch.no_grad():
            f = self.net(self.torch.from_numpy(np.ascontiguousarray(x)).to(self.device)).cpu().numpy()
        return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)


def crop(full: np.ndarray, box_full: tuple[float, float, float, float]) -> np.ndarray | None:
    """Вырезка человека из полного кадра по рамке в долях всего кадра; слишком мелкие — None."""
    H, W = full.shape[:2]
    x1, y1, x2, y2 = (int(round(v * s)) for v, s in zip(box_full, (W, H, W, H)))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if y2 - y1 < 48 or x2 - x1 < 16:
        return None
    return np.ascontiguousarray(full[y1:y2, x1:x2])


class AppearanceWorker:
    """Описания внешности — в своём потоке, не в потоке YOLO: кадр на 200 мс, сеть может не успеть.

    submit(t, полный кадр, {ключ: рамка во всём кадре}) — берётся только последний кадр; результат
    {ключ: описание} — через on_result (из потока узнавания)."""

    def __init__(self, net_factory: Callable[[], Callable[[list[np.ndarray]], np.ndarray]],
                 on_result: Callable[[float, dict], None]):
        self.net_factory, self.on_result = net_factory, on_result
        self.net = None
        self.error: str | None = None
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._thread: threading.Thread | None = None

    def submit(self, t: float, full: np.ndarray, boxes: dict) -> None:
        if self.error:
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="reid", daemon=True)
            self._thread.start()
        try:
            self._q.get_nowait()  # не успели — старый кадр выбрасываем
        except queue.Empty:
            pass
        self._q.put_nowait((t, full, boxes))

    def stop(self) -> None:
        if self._thread:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            self._q.put(None)
            self._thread.join(timeout=2)
            self._thread = None

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            t, full, boxes = item
            try:
                if self.net is None:
                    self.net = self.net_factory()
                keys, crops = [], []
                for k, b in boxes.items():
                    c = crop(full, b)
                    if c is not None:
                        keys.append(k)
                        crops.append(c)
                emb = self.net(crops)
                self.on_result(t, dict(zip(keys, emb)))
            except Exception as e:  # noqa: BLE001 — без узнавания состав сцены работает по месту
                self.error = f"{type(e).__name__}: {e}"[:300]
                return
