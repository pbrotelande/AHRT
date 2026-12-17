"""Extract full-width handwriting rows from a single historical table."""
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, find_peaks


def _ink(gray):
    height, width = gray.shape
    block = max(15, (width // 25) | 1)
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, 14)
    # Suppress long rules only in the detection mask. Preserve the scan for OCR.
    for shape in [(1, max(20, width // 9)), (max(20, height // 7), 1)]:
        rules = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
        mask = cv2.subtract(mask, rules)
    return mask


def _deskew(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    scale = min(1, 900 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    mask = _ink(small)
    h, w = mask.shape

    # Aligned text produces sharper peaks in the horizontal ink projection.
    def transform(slope, span):
        return np.float32([[1, 0, 0], [slope, 1, -slope * span / 2]])

    def score(slope):
        aligned = cv2.warpAffine(mask, transform(slope, w), (w, h))
        return gaussian_filter1d(aligned.mean(axis=1), 1).var()

    slope = max(range(-35, 36), key=lambda i: (score(i / 500), -abs(i))) / 500
    if abs(slope) * width < 1:
        return image
    matrix = transform(slope, width)
    # Expand the canvas so edge entries survive the shear.
    margin = int(np.ceil(abs(slope) * width / 2))
    matrix[1, 2] += margin
    return cv2.warpAffine(image, matrix, (width, height + 2 * margin),
                          borderValue=(255, 255, 255))


def _row_peaks(mask):
    profile = mask.mean(axis=1)
    if profile.max() < 2 or profile.max() == profile.min():
        return [], 0
    # The first substantial repeat in ink density estimates the baseline spacing.
    centered = profile - profile.mean()
    ac = correlate(centered, centered)[len(profile) - 1:]
    repeats, _ = find_peaks(ac, prominence=0.07 * ac[0])
    repeats = repeats[(repeats >= 6) & (ac[repeats] > 0.12 * ac[0])]
    if len(repeats):
        pitch = int(repeats[0])
    else:
        # Short tables may have too few lines to establish a rhythm.
        active = np.flatnonzero(profile > 0.2 * profile.max())
        pitch = max(6, int(active[-1] - active[0] + 1))
    smooth = gaussian_filter1d(profile, pitch * 0.12)
    level = max(2, np.percentile(smooth, 95), smooth.max() * 0.25)
    peaks, _ = find_peaks(smooth, height=0.36 * level,
                          prominence=0.16 * level, distance=0.65 * pitch)
    return peaks, pitch


def _boundaries(mask, peaks, pitch):
    """Follow local whitespace between adjacent lines, including sloping strokes."""
    height, width = mask.shape
    profile = gaussian_filter1d(mask.mean(axis=1), max(0.6, pitch * 0.04))
    density = cv2.GaussianBlur(mask, (0, 0), pitch * 0.35, sigmaY=pitch * 0.05)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    cuts = [np.full(width, max(0, peaks[0] - round(1.12 * pitch)))]
    for upper, lower in zip(peaks, peaks[1:]):
        gap = min(pitch, lower - upper)
        start = upper + round(0.2 * gap)
        stop = lower - round(0.2 * gap)
        valley = start + profile[start:stop].argmin()
        # Penalize excursions into the neighboring line when a column is blank.
        offsets = (np.arange(start, stop) - valley) / gap
        cost = density[start:stop] + 180 * offsets[:, None] ** 2
        path = start + cost.argmin(axis=0)
        cut = np.rint(gaussian_filter1d(path.astype(float), gap * 0.15)).astype(int)

        # Keep isolated letters intact when the whitespace path clips a loop.
        # Components spanning multiple rows (e.g. column rules) cannot vote.
        y, x = np.nonzero(mask[upper:lower])
        y += upper
        ids = labels[y, x]
        compact = ((stats[ids, cv2.CC_STAT_HEIGHT] <= pitch * 1.1)
                   & (stats[ids, cv2.CC_STAT_AREA] >= 4))
        belongs_above = centers[ids, 1] < cut[centers[ids, 0].astype(int)]
        up = compact & belongs_above
        down = compact & ~belongs_above
        np.maximum.at(cut, x[up], y[up] + 2)
        np.minimum.at(cut, x[down], y[down] - 1)
        cut = gaussian_filter1d(cut.astype(float), max(1, gap * 0.055))
        cuts.append(np.clip(np.rint(cut).astype(int), upper + 1, lower))
    cuts.append(np.full(width, min(height, peaks[-1] + round(0.75 * pitch))))
    return cuts


class RowSegmenter:
    def __init__(self, output_folder, debug=True):
        self.output_folder = Path(output_folder)
        self.output_folder.mkdir(parents=True, exist_ok=True)
        self.debug = debug

    def _save(self, name, image):
        path = self.output_folder / name
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Could not write {path}")

    def preprocess_image(self, image_path):
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not load {image_path}")
        aligned = _deskew(image)
        mask = _ink(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY))
        if self.debug:
            self._save("debug_binary.png", mask)
        return aligned, mask

    def segment_rows(self, binary, original_image, padding=5):
        peaks, pitch = _row_peaks(binary)
        rows = []
        overlay = original_image.copy() if self.debug else None
        if len(peaks):
            cuts = _boundaries(binary, peaks, pitch)
            width = binary.shape[1]
            for i, (top, bottom) in enumerate(zip(cuts, cuts[1:]), 1):
                y, end = int(top.min()), int(bottom.max())
                crop = original_image[y:end].copy()
                # White padding cannot introduce text from the adjacent row.
                yy = np.arange(y, end)[:, None]
                crop[(yy < top) | (yy >= bottom)] = 255
                crop = cv2.copyMakeBorder(crop, padding, padding, 0, 0,
                                          cv2.BORDER_CONSTANT, value=(255, 255, 255))
                rows.append((crop, (0, y, width, end - y)))
                self._save(f"row_{i}.png", crop)
            if self.debug:
                for cut in cuts:
                    points = np.column_stack((np.arange(width), cut)).astype(np.int32)
                    cv2.polylines(overlay, [points], False, (0, 180, 0))
        if self.debug:
            self._save("debug_rows.png", overlay)
        return rows, [box for _, box in rows]

    def process_image(self, image_path, padding=5):
        image, mask = self.preprocess_image(image_path)
        rows, _ = self.segment_rows(mask, image, padding)
        return rows
