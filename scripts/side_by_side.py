"""Side-by-side of two walk videos with labels: python scripts/side_by_side.py a.mp4 b.mp4 "left" "right" out.mp4"""
import sys

import cv2
import imageio.v2 as imageio
import numpy as np

a, b, la, lb, out = sys.argv[1:6]
wr = imageio.get_writer(out, fps=15, quality=8, macro_block_size=8)
for fa, fb in zip(imageio.get_reader(a), imageio.get_reader(b)):
    fa = cv2.resize(fa, (768, 512), interpolation=cv2.INTER_NEAREST)
    fb = cv2.resize(fb, (768, 512), interpolation=cv2.INTER_NEAREST)
    bar = np.full((48, 1536, 3), 14, np.uint8)
    cv2.putText(bar, la, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 196, 120), 2)
    cv2.putText(bar, lb, (784, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (140, 230, 160), 2)
    wr.append_data(np.concatenate([bar, np.concatenate([fa, fb], 1)], 0))
wr.close()
