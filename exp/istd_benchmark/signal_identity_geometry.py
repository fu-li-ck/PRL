from __future__ import annotations

import numpy as np

def geometries(labels, ids, response):
    centers, bbox, peak = [], [], []
    for cid in ids:
        yy, xx = np.nonzero(labels == cid)
        j = np.argmax(response[yy,xx]); y, x = int(yy[j]), int(xx[j])
        t, b, l, r = int(yy.min()-y-16), int(yy.max()-y+16), int(xx.min()-x-16), int(xx.max()-x+16)
        centers.append((y,x)); bbox.append((t,b,l,r))
        ry, rx = max(-t,b), max(-l,r)
        peak.append((-ry,ry,-rx,rx))
    return centers, bbox, peak
