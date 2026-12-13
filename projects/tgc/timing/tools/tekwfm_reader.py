#!/usr/bin/env python3
"""Minimal reader for Tektronix WFM#003 files (DPO/MSO series), including FastFrame.

  from tekwfm_reader import read_wfm
  t, y, info = read_wfm(path)     # t: (n_samples,) [s]; y: (n_frames, n_samples) [V]

Layout follows the Tektronix "Reference Waveform File Format" (077-0220-xx) for WFM#003,
little-endian (byte-order mark 0x0F0F). y = scale * raw + offset (explicit dimension 1);
t = x_scale * i + x_offset (implicit dimension 1). The per-frame trigger-time fraction
(tt offset, in units of the sample interval) is returned in info["tt_offset"]. The
per-frame absolute time stamps are in info["gmt_sec"] + info["frac_sec"].
"""
from __future__ import annotations

import struct

import numpy as np

_FMT = {0: "<i2", 1: "<i4", 2: "<u4", 3: "<u8", 4: "<f4", 5: "<f8", 6: "u1", 7: "i1"}


def read_wfm(path):
    with open(path, "rb") as fh:
        b = fh.read()
    if b[0:2] != b"\x0f\x0f":
        raise ValueError("only little-endian WFM files are supported")
    ver = b[2:10]
    if ver != b":WFM#003":
        raise ValueError(f"unsupported version {ver!r}")
    u = lambda fmt, off: struct.unpack_from("<" + fmt, b, off)[0]
    bytes_per_point = u("B", 0x00F)
    curve_buf = u("i", 0x010)
    n_frames = u("I", 0x048) + 1
    y_scale, y_off = u("d", 0x0A8), u("d", 0x0B0)
    y_units = b[0x0BC:0x0BC + 20].split(b"\x00")[0].decode(errors="replace")
    fmt = _FMT[u("i", 0x0F0)]
    x_scale, x_off = u("d", 0x1E8), u("d", 0x1F0)
    x_units = b[0x1FC:0x1FC + 20].split(b"\x00")[0].decode(errors="replace")
    # first frame update spec + curve info
    tt0, frac0, gmt0 = u("d", 0x314), u("d", 0x31C), u("i", 0x324)
    pre = u("I", 0x332)
    dstart, post_start, post_stop = u("I", 0x336), u("I", 0x33A), u("I", 0x33E)
    n_samp = (post_start - dstart) // bytes_per_point
    frame_bytes = post_stop  # pre-charge + data + post-charge, bytes per frame

    tt = np.empty(n_frames)
    frac = np.empty(n_frames)
    gmt = np.empty(n_frames)
    tt[0], frac[0], gmt[0] = tt0, frac0, gmt0
    off = 0x346
    for k in range(1, n_frames):  # FastFrame update specs (24 bytes each)
        tt[k] = u("d", off + 4)
        frac[k] = u("d", off + 12)
        gmt[k] = u("i", off + 20)
        off += 24
    raw = np.frombuffer(b, dtype=fmt, count=n_frames * frame_bytes // bytes_per_point,
                        offset=curve_buf).reshape(n_frames, frame_bytes // bytes_per_point)
    first = (dstart - pre) // bytes_per_point
    y = raw[:, first:first + n_samp].astype(np.float64) * y_scale + y_off
    t = x_off + x_scale * np.arange(n_samp)
    info = dict(n_frames=n_frames, n_samples=n_samp, dt=x_scale, t0=x_off, y_scale=y_scale,
                y_offset=y_off, y_units=y_units, x_units=x_units, dtype=fmt,
                tt_offset=tt, frac_sec=frac, gmt_sec=gmt)
    return t, y, info


if __name__ == "__main__":
    import sys
    t, y, info = read_wfm(sys.argv[1])
    print({k: v for k, v in info.items() if not isinstance(v, np.ndarray)})
    print("t range", t[0], t[-1], "y range", y.min(), y.max())
