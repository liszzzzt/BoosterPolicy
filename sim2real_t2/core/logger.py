"""50 Hz run log, saved in chunks by a background thread.

A run folder holds meta.json (written at start, updated at the end) and
chunk_0000.npz, chunk_0001.npz, ... (CHUNK_ROWS rows each, about 10 s). The
control loop only appends to a list; a background thread writes the files,
so a crash or E-stop loses at most one chunk and the loop never waits on the
disk. tools/read_log.py joins the chunks again.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time

import numpy as np

CHUNK_ROWS = 500


class RunLogger:
  def __init__(self, folder: str, meta: dict):
    os.makedirs(folder, exist_ok=True)
    self.folder = folder
    self.meta = dict(meta, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    self._write_meta()
    self.rows: list[dict] = []
    self.chunk = 0
    self.q: queue.Queue = queue.Queue()
    self.thread = threading.Thread(target=self._writer, daemon=True)
    self.thread.start()

  def _write_meta(self) -> None:
    with open(os.path.join(self.folder, "meta.json"), "w") as f:
      json.dump(self.meta, f, indent=2)

  def add(self, row: dict) -> None:
    self.rows.append(row)
    if len(self.rows) >= CHUNK_ROWS:
      self._flush()

  def _flush(self) -> None:
    if self.rows:
      self.q.put((self.chunk, self.rows))
      self.chunk += 1
      self.rows = []

  def _writer(self) -> None:
    while True:
      item = self.q.get()
      if item is None:
        return
      idx, rows = item
      data = {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}
      np.savez(os.path.join(self.folder, f"chunk_{idx:04d}.npz"), **data)

  def close(self, **extra) -> None:
    self._flush()
    self.q.put(None)
    self.thread.join(timeout=10)
    self.meta.update(extra, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    self._write_meta()


def load_run(folder: str) -> tuple[dict, dict]:
  """(meta, columns): every logged field stacked over the whole run."""
  with open(os.path.join(folder, "meta.json")) as f:
    meta = json.load(f)
  files = sorted(f for f in os.listdir(folder) if f.startswith("chunk_") and f.endswith(".npz"))
  if not files:
    raise SystemExit(f"no log chunks in {folder}")
  parts = [dict(np.load(os.path.join(folder, f))) for f in files]
  cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
  return meta, cols
