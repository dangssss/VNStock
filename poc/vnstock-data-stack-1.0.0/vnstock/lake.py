"""Ghi file vào master dataset: HDFS qua WebHDFS (hdfs://...) hoặc thư mục dùng chung (file://...).

Ghi file tạm rồi đổi tên để bên đọc (Spark) không bao giờ thấy file ghi dở.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

import requests


class LocalLake:
    def __init__(self, root: str):
        self.root = root

    def write(self, rel: str, data: bytes) -> str:
        path = Path(self.root) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        return str(path)


class WebHdfsLake:
    """WebHDFS REST: CREATE hai bước (namenode chuyển hướng sang datanode), RENAME để công bố file."""

    def __init__(self, base_url: str, root: str, user: str = "root", session: requests.Session | None = None):
        self.base, self.root, self.user = base_url.rstrip("/"), root.rstrip("/"), user
        self.http = session or requests.Session()

    def _url(self, path: str, op: str, **params) -> str:
        query = "&".join([f"op={op}", f"user.name={self.user}"] + [f"{k}={v}" for k, v in params.items()])
        return f"{self.base}/webhdfs/v1{path}?{query}"

    def _check(self, r, what: str):
        if r.status_code >= 300:
            raise OSError(f"WebHDFS {what} lỗi HTTP {r.status_code}: {r.text[:300]}")
        return r

    def write(self, rel: str, data: bytes) -> str:
        final = f"{self.root}/{rel}"
        folder, name = final.rsplit("/", 1)
        tmp = f"{folder}/.{name}.tmp"
        self._check(self.http.put(self._url(folder, "MKDIRS"), timeout=30), "MKDIRS")
        r = self.http.put(self._url(tmp, "CREATE", overwrite="true"), allow_redirects=False, timeout=30)
        if r.status_code in (301, 302, 303, 307, 308):  # bước 1: namenode chỉ định datanode (307 là bình thường)
            self._check(self.http.put(r.headers["Location"], data=data, timeout=120), "CREATE (datanode)")
        else:
            self._check(r, "CREATE")
        self.http.delete(self._url(final, "DELETE"), timeout=30)  # ghi lại cùng khoảng offset: thay file cũ
        r = self._check(self.http.put(self._url(tmp, "RENAME", destination=final), timeout=30), "RENAME")
        if not r.json().get("boolean", False):
            raise OSError(f"WebHDFS RENAME {tmp} -> {final} không thành công")
        return final


def open_lake(cfg):
    u = urlparse(cfg.lake_uri)
    if u.scheme == "hdfs":
        return WebHdfsLake(cfg.webhdfs_url, u.path or "/lake", cfg.hdfs_user)
    if u.scheme in ("file", ""):
        return LocalLake(u.path if u.scheme else cfg.lake_uri)
    raise ValueError(f"LAKE_URI không hỗ trợ: {cfg.lake_uri}")
