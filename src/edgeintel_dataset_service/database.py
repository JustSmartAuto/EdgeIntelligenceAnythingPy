from __future__ import annotations

import gzip
import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .config import ServiceConfig


def now_ms() -> int:
    return int(time.time() * 1000)


class DatasetStore:
    def __init__(self, config: ServiceConfig, read_only: bool = False):
        self.config = config
        self.read_only = read_only
        self.lock = threading.RLock()
        self.backend = "sqlite"
        self.path = str(config.resolved_db_path())
        self.last_error = ""
        self._conn: Any = None

    # ------------- 连接与 schema -------------

    def open(self) -> None:
        with self.lock:
            self._open_locked()
            if not self.read_only:
                self._ensure_schema_locked()
                self._mark_interrupted_tasks_failed_locked()

    def reconnect(self) -> None:
        """按当前配置重新连接数据库并补齐 schema，用于运行时切换 MariaDB / SQLite。"""
        with self.lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
            self._open_locked()
            if not self.read_only:
                self._ensure_schema_locked()

    def _open_locked(self) -> None:
        if self._conn is not None:
            return
        self.last_error = ""
        if self.config.mariadb.enabled:
            try:
                import mysql.connector  # type: ignore

                self._conn = mysql.connector.connect(
                    host=self.config.mariadb.host,
                    port=self.config.mariadb.port,
                    user=self.config.mariadb.user,
                    password=self.config.mariadb.password,
                    database=self.config.mariadb.database or self.config.database_name_prefix,
                    autocommit=False,
                    # 避免原生 C 扩展在桌面进程内连接或查询时直接崩溃。
                    use_pure=True,
                )
                self.backend = "mariadb"
                self.path = f"mysql://{self.config.mariadb.host}:{self.config.mariadb.port}/{self.config.mariadb.database or self.config.database_name_prefix}"
                return
            except Exception as exc:  # noqa: BLE001
                self.last_error = str(exc)
                self._log(f"MariaDB 连接失败，回退 SQLite：{exc}")
        db_path = Path(self.config.resolved_db_path())
        db_path.parent.mkdir(parents=True, exist_ok=True)
        uri = f"file:{db_path.as_posix()}"
        if self.read_only:
            uri += "?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.backend = "sqlite"
        self.path = str(db_path)

    def _ph(self, name: str) -> str:
        return "%(" + name + ")s" if self.backend == "mariadb" else ":" + name

    def _execute(self, sql: str, params: Optional[dict[str, Any]] = None, fetch: bool = False):
        if self.backend == "mariadb":
            sql = re.sub(r"(?<!%):([A-Za-z_]\w*)", r"%(\1)s", sql)
        cur = self._conn.cursor()
        try:
            cur.execute(sql, params or {})
            if fetch:
                rows = cur.fetchall()
                if self.backend == "sqlite":
                    return [dict(r) for r in rows]
                cols = [c[0] for c in cur.description or []]
                return [dict(zip(cols, r)) for r in rows]
            self._conn.commit()
            result = type("ExecResult", (), {})()
            result.lastrowid = getattr(cur, "lastrowid", None)
            result.rowcount = getattr(cur, "rowcount", -1)
            return result
        except Exception:
            self._conn.rollback()
            raise
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def _log(self, message: str) -> None:
        try:
            from .app_log import log_warning

            log_warning(message)
        except Exception:
            pass

    def _ensure_schema_locked(self) -> None:
        if self.backend == "mariadb":
            ddl = self._mariadb_ddl()
        else:
            ddl = self._sqlite_ddl()
        for statement in [s.strip() for s in ddl.split(";") if s.strip()]:
            self._execute(statement)
        if self.backend == "sqlite":
            self._ensure_column_locked("training_image", "camera", "TEXT NOT NULL DEFAULT ''")
            self._execute("CREATE INDEX IF NOT EXISTS idx_img_cam ON training_image(dataset_id, camera)")

    def _sqlite_ddl(self) -> str:
        return r"""
CREATE TABLE IF NOT EXISTS training_dataset (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE,
  description TEXT,
  default_tool TEXT NOT NULL DEFAULT 'locate',
  image_count INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  deleted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_ds_deleted ON training_dataset(deleted, updated_at);
CREATE TABLE IF NOT EXISTS training_dataset_class (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  dataset_id INTEGER NOT NULL,
  name TEXT NOT NULL,
  tool TEXT NOT NULL,
  color TEXT NOT NULL,
  sort_order INTEGER NOT NULL DEFAULT 0,
  UNIQUE (dataset_id, name)
);
CREATE INDEX IF NOT EXISTS idx_class_ds ON training_dataset_class(dataset_id);
CREATE TABLE IF NOT EXISTS training_image (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  dataset_id INTEGER NOT NULL,
  source_path TEXT,
  sha256 TEXT NOT NULL,
  width INTEGER,
  height INTEGER,
  size_bytes INTEGER NOT NULL,
  mime TEXT NOT NULL DEFAULT 'image/jpeg',
  data BLOB NOT NULL,
  imported_at INTEGER NOT NULL,
  annotated INTEGER NOT NULL DEFAULT 0,
  split TEXT,
  camera TEXT NOT NULL DEFAULT '',
  UNIQUE (dataset_id, sha256)
);
CREATE INDEX IF NOT EXISTS idx_img_ds ON training_image(dataset_id, annotated);
CREATE INDEX IF NOT EXISTS idx_img_sha ON training_image(sha256);
CREATE TABLE IF NOT EXISTS training_annotation (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  image_id INTEGER NOT NULL UNIQUE,
  dataset_id INTEGER NOT NULL,
  xany_json_gz BLOB NOT NULL,
  shape_count INTEGER NOT NULL DEFAULT 0,
  classify_label TEXT,
  saved_at INTEGER NOT NULL,
  saved_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_ann_ds ON training_annotation(dataset_id, saved_at);
CREATE TABLE IF NOT EXISTS training_image_thumb (
  image_id INTEGER PRIMARY KEY,
  width INTEGER NOT NULL,
  height INTEGER NOT NULL,
  data BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS training_task (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  dataset_id INTEGER NOT NULL,
  kind TEXT NOT NULL,
  format TEXT,
  target_dir TEXT,
  status TEXT NOT NULL,
  image_total INTEGER,
  image_done INTEGER,
  error TEXT,
  created_at INTEGER NOT NULL,
  finished_at INTEGER
);
CREATE INDEX IF NOT EXISTS idx_task_ds ON training_task(dataset_id, created_at);
CREATE TABLE IF NOT EXISTS training_run (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_key TEXT,
  name TEXT,
  task TEXT NOT NULL,
  arch TEXT,
  det_arch TEXT,
  seg_arch TEXT,
  input_size INTEGER,
  classes_json TEXT,
  config_json TEXT,
  history_json TEXT,
  metrics_json TEXT,
  status TEXT NOT NULL,
  error TEXT,
  backend TEXT,
  tfjs_version TEXT,
  weights_bytes INTEGER NOT NULL DEFAULT 0,
  model_json_gz BLOB,
  weights_gz BLOB,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_run_time ON training_run(created_at);
CREATE TABLE IF NOT EXISTS training_dataset_snapshot (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  dataset_id INTEGER NOT NULL,
  name TEXT NOT NULL,
  note TEXT NOT NULL,
  digest TEXT NOT NULL,
  image_count INTEGER NOT NULL DEFAULT 0,
  annotated_count INTEGER NOT NULL DEFAULT 0,
  byte_size INTEGER NOT NULL DEFAULT 0,
  class_count INTEGER NOT NULL DEFAULT 0,
  class_counts_json TEXT NOT NULL,
  split_json TEXT NOT NULL,
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_snap_ds ON training_dataset_snapshot(dataset_id, created_at);
"""

    def _mariadb_ddl(self) -> str:
        return r"""
CREATE TABLE IF NOT EXISTS training_dataset (
  id BIGINT PRIMARY KEY AUTO_INCREMENT, name VARCHAR(191) NOT NULL UNIQUE, description TEXT,
  default_tool VARCHAR(32) NOT NULL DEFAULT 'locate', image_count INT NOT NULL DEFAULT 0,
  created_at BIGINT NOT NULL, updated_at BIGINT NOT NULL, deleted TINYINT NOT NULL DEFAULT 0,
  INDEX idx_ds_deleted (deleted, updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS training_dataset_class (
  id BIGINT PRIMARY KEY AUTO_INCREMENT, dataset_id BIGINT NOT NULL, name VARCHAR(191) NOT NULL,
  tool VARCHAR(32) NOT NULL, color VARCHAR(32) NOT NULL, sort_order INT NOT NULL DEFAULT 0,
  UNIQUE KEY uk_class_ds_name (dataset_id, name), INDEX idx_class_ds (dataset_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS training_image (
  id BIGINT PRIMARY KEY AUTO_INCREMENT, dataset_id BIGINT NOT NULL, source_path VARCHAR(1024),
  sha256 CHAR(64) NOT NULL, width INT, height INT, size_bytes BIGINT NOT NULL,
  mime VARCHAR(64) NOT NULL DEFAULT 'image/jpeg', data LONGBLOB NOT NULL, imported_at BIGINT NOT NULL,
  annotated TINYINT NOT NULL DEFAULT 0, split VARCHAR(16), camera VARCHAR(128) NOT NULL DEFAULT '',
  UNIQUE KEY uk_img_ds_sha (dataset_id, sha256), INDEX idx_img_ds (dataset_id, annotated),
  INDEX idx_img_sha (sha256), INDEX idx_img_cam (dataset_id, camera)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS training_annotation (
  id BIGINT PRIMARY KEY AUTO_INCREMENT, image_id BIGINT NOT NULL UNIQUE, dataset_id BIGINT NOT NULL,
  xany_json_gz LONGBLOB NOT NULL, shape_count INT NOT NULL DEFAULT 0, classify_label TEXT,
  saved_at BIGINT NOT NULL, saved_by VARCHAR(128), INDEX idx_ann_ds (dataset_id, saved_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS training_image_thumb (
  image_id BIGINT PRIMARY KEY, width INT NOT NULL, height INT NOT NULL, data MEDIUMBLOB NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS training_task (
  id BIGINT PRIMARY KEY AUTO_INCREMENT, dataset_id BIGINT NOT NULL, kind VARCHAR(32) NOT NULL,
  format VARCHAR(32), target_dir VARCHAR(1024), status VARCHAR(32) NOT NULL,
  image_total INT, image_done INT, error TEXT, created_at BIGINT NOT NULL, finished_at BIGINT,
  INDEX idx_task_ds (dataset_id, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS training_run (
  id BIGINT PRIMARY KEY AUTO_INCREMENT, run_key VARCHAR(191), name VARCHAR(255), task VARCHAR(32) NOT NULL,
  arch VARCHAR(32), det_arch VARCHAR(32), seg_arch VARCHAR(32), input_size INT,
  classes_json LONGTEXT, config_json LONGTEXT, history_json LONGTEXT, metrics_json LONGTEXT,
  status VARCHAR(32) NOT NULL, error TEXT, backend VARCHAR(32), tfjs_version VARCHAR(32),
  weights_bytes BIGINT NOT NULL DEFAULT 0, model_json_gz LONGBLOB, weights_gz LONGBLOB,
  created_at BIGINT NOT NULL, updated_at BIGINT NOT NULL, INDEX idx_run_time (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS training_dataset_snapshot (
  id BIGINT PRIMARY KEY AUTO_INCREMENT, dataset_id BIGINT NOT NULL, name VARCHAR(191) NOT NULL,
  note TEXT NOT NULL, digest CHAR(64) NOT NULL, image_count INT NOT NULL DEFAULT 0,
  annotated_count INT NOT NULL DEFAULT 0, byte_size BIGINT NOT NULL DEFAULT 0,
  class_count INT NOT NULL DEFAULT 0, class_counts_json LONGTEXT NOT NULL,
  split_json LONGTEXT NOT NULL, created_at BIGINT NOT NULL,
  INDEX idx_snap_ds (dataset_id, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

    def _ensure_column_locked(self, table: str, column: str, definition: str) -> None:
        rows = self._execute(f"PRAGMA table_info({table})", fetch=True)
        if not any(str(r.get("name", "")).lower() == column.lower() for r in rows):
            self._execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def inference_table(self) -> str:
        prefix = re.sub(r"[^0-9A-Za-z_]", "_", self.config.database_name_prefix or "EdgeIntelligence")
        return f"{prefix.lower()}_inference_record"

    def _ensure_inference_table_locked(self) -> None:
        table = self.inference_table()
        if self.backend == "sqlite":
            ddl = (
                f"CREATE TABLE IF NOT EXISTS {table} ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, task TEXT NOT NULL, topic TEXT, request_id TEXT,"
                "image_hash TEXT, image_width INTEGER, image_height INTEGER, status TEXT NOT NULL,"
                "elapsed_ms INTEGER, shape_count INTEGER, result_json TEXT, error TEXT, created_at INTEGER NOT NULL)"
            )
            self._execute(ddl)
            self._execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_time ON {table}(created_at)")
        else:
            ddl = (
                f"CREATE TABLE IF NOT EXISTS {table} ("
                "id BIGINT PRIMARY KEY AUTO_INCREMENT, task VARCHAR(32) NOT NULL, topic VARCHAR(255),"
                "request_id VARCHAR(128), image_hash VARCHAR(128), image_width INT, image_height INT,"
                "status VARCHAR(32) NOT NULL, elapsed_ms INT, shape_count INT, result_json LONGTEXT,"
                "error TEXT, created_at BIGINT NOT NULL, INDEX idx_" + table + "_time (created_at)"
                ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4"
            )
            self._execute(ddl)

    def save_inference_record(self, task: str, topic: str, request_id: str, image_hash: str,
                              width: int, height: int, status: str, elapsed_ms: int,
                              shape_count: int, result_json: str, error: str = "") -> int:
        with self.lock:
            self._open_locked()
            self._ensure_inference_table_locked()
            cur = self._execute(
                "INSERT INTO " + self.inference_table() +
                "(task,topic,request_id,image_hash,image_width,image_height,status,elapsed_ms,shape_count,result_json,error,created_at) "
                "VALUES(:task,:topic,:rid,:hash,:w,:h,:status,:ms,:sc,:rj,:err,:t)",
                {
                    "task": task, "topic": topic, "rid": request_id, "hash": image_hash,
                    "w": width, "h": height, "status": status, "ms": elapsed_ms,
                    "sc": shape_count, "rj": result_json, "err": error, "t": now_ms(),
                },
            )
            return int(cur.lastrowid or 0)

    def count_inference_records(self) -> int:
        with self.lock:
            self._open_locked()
            self._ensure_inference_table_locked()
            rows = self._execute("SELECT COUNT(*) AS c FROM " + self.inference_table(), fetch=True)
            return int(rows[0]["c"]) if rows else 0

    def _mark_interrupted_tasks_failed_locked(self) -> None:
        self._execute(
            "UPDATE training_task SET status=:s, error=:e, finished_at=:t "
            "WHERE status NOT IN ('done','failed')",
            {"s": "failed", "e": "软件重启中断", "t": now_ms()},
        )

    # ------------- 数据集 -------------

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.lock:
            self._open_locked()
            return self._execute(
                """
SELECT d.id, d.name, d.description, d.default_tool,
       (SELECT COUNT(*) FROM training_image i0 WHERE i0.dataset_id=d.id) AS image_count,
       d.created_at, d.updated_at,
       (SELECT COUNT(*) FROM training_dataset_class c WHERE c.dataset_id=d.id) AS class_count,
       (SELECT COUNT(*) FROM training_image i WHERE i.dataset_id=d.id AND i.annotated=1) AS annotated_count
FROM training_dataset d
WHERE d.deleted=0
ORDER BY d.updated_at DESC, d.id DESC
""",
                fetch=True,
            )

    def get_dataset(self, dataset_id: int) -> Optional[dict[str, Any]]:
        with self.lock:
            self._open_locked()
            rows = self._execute(
                """
SELECT d.id, d.name, d.description, d.default_tool,
       (SELECT COUNT(*) FROM training_image i0 WHERE i0.dataset_id=d.id) AS image_count,
       d.created_at, d.updated_at,
       (SELECT COUNT(*) FROM training_dataset_class c WHERE c.dataset_id=d.id) AS class_count,
       (SELECT COUNT(*) FROM training_image i WHERE i.dataset_id=d.id AND i.annotated=1) AS annotated_count
FROM training_dataset d WHERE d.id=:id AND d.deleted=0
""",
                {"id": dataset_id},
                fetch=True,
            )
            return rows[0] if rows else None

    def create_dataset(self, name: str, description: str, default_tool: str) -> int:
        with self.lock:
            self._open_locked()
            ts = now_ms()
            cur = self._execute(
                "INSERT INTO training_dataset(name,description,default_tool,image_count,created_at,updated_at,deleted) "
                "VALUES(:name,:desc,:tool,0,:ca,:ua,0)",
                {"name": name, "desc": description or "", "tool": default_tool or "locate", "ca": ts, "ua": ts},
            )
            return int(cur.lastrowid)

    def update_dataset(self, dataset_id: int, name: str, description: str, default_tool: str) -> bool:
        with self.lock:
            self._open_locked()
            cur = self._execute(
                "UPDATE training_dataset SET name=:name, description=:desc, default_tool=:tool, updated_at=:ua "
                "WHERE id=:id AND deleted=0",
                {"name": name, "desc": description or "", "tool": default_tool or "locate", "ua": now_ms(), "id": dataset_id},
            )
            return cur.rowcount > 0

    def soft_delete_dataset(self, dataset_id: int) -> bool:
        with self.lock:
            self._open_locked()
            cur = self._execute(
                "UPDATE training_dataset SET deleted=1, updated_at=:ua WHERE id=:id AND deleted=0",
                {"ua": now_ms(), "id": dataset_id},
            )
            return cur.rowcount > 0

    # ------------- 类别 -------------

    def list_classes(self, dataset_id: int) -> list[dict[str, Any]]:
        with self.lock:
            self._open_locked()
            return self._execute(
                "SELECT id,dataset_id,name,tool,color,sort_order FROM training_dataset_class "
                "WHERE dataset_id=:d ORDER BY sort_order,id",
                {"d": dataset_id},
                fetch=True,
            )

    def replace_classes(self, dataset_id: int, classes: list[dict[str, Any]]) -> None:
        with self.lock:
            self._open_locked()
            self._execute("DELETE FROM training_dataset_class WHERE dataset_id=:d", {"d": dataset_id})
            for idx, c in enumerate(classes):
                self._execute(
                    "INSERT INTO training_dataset_class(dataset_id,name,tool,color,sort_order) "
                    "VALUES(:d,:name,:tool,:color,:so)",
                    {
                        "d": dataset_id,
                        "name": c.get("name", ""),
                        "tool": c.get("tool") or "locate",
                        "color": c.get("color") or "#2c78ed",
                        "so": int(c.get("sort_order") or idx),
                    },
                )
            self._execute("UPDATE training_dataset SET updated_at=:ua WHERE id=:id", {"ua": now_ms(), "id": dataset_id})

    def delete_class(self, dataset_id: int, class_id: int) -> bool:
        with self.lock:
            self._open_locked()
            cur = self._execute(
                "DELETE FROM training_dataset_class WHERE dataset_id=:d AND id=:id",
                {"d": dataset_id, "id": class_id},
            )
            return cur.rowcount > 0

    # ------------- 图片 -------------

    def list_images(self, dataset_id: int, page: int, size: int, annotated: int, camera: str) -> dict[str, Any]:
        page = max(1, page)
        size = min(5000, max(1, size))
        where = "WHERE i.dataset_id=:d"
        params: dict[str, Any] = {"d": dataset_id}
        if annotated == 1:
            where += " AND i.annotated=1"
        elif annotated == 0:
            where += " AND i.annotated=0"
        if camera:
            where += " AND i.camera=:cam"
            params["cam"] = camera.strip()
        with self.lock:
            self._open_locked()
            total = self._execute("SELECT COUNT(*) AS c FROM training_image i " + where, params, fetch=True)[0]["c"]
            params.update({"limit": size, "offset": (page - 1) * size})
            items = self._execute(
                """
SELECT i.id,i.dataset_id,i.source_path,i.width,i.height,i.size_bytes,i.mime,i.imported_at,
       i.annotated,i.split,a.classify_label,a.shape_count,i.camera
FROM training_image i
LEFT JOIN training_annotation a ON a.image_id=i.id
""" + where + """
ORDER BY i.id DESC LIMIT :limit OFFSET :offset
""",
                params,
                fetch=True,
            )
        return {"total": int(total), "page": page, "size": size, "items": items}

    def list_image_metas(self, dataset_id: int, only_annotated: bool = False) -> list[dict[str, Any]]:
        where = "WHERE i.dataset_id=:d"
        if only_annotated:
            where += " AND i.annotated=1"
        with self.lock:
            self._open_locked()
            return self._execute(
                """
SELECT i.id,i.dataset_id,i.source_path,i.sha256,i.width,i.height,i.size_bytes,i.mime,
       i.imported_at,i.annotated,i.split,a.classify_label,a.shape_count,i.camera
FROM training_image i
LEFT JOIN training_annotation a ON a.image_id=i.id
""" + where + " ORDER BY i.id",
                {"d": dataset_id},
                fetch=True,
            )

    def get_image(self, image_id: int) -> Optional[dict[str, Any]]:
        with self.lock:
            self._open_locked()
            rows = self._execute(
                """
SELECT i.id,i.dataset_id,i.source_path,i.sha256,i.width,i.height,i.size_bytes,i.mime,
       i.imported_at,i.annotated,i.split,a.classify_label,a.shape_count,i.camera
FROM training_image i
LEFT JOIN training_annotation a ON a.image_id=i.id
WHERE i.id=:id
""",
                {"id": image_id},
                fetch=True,
            )
            return rows[0] if rows else None

    def get_image_data(self, image_id: int) -> tuple[Optional[bytes], str]:
        with self.lock:
            self._open_locked()
            rows = self._execute("SELECT data,mime FROM training_image WHERE id=:id", {"id": image_id}, fetch=True)
            if not rows:
                return None, "image/jpeg"
            data = rows[0].get("data")
            return bytes(data) if data else None, rows[0].get("mime") or "image/jpeg"

    def add_image(self, dataset_id: int, source_path: str, sha: str, data: bytes, mime: str,
                  width: int, height: int, camera: str = "") -> int:
        with self.lock:
            self._open_locked()
            sql = (
                "INSERT OR IGNORE INTO training_image(dataset_id,source_path,sha256,width,height,size_bytes,mime,data,imported_at,annotated,split,camera) "
                "VALUES(:d,:s,:h,:w,:ht,:sz,:m,:data,:t,0,'',:cam)"
                if self.backend == "sqlite"
                else "INSERT IGNORE INTO training_image(dataset_id,source_path,sha256,width,height,size_bytes,mime,data,imported_at,annotated,split,camera) "
                "VALUES(%(d)s,%(s)s,%(h)s,%(w)s,%(ht)s,%(sz)s,%(m)s,%(data)s,%(t)s,0,'',%(cam)s)"
            )
            cur = self._execute(
                sql,
                {
                    "d": dataset_id,
                    "s": source_path,
                    "h": sha,
                    "w": width,
                    "ht": height,
                    "sz": len(data or b""),
                    "m": mime or "image/jpeg",
                    "data": data or b"",
                    "t": now_ms(),
                    "cam": camera or "",
                },
            )
            if self.backend == "sqlite":
                inserted = bool(self._execute("SELECT changes() AS c", fetch=True)[0]["c"])
            else:
                inserted = bool(getattr(cur, "rowcount", 0))
            return int(cur.lastrowid or 0) if inserted else 0

    def find_image_by_sha(self, dataset_id: int, sha: str) -> Optional[dict[str, Any]]:
        with self.lock:
            self._open_locked()
            rows = self._execute(
                "SELECT id,dataset_id,sha256 FROM training_image WHERE dataset_id=:d AND sha256=:h LIMIT 1",
                {"d": dataset_id, "h": sha},
                fetch=True,
            )
            return rows[0] if rows else None

    def delete_image(self, dataset_id: int, image_id: int) -> bool:
        with self.lock:
            self._open_locked()
            self._execute("DELETE FROM training_annotation WHERE image_id=:id", {"id": image_id})
            self._execute("DELETE FROM training_image_thumb WHERE image_id=:id", {"id": image_id})
            cur = self._execute(
                "DELETE FROM training_image WHERE id=:id AND dataset_id=:d",
                {"id": image_id, "d": dataset_id},
            )
            return cur.rowcount > 0

    def distinct_cameras(self, dataset_id: int) -> list[str]:
        with self.lock:
            self._open_locked()
            rows = self._execute(
                "SELECT DISTINCT camera FROM training_image WHERE dataset_id=:d AND camera IS NOT NULL AND camera<>'' ORDER BY camera",
                {"d": dataset_id},
                fetch=True,
            )
            return [str(r["camera"]) for r in rows]

    def backfill_cameras(self, camera_names: list[str]) -> int:
        from .image_utils import resolve_camera

        if not camera_names:
            return 0
        with self.lock:
            self._open_locked()
            rows = self._execute(
                "SELECT id, source_path FROM training_image WHERE camera IS NULL OR camera=''",
                fetch=True,
            )
            updated = 0
            for row in rows:
                camera = resolve_camera(str(row.get("source_path") or ""), camera_names)
                if camera:
                    cur = self._execute(
                        "UPDATE training_image SET camera=:c WHERE id=:id",
                        {"c": camera, "id": row["id"]},
                    )
                    updated += int(cur.rowcount or 0)
            return updated

    # ------------- 缩略图 -------------

    def get_thumb(self, image_id: int) -> Optional[bytes]:
        with self.lock:
            self._open_locked()
            rows = self._execute("SELECT data FROM training_image_thumb WHERE image_id=:id", {"id": image_id}, fetch=True)
            if not rows:
                return None
            data = rows[0].get("data")
            return bytes(data) if data else None

    def save_thumb(self, image_id: int, width: int, height: int, data: bytes) -> None:
        with self.lock:
            self._open_locked()
            if self.backend == "sqlite":
                self._execute(
                    "INSERT OR REPLACE INTO training_image_thumb(image_id,width,height,data) VALUES(:id,:w,:h,:data)",
                    {"id": image_id, "w": width, "h": height, "data": data},
                )
            else:
                self._execute(
                    "REPLACE INTO training_image_thumb(image_id,width,height,data) VALUES(%(id)s,%(w)s,%(h)s,%(data)s)",
                    {"id": image_id, "w": width, "h": height, "data": data},
                )

    # ------------- 标注 -------------

    def get_annotation_json(self, image_id: int) -> tuple[Optional[str], int, str]:
        with self.lock:
            self._open_locked()
            rows = self._execute(
                "SELECT xany_json_gz,shape_count,classify_label FROM training_annotation WHERE image_id=:id",
                {"id": image_id},
                fetch=True,
            )
            if not rows:
                return None, 0, ""
            raw = rows[0].get("xany_json_gz")
            if not raw:
                return None, 0, ""
            text = gzip.decompress(bytes(raw)).decode("utf-8")
            return text, int(rows[0].get("shape_count") or 0), rows[0].get("classify_label") or ""

    def save_annotation(self, image_id: int, dataset_id: int, gz: bytes, shape_count: int,
                        classify_label: str, saved_by: str = "web") -> None:
        with self.lock:
            self._open_locked()
            if self.backend == "sqlite":
                self._execute(
                    "INSERT OR REPLACE INTO training_annotation(image_id,dataset_id,xany_json_gz,shape_count,classify_label,saved_at,saved_by) "
                    "VALUES(:id,:d,:gz,:sc,:cl,:t,:by)",
                    {"id": image_id, "d": dataset_id, "gz": gz, "sc": shape_count, "cl": classify_label, "t": now_ms(), "by": saved_by},
                )
            else:
                self._execute(
                    "REPLACE INTO training_annotation(image_id,dataset_id,xany_json_gz,shape_count,classify_label,saved_at,saved_by) "
                    "VALUES(%(id)s,%(d)s,%(gz)s,%(sc)s,%(cl)s,%(t)s,%(by)s)",
                    {"id": image_id, "d": dataset_id, "gz": gz, "sc": shape_count, "cl": classify_label, "t": now_ms(), "by": saved_by},
                )
            self._execute("UPDATE training_image SET annotated=1 WHERE id=:id", {"id": image_id})
            self._execute("UPDATE training_dataset SET updated_at=:ua WHERE id=:d", {"ua": now_ms(), "d": dataset_id})

    def delete_annotation(self, image_id: int) -> None:
        with self.lock:
            self._open_locked()
            self._execute("DELETE FROM training_annotation WHERE image_id=:id", {"id": image_id})
            cur = self._execute("UPDATE training_image SET annotated=0 WHERE id=:id", {"id": image_id})
            dataset = self._execute("SELECT dataset_id FROM training_image WHERE id=:id", {"id": image_id}, fetch=True)
            if dataset:
                self._execute("UPDATE training_dataset SET updated_at=:ua WHERE id=:d", {"ua": now_ms(), "d": dataset[0]["dataset_id"]})
            return int(cur.rowcount or 0)

    # ------------- 任务 -------------

    def create_task(self, dataset_id: int, kind: str, fmt: str, target_dir: str, total: int) -> int:
        with self.lock:
            self._open_locked()
            cur = self._execute(
                "INSERT INTO training_task(dataset_id,kind,format,target_dir,status,image_total,image_done,error,created_at,finished_at) "
                "VALUES(:d,:k,:f,:td,'running',:total,0,NULL,:ca,NULL)",
                {"d": dataset_id, "k": kind, "f": fmt, "td": target_dir, "total": total, "ca": now_ms()},
            )
            return int(cur.lastrowid)

    def get_task(self, task_id: int) -> Optional[dict[str, Any]]:
        with self.lock:
            self._open_locked()
            rows = self._execute(
                "SELECT id,dataset_id,kind,format,target_dir,status,image_total,image_done,error,created_at,finished_at "
                "FROM training_task WHERE id=:id",
                {"id": task_id},
                fetch=True,
            )
            return rows[0] if rows else None

    def update_task(self, task_id: int, status: str, done: int = 0, error: str = "",
                    finished: bool = False, target_dir: Optional[str] = None, total: Optional[int] = None) -> None:
        with self.lock:
            self._open_locked()
            params: dict[str, Any] = {"id": task_id, "status": status, "done": done, "error": error or None, "fa": now_ms() if finished else None}
            sets = ["status=:status", "image_done=:done", "error=:error"]
            if finished:
                sets.append("finished_at=:fa")
            if target_dir is not None:
                sets.append("target_dir=:td")
                params["td"] = target_dir
            if total is not None:
                sets.append("image_total=:total")
                params["total"] = total
            self._execute("UPDATE training_task SET " + ",".join(sets) + " WHERE id=:id", params)

    def find_active_task(self, dataset_id: int, kind: str) -> int:
        with self.lock:
            self._open_locked()
            rows = self._execute(
                "SELECT id FROM training_task WHERE dataset_id=:d AND kind=:k AND status IN ('running','pending') ORDER BY id DESC LIMIT 1",
                {"d": dataset_id, "k": kind},
                fetch=True,
            )
            return int(rows[0]["id"]) if rows else 0

    # ------------- 训练历史（训练产出的模型与参数） -------------

    def save_training_run(self, run: dict[str, Any], model_json: str, weights: bytes) -> int:
        model_gz = gzip.compress((model_json or "").encode("utf-8"))
        weights_gz = gzip.compress(weights or b"")
        ts = now_ms()
        with self.lock:
            self._open_locked()
            cur = self._execute(
                """
INSERT INTO training_run(run_key,name,task,arch,det_arch,seg_arch,input_size,classes_json,config_json,
                         history_json,metrics_json,status,error,backend,tfjs_version,weights_bytes,
                         model_json_gz,weights_gz,created_at,updated_at)
VALUES(:run_key,:name,:task,:arch,:det_arch,:seg_arch,:input_size,:classes_json,:config_json,
       :history_json,:metrics_json,:status,:error,:backend,:tfjs_version,:weights_bytes,
       :model_json_gz,:weights_gz,:created_at,:updated_at)
""",
                {
                    "run_key": run.get("runKey") or "",
                    "name": run.get("name") or "",
                    "task": run.get("task") or "classify",
                    "arch": run.get("arch") or "",
                    "det_arch": run.get("detArch") or "",
                    "seg_arch": run.get("segArch") or "",
                    "input_size": int(run.get("inputSize") or 0),
                    "classes_json": json.dumps(run.get("classes") or [], ensure_ascii=False),
                    "config_json": json.dumps(run.get("config") or {}, ensure_ascii=False),
                    "history_json": json.dumps(run.get("history") or [], ensure_ascii=False),
                    "metrics_json": json.dumps(run.get("metrics") or {}, ensure_ascii=False),
                    "status": run.get("status") or "success",
                    "error": run.get("error") or "",
                    "backend": run.get("backend") or "",
                    "tfjs_version": run.get("tfjsVersion") or "",
                    "weights_bytes": len(weights or b""),
                    "model_json_gz": model_gz,
                    "weights_gz": weights_gz,
                    "created_at": ts,
                    "updated_at": ts,
                },
            )
            return int(cur.lastrowid or 0)

    def list_training_runs(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.lock:
            self._open_locked()
            return self._execute(
                """
SELECT id,run_key,name,task,arch,det_arch,seg_arch,input_size,classes_json,config_json,history_json,
       metrics_json,status,error,backend,tfjs_version,weights_bytes,created_at,updated_at,
       CASE WHEN model_json_gz IS NOT NULL THEN 1 ELSE 0 END AS has_model
FROM training_run ORDER BY created_at DESC, id DESC LIMIT :limit
""",
                {"limit": max(1, int(limit))},
                fetch=True,
            )

    def get_training_run(self, run_id: int) -> Optional[dict[str, Any]]:
        with self.lock:
            self._open_locked()
            rows = self._execute(
                """
SELECT id,run_key,name,task,arch,det_arch,seg_arch,input_size,classes_json,config_json,
       history_json,metrics_json,status,error,backend,tfjs_version,weights_bytes,created_at,updated_at,
       CASE WHEN model_json_gz IS NOT NULL THEN 1 ELSE 0 END AS has_model
FROM training_run WHERE id=:id
""",
                {"id": int(run_id)},
                fetch=True,
            )
            return rows[0] if rows else None

    def get_training_run_payload(self, run_id: int) -> Optional[tuple[str, bytes]]:
        with self.lock:
            self._open_locked()
            rows = self._execute(
                "SELECT model_json_gz,weights_gz FROM training_run WHERE id=:id",
                {"id": int(run_id)},
                fetch=True,
            )
            if not rows:
                return None
            row = rows[0]
            model_raw = row.get("model_json_gz")
            weights_raw = row.get("weights_gz")
            model_json = gzip.decompress(bytes(model_raw)).decode("utf-8") if model_raw else ""
            weights = gzip.decompress(bytes(weights_raw)) if weights_raw else b""
            return model_json, weights

    def delete_training_run(self, run_id: int) -> bool:
        with self.lock:
            self._open_locked()
            cur = self._execute("DELETE FROM training_run WHERE id=:id", {"id": int(run_id)})
            return cur.rowcount > 0

    # ------------- 数据集快照（锁定训练时的数据与标注状态） -------------

    def _snapshot_state_locked(self, dataset_id: int) -> dict[str, Any]:
        """计算数据集当前内容指纹与统计。

        指纹覆盖图片 ID/内容哈希/大小/划分、数据集类别，以及标注保存时间、形状数与分类标签。
        任一图片增删、替换、重新标注或类别调整都会改变指纹，用于训练复现与变更审计。
        """
        rows = self._execute(
            "SELECT id,sha256,size_bytes,annotated,COALESCE(split,'') AS split "
            "FROM training_image WHERE dataset_id=:d ORDER BY id",
            {"d": dataset_id},
            fetch=True,
        )
        digest = hashlib.sha256()
        split_counts: dict[str, int] = {}
        annotated_count = 0
        byte_size = 0
        for row in rows:
            split = str(row.get("split") or "")
            digest.update(
                f"{row['id']}:{row.get('sha256')}:{row.get('size_bytes')}:{split}\n".encode("utf-8")
            )
            key = split or "未划分"
            split_counts[key] = split_counts.get(key, 0) + 1
            annotated_count += int(row.get("annotated") or 0)
            byte_size += int(row.get("size_bytes") or 0)

        classes = self._execute(
            "SELECT name,tool FROM training_dataset_class WHERE dataset_id=:d ORDER BY sort_order,id",
            {"d": dataset_id},
            fetch=True,
        )
        for item in classes:
            digest.update(f"{item.get('name')}:{item.get('tool')}\n".encode("utf-8"))

        annotations = self._execute(
            "SELECT image_id,saved_at,shape_count,COALESCE(classify_label,'') AS label "
            "FROM training_annotation WHERE dataset_id=:d ORDER BY image_id",
            {"d": dataset_id},
            fetch=True,
        )
        label_counts: dict[str, int] = {}
        for item in annotations:
            label = str(item.get("label") or "")
            digest.update(
                f"a:{item.get('image_id')}:{item.get('saved_at')}:{item.get('shape_count')}\n".encode("utf-8")
            )
            if label:
                label_counts[label] = label_counts.get(label, 0) + 1

        class_counts = [
            {
                "name": str(c.get("name") or ""),
                "tool": str(c.get("tool") or ""),
                "count": label_counts.get(str(c.get("name") or ""), 0),
            }
            for c in classes
        ]
        known = {str(c.get("name") or "") for c in classes}
        for label, count in sorted(label_counts.items()):
            if label not in known:
                class_counts.append({"name": label, "tool": "", "count": count})

        return {
            "digest": digest.hexdigest(),
            "image_count": len(rows),
            "annotated_count": annotated_count,
            "byte_size": byte_size,
            "class_count": len(classes),
            "class_counts": class_counts,
            "split_counts": split_counts,
        }

    def dataset_snapshot_state(self, dataset_id: int) -> dict[str, Any]:
        with self.lock:
            self._open_locked()
            return self._snapshot_state_locked(dataset_id)

    def create_dataset_snapshot(self, dataset_id: int, name: str = "", note: str = "") -> dict[str, Any]:
        with self.lock:
            self._open_locked()
            if not self.get_dataset(dataset_id):
                raise ValueError("数据集不存在")
            state = self._snapshot_state_locked(dataset_id)
            ts = now_ms()
            title = str(name or "").strip() or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts / 1000))
            cur = self._execute(
                "INSERT INTO training_dataset_snapshot(dataset_id,name,note,digest,image_count,annotated_count,"
                "byte_size,class_count,class_counts_json,split_json,created_at) "
                "VALUES(:d,:name,:note,:digest,:ic,:ac,:bs,:cc,:ccj,:sj,:t)",
                {
                    "d": dataset_id,
                    "name": title[:191],
                    "note": str(note or "")[:2000],
                    "digest": state["digest"],
                    "ic": state["image_count"],
                    "ac": state["annotated_count"],
                    "bs": state["byte_size"],
                    "cc": state["class_count"],
                    "ccj": json.dumps(state["class_counts"], ensure_ascii=False),
                    "sj": json.dumps(state["split_counts"], ensure_ascii=False),
                    "t": ts,
                },
            )
            row = self.get_dataset_snapshot(int(cur.lastrowid or 0))
            if row is None:
                raise RuntimeError("快照写入后读取失败")
            return row

    def list_dataset_snapshots(self, dataset_id: int, limit: int = 100) -> list[dict[str, Any]]:
        with self.lock:
            self._open_locked()
            return self._execute(
                "SELECT s.*, d.name AS dataset_name FROM training_dataset_snapshot s "
                "LEFT JOIN training_dataset d ON d.id=s.dataset_id "
                "WHERE s.dataset_id=:d ORDER BY s.created_at DESC, s.id DESC LIMIT :limit",
                {"d": dataset_id, "limit": max(1, int(limit))},
                fetch=True,
            )

    def get_dataset_snapshot(self, snapshot_id: int) -> Optional[dict[str, Any]]:
        with self.lock:
            self._open_locked()
            rows = self._execute(
                "SELECT s.*, d.name AS dataset_name FROM training_dataset_snapshot s "
                "LEFT JOIN training_dataset d ON d.id=s.dataset_id WHERE s.id=:id",
                {"id": int(snapshot_id)},
                fetch=True,
            )
            return rows[0] if rows else None

    def delete_dataset_snapshot(self, snapshot_id: int) -> bool:
        with self.lock:
            self._open_locked()
            cur = self._execute(
                "DELETE FROM training_dataset_snapshot WHERE id=:id",
                {"id": int(snapshot_id)},
            )
            return cur.rowcount > 0

    def compare_dataset_snapshot(self, snapshot_id: int) -> Optional[dict[str, Any]]:
        snapshot = self.get_dataset_snapshot(snapshot_id)
        if not snapshot:
            return None
        current = self.dataset_snapshot_state(int(snapshot["dataset_id"]))
        delta = {
            "image_count": current["image_count"] - int(snapshot.get("image_count") or 0),
            "annotated_count": current["annotated_count"] - int(snapshot.get("annotated_count") or 0),
            "byte_size": current["byte_size"] - int(snapshot.get("byte_size") or 0),
            "class_count": current["class_count"] - int(snapshot.get("class_count") or 0),
        }
        return {
            "snapshot": snapshot,
            "current": current,
            "changed": current["digest"] != str(snapshot.get("digest") or ""),
            "delta": delta,
        }

    def close(self) -> None:
        with self.lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None


def gzip_text(text: str) -> bytes:
    return gzip.compress(text.encode("utf-8"))


def parse_json_body(body: bytes) -> Any:
    if not body:
        return {}
    text = body.decode("utf-8-sig")
    return json.loads(text)
