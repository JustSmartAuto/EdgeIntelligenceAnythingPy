from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .paths import default_config_path, default_db_path, default_export_root


@dataclass
class MariaDBConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8306
    user: str = "justsmart"
    password: str = "justsmart"
    database: str = "edgeintelligence"


@dataclass
class MqttConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8907
    username: str = ""
    password: str = ""
    client_id_prefix: str = "edgeintelligence"
    qos: int = 1
    keepalive: int = 30
    return_image_data: bool = False
    topics: dict[str, str] = field(default_factory=lambda: {
        "segment": "/justsmart/edgeintelligence/segment/raw",
        "classify": "/justsmart/edgeintelligence/classify/raw",
        "locate": "/justsmart/edgeintelligence/locate/raw",
    })


@dataclass
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 19090
    allow_lan: bool = False
    token: str = ""
    database_name_prefix: str = "EdgeIntelligence"
    db_path: str = ""
    export_root: str = ""
    image_scan_root: str = ""
    thumb_max_edge: int = 240
    max_blob_bytes: int = 12 * 1024 * 1024
    camera_names: list[str] = field(default_factory=list)
    mariadb: MariaDBConfig = field(default_factory=MariaDBConfig)
    mqtt: MqttConfig = field(default_factory=MqttConfig)

    def resolved_db_path(self) -> Path:
        if self.db_path:
            return Path(self.db_path)
        return default_db_path(self.database_name_prefix)

    def resolved_export_root(self) -> Path:
        if self.export_root:
            return Path(self.export_root)
        return default_export_root()


def _deep_update(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None) -> ServiceConfig:
    config_path = Path(path) if path else default_config_path()
    data = asdict(ServiceConfig())
    if config_path.exists():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                _deep_update(data, loaded)
        except Exception:
            # 配置损坏不阻塞服务，使用默认值并由调用方记录日志
            pass
    mariadb = MariaDBConfig(**data.pop("mariadb", {}))
    mqtt = MqttConfig(**data.pop("mqtt", {}))
    config = ServiceConfig(**data, mariadb=mariadb, mqtt=mqtt)
    if not config.mariadb.database:
        config.mariadb.database = config.database_name_prefix
    save_config(config, config_path)
    return config


def save_config(config: ServiceConfig, path: str | Path | None = None) -> None:
    config_path = Path(path) if path else default_config_path()
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps(asdict(config), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
