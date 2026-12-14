from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .paths import default_config_path, default_db_path, default_export_root

# 配置版本：每次默认值发生会影响行为的变更时递增。未版本化或低于此值的旧配置
# 会在 load_config 时执行迁移，避免历史默认值被深度合并永久保留、导致新默认
# （监听 0.0.0.0、默认启用 MariaDB、MQTT 端口 8907 等）无法生效。
# v2：host/allow_lan/mariadb 迁移到新默认值
# v3：MQTT 旧默认端口 1883 纠正为现场 broker 的 8907
CURRENT_CONFIG_VERSION = 3


@dataclass
class MariaDBConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8306
    user: str = "justsmart"
    password: str = "justsmart"
    database: str = "edge_intelligence"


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
        "cli": "/justsmart/edgeintelligence/cli/raw",
    })


@dataclass
class HumanConfig:
    """人工处理队列：未接入模型时由操作员在倒计时内完成标注并回执 MQTT。"""

    enabled: bool = True
    timeout_ms: int = 60000
    dataset_name: str = "人工处理标注"


@dataclass
class ServiceConfig:
    config_version: int = CURRENT_CONFIG_VERSION
    host: str = "0.0.0.0"
    port: int = 19090
    allow_lan: bool = True
    token: str = ""
    database_name_prefix: str = "EdgeIntelligence"
    db_path: str = ""
    export_root: str = ""
    image_scan_root: str = ""
    thumb_max_edge: int = 240
    max_blob_bytes: int = 12 * 1024 * 1024
    # 动画 AVIF 扫描时自动拆帧入库：单文件最多拆多少帧（0 表示不限制），以及每帧 JPEG 质量
    animated_max_frames: int = 0
    animated_frame_quality: int = 95
    camera_names: list[str] = field(default_factory=list)
    mariadb: MariaDBConfig = field(default_factory=MariaDBConfig)
    mqtt: MqttConfig = field(default_factory=MqttConfig)
    human: HumanConfig = field(default_factory=HumanConfig)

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


def _migrate(data: dict[str, Any], loaded_version: int | None) -> None:
    """将旧版本/未版本化的配置迁移到当前默认值。

    load_config 会把已存在的 config.json 深度合并到默认值之上，历史默认值会因此
    被永久保留，导致新版本默认值无法生效（例如 host 停在 127.0.0.1、allow_lan
    停在 False、mariadb.enabled 停在 False）。

    这里仅重置那些默认值发生过行为变更、且旧配置一定是自动生成而非用户手改的字段
    （host / allow_lan / mariadb 整块）；token、camera_names、db_path 等
    用户可能自定义的字段保持不动。已是当前版本的配置不做任何改动。
    """
    if loaded_version is not None and loaded_version >= CURRENT_CONFIG_VERSION:
        return
    fresh = asdict(ServiceConfig())
    version = loaded_version if isinstance(loaded_version, int) else 0
    if version < 2:
        data["host"] = fresh["host"]
        data["allow_lan"] = fresh["allow_lan"]
        data["mariadb"] = fresh["mariadb"]
    if version < 3:
        # 旧默认端口 1883 与现场 broker（8907）不符，仅当仍停留在历史默认值时纠正，
        # 不覆盖用户自定义的 broker 端口。
        mqtt = data.get("mqtt")
        if isinstance(mqtt, dict) and str(mqtt.get("port")) == "1883":
            mqtt["port"] = fresh["mqtt"]["port"]
    data["config_version"] = CURRENT_CONFIG_VERSION


def load_config(path: str | Path | None = None) -> ServiceConfig:
    config_path = Path(path) if path else default_config_path()
    data = asdict(ServiceConfig())
    loaded_version: int | None = None
    if config_path.exists():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                loaded_version = loaded.get("config_version")
                _deep_update(data, loaded)
        except Exception:
            # 配置损坏不阻塞服务，使用默认值并由调用方记录日志
            pass
    _migrate(data, loaded_version)
    mariadb = MariaDBConfig(**data.pop("mariadb", {}))
    mqtt = MqttConfig(**data.pop("mqtt", {}))
    human = HumanConfig(**data.pop("human", {}))
    config = ServiceConfig(**data, mariadb=mariadb, mqtt=mqtt, human=human)
    if not config.mariadb.database:
        config.mariadb.database = config.database_name_prefix
    # 记录实际加载路径，运行时保存配置时写回同一文件（支持 --config 自定义路径）
    config.config_path = str(config_path)
    save_config(config, config_path)
    return config


def save_config(config: ServiceConfig, path: str | Path | None = None) -> None:
    if path is None:
        path = getattr(config, "config_path", "") or None
    config_path = Path(path) if path else default_config_path()
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps(asdict(config), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
