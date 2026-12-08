# -*- coding: utf-8 -*-
"""仿真子包：多地形高程场、车辆动力学、传感器合成与场景序列。

设计原则（对应任务书强约束 5 与 DECISION_LOG D-002）：
    - 使用**物理动力学模型**而非脚本化轨迹；
    - 低附着与坡道工况必须产生真实的侧滑与垂向速度，标签不得人为置零；
    - 所有参数由场景配置显式传入，模块内不设可调默认值。
"""

from __future__ import annotations

from .terrain import (
    CompositeTerrain,
    CrossSlopeTerrain,
    FlatTerrain,
    FrictionField,
    IrregularTerrain,
    RoughTerrain,
    SlopeTerrain,
    SpeedBumpTerrain,
    TerrainCatalog,
    TerrainField,
)
from .vehicle import Control, Telemetry, VehicleParams, VehicleState, curvature_steering, step
from .sensors import ImuParams, ImuSample, ImuSimulator, LidarFrame, LidarParams, LidarSimulator, SensorMount
from .scenarios import (
    ControllerParams,
    Route,
    ScenarioConfig,
    build_routes,
    build_terrain_catalog,
    track_control,
)
from .runner import SimulationResult, run_scenario, save_result

__all__ = [
    "CompositeTerrain",
    "Control",
    "ControllerParams",
    "CrossSlopeTerrain",
    "FlatTerrain",
    "FrictionField",
    "ImuParams",
    "ImuSample",
    "ImuSimulator",
    "IrregularTerrain",
    "LidarFrame",
    "LidarParams",
    "LidarSimulator",
    "RoughTerrain",
    "Route",
    "ScenarioConfig",
    "SensorMount",
    "SimulationResult",
    "SlopeTerrain",
    "SpeedBumpTerrain",
    "Telemetry",
    "TerrainCatalog",
    "TerrainField",
    "VehicleParams",
    "VehicleState",
    "build_routes",
    "build_terrain_catalog",
    "curvature_steering",
    "run_scenario",
    "save_result",
    "step",
    "track_control",
]
