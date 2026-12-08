# KITTI Raw 适配器设计（阶段 9）

- 代码：`python/nhc_lio/data/kitti.py`（`KittiRawAdapter`、`KittiRawConfig`）
- 测试：`tests/python/test_kitti_adapter.py`（5 项，全部通过，使用合成夹具）
- 状态：**接口已实现，真实数据尚未实测**（本阶段按任务书要求**未下载任何 KITTI 数据**）

## 一、读取的文件布局（`*_sync` drive）

```
<drive>/
├── velodyne_points/
│   ├── data/0000000000.bin      # float32 N×4: x,y,z,reflectance
│   └── timestamps.txt           # 每帧起始 UTC 时间
├── oxts/
│   ├── data/0000000000.txt      # 30 维 (lat,lon,alt,roll,pitch,yaw,vn,ve,vf,vl,vu,...)
│   └── timestamps.txt           # 100 Hz
└── calib_imu_to_velo.txt        # R(3×3), T(3×1)：IMU→Velodyne
```

`calib_velo_to_cam.txt` 用于相机投影，本适配器不需要，但保留给后续可视化。

## 二、核心处理

| 项 | 方法 | 性质 |
| --- | --- | --- |
| 点云解析 | `np.fromfile(float32).reshape(-1,4)`，长度非 4 倍数即报错 | 原始 |
| 量程裁剪 | 保留 `[lidar_range_min, lidar_range_max]`（默认 1~120 m） | 工程 |
| **ring** | 垂直角 `asin(z/r)`，在 HDL-64E FOV（−24.8°~+2.0°）内线性分 64 档 | **估算**（`.bin` 无该字段） |
| **逐点时间** | 方位角 `atan2(y,x)` 归一化后映射到扫描周期（默认 0.1 s），按时间升序排序 | **估算**（假定匀速旋转） |
| 姿态 | OXTS `roll/pitch/yaw`（rad） | 原始 |
| 速度 | `(vf, vl, vu)` → 经 `R_imu→velo` 旋转后取 y/z 分量 | 原始 + 标定变换 |
| 加速度/角速度 | 由速度/姿态**差分**得到 | **派生**（KITTI 无 100 Hz 加速度计直读） |
| 位置 | 原始 `lat/lon/alt`（**未做墨卡托投影**，仅占位） | 原始（未换算） |

## 三、已知限制（必须随数据引用）

1. `ring` 与逐点时间均为**几何估算**，与真实 HDL-64E 的 64 束非均匀间距存在偏差（上限误差在垂直角 1° 量级）；
2. OXTS 的 `vf/vl/vu` 本身已在载体坐标系，本适配器仍做一次标定旋转以与 IMU/LiDAR 坐标系一致，
   并通过「旋转保模长」测试验证；若标定文件缺失则直接报错（不静默跳过）；
3. `imu_acc` / `imu_gyr` 为差分派生量，**不能**当作传感器原始读数用于零偏分析；
4. 未实现：GPS 因子所需的地理投影、点云去畸变（需逐点时间，已在估算中提供）。

## 四、错误处理约定

- 缺文件 → `FileNotFoundError`（含路径）；
- 点云长度非 4 的倍数 → `ValueError`；
- OXTS 字段数 ≠ 30 → `ValueError`；
- 标定键缺失 → `KeyError`；
- 未知序列 ID → `KeyError`。

全部覆盖于 `tests/python/test_kitti_adapter.py`（含缺文件、字段数异常两个负例）。

## 五、下一步（需用户确认）

如需真实数据验证：确认下载范围（建议先 1 个 `*_sync` drive，约 3~10 GB），
下载后运行 `python -c "from nhc_lio.data.kitti import ..."` 的适配器读取与质检即可，
届时报告中的「真实数据尚未实测」将更新为实测结论。
