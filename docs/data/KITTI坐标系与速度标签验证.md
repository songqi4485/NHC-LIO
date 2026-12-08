# KITTI 坐标系与速度标签验证（阶段 9）

- 目的：说明「为什么不能直接把 OXTS 的 `vl/vu` 当作 NHC 标签」，以及本适配器如何验证变换的正确性
- 代码：`python/nhc_lio/data/kitti.py::KittiRawAdapter.load_sequence`
- 测试：`tests/python/test_kitti_adapter.py::test_速度变换保持模长且确经旋转`

## 一、坐标系链条

| 坐标系 | 定义 | 来源 |
| --- | --- | --- |
| OXTS / 载体 | x 前、y 左、z 上 | KITTI `oxts` 的 `vf/vl/vu`、`roll/pitch/yaw` |
| Velodyne | x 前、y 左、z 上（与载体差一个安装旋转） | `calib_imu_to_velo.txt` 的 `R`、`T` |
| 相机（cam0） | x 右、y 下、z 前 | `calib_velo_to_cam.txt`（本项目暂不用） |

`calib_imu_to_velo.txt` 给出 $T_{\text{velo}\leftarrow\text{imu}}$，即把 IMU（载体）系下的量表达为 Velodyne 系。

## 二、为什么必须做变换

1. OXTS 的 `vf/vl/vu` 已在**载体（IMU）系**，因此 `vl`、`vu` 在物理意义上确实就是「横向/垂向速度」；
2. 但本工程的 NHC 残差使用的是 **LiDAR/IMU 统一坐标系**（与 `SequenceData.velocity_body` 一致），
   而两者之间存在安装旋转（KITTI 实测该旋转**不是单位阵**）；
3. 若直接使用 `vl/vu`，在安装旋转非平凡时会引入与航向强耦合的系统误差 —— 这正是任务书要求「不得未经变换直接用」的原因。

## 三、本适配器的处理

```python
原始速度 = [vf, vl, vu]           # OXTS 载体系
旋转 = calib_imu_to_velo[:3,:3]    # IMU → Velodyne
velocity_body = 旋转 @ 原始速度
v_lat = velocity_body[1]; v_up = velocity_body[2]
```

## 四、验证方式（可复现）

| 断言 | 含义 | 测试 |
| --- | --- | --- |
| `velocity_body == R @ [vf,vl,vu]` | 变换确实执行，未被跳过 | `test_速度变换保持模长且确经旋转` |
| `‖velocity_body‖ == ‖原始速度‖` | 旋转不改变模长（数值一致性） | 同上 |
| `v_lat == velocity_body[1]`、`v_up == velocity_body[2]` | 标签取自变换后的分量 | 同上 |
| 缺标定文件 → `FileNotFoundError` | 不静默跳过变换 | `test_缺失文件报错` |

## 五、与仿真数据的差异（引用时必须标注）

| 项 | 仿真 | KITTI |
| --- | --- | --- |
| 标签来源 | 动力学真值（无噪声） | OXTS/RTK 后处理速度（含噪声、可能失锁） |
| 坐标系 | 无安装旋转（IMU=载体=LiDAR） | 存在 `calib_imu_to_velo` 旋转 |
| 标签精度 | 浮点精度 | 论文报 4.2 / 12 cm/s 量级（本工程未复测） |
| 时间基准 | 仿真时钟 | UTC 时间戳（需统一到相对时间） |

## 六、尚未验证的部分

- **真实数据未下载**，因此以上验证仅基于合成夹具（标定矩阵为人为给定）；
- 真实 KITTI 的 `calib_imu_to_velo` 旋转数值、OXTS 零点与时间同步误差，均需实测后复核；
- 报告与图表中**不得**把本适配器的仿真验证结果表述为「KITTI 实测」。
