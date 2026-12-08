# NHC-LIO 集成补丁说明（构造完成，未应用）

- 目标文件：`ros2_ws/src/lio_sam/src/mapOptimization.cpp`（上游 `237878d5` 快照）
- 状态：**补丁片段已编写、未应用**。原因：本机无 ROS 2 / GTSAM（B1），无法编译验证；
  且应用后会改变上游快照字节，与 `third_party/UPSTREAM_FILES.sha256` 的「零改动快照」前提冲突。
- 应用时机：环境就绪后一次性应用 → 重算校验清单 → 全量回归 → 记录到 `CHANGELOG_CN`。

---

## 一、改动清单（共 4 处，预计 +120~180 行）

| # | 位置（锚点） | 改动 |
| --- | --- | --- |
| 1 | 文件头 `#include <gtsam/nonlinear/ISAM2.h>` 之后 | `#include <lio_sam/nhc_factor.hpp>`、`#include <deque>` |
| 2 | 类成员区（`std::mutex mtxLoopInfo;` 之后） | NHC 观测缓存、统计计数、参数句柄 |
| 3 | 成员函数区（`addLoopFactor()` 之后） | 新增 `addNHCFactor()` |
| 4 | `saveKeyFramesAndFactor()` 内、`addLoopFactor();` 与 `isam->update(...)` 之间 | 插入 `addNHCFactor();` |

> 选择该位置的理由见《LIO-SAM 源码改造点分析》§4.1 与《NHC 因子图集成设计》§三。

## 二、代码片段

### 2.1 头文件与成员

```cpp
// NHC-LIO BEGIN
#include <lio_sam/nhc_factor.hpp>
#include <deque>

// —— 成员（类内）——
struct NhcObservationMsg
{
  double stamp;
  uint32_t keyframe_index;
  double v_lat;
  double v_up;
  double sigma_lat;
  double sigma_up;
  double confidence;
  bool window_valid;
};

std::deque<NhcObservationMsg> nhcQueue;      // 按时间戳检索
size_t nhcSkippedNoObservation = 0;          // 中文统计：无观测跳过次数
size_t nhcAppliedFactorCount = 0;            // 中文统计：成功加入因子次数
double nhcTimeAlignTolerance = 0.05;         // 由参数注入（单位 s）
// NHC-LIO END
```

### 2.2 新增 `addNHCFactor()`

```cpp
// NHC-LIO BEGIN
void addNHCFactor()
{
    if (!nhcEnable) {                                  // 参数：总开关，默认 false 保证可退化
        return;
    }
    if (cloudKeyPoses3D->points.empty() || nhcQueue.empty()) {
        ++nhcSkippedNoObservation;
        RCLCPP_WARN_STREAM_THROTTLE(get_logger(), *get_clock(), 2000,
            "跳过 NHC 因子：尚无有效观测（累计 " << nhcSkippedNoObservation << " 次）");
        return;
    }

    const size_t j = cloudKeyPoses3D->size();          // 新关键帧索引
    if (j == 0) { return; }
    const size_t i = j - 1;
    const double t_j = timeLaserInfoCur;
    const double t_i = cloudKeyPoses6D->points[i].time;
    const double tau = t_j - t_i;
    if (!(tau > 0.0)) { return; }

    // 取时间最接近的观测（禁止按到达顺序绑定）
    auto best = nhcQueue.end();
    double best_gap = std::numeric_limits<double>::infinity();
    for (auto it = nhcQueue.begin(); it != nhcQueue.end(); ++it) {
        const double gap = std::abs(it->stamp - t_j);
        if (gap < best_gap) { best_gap = gap; best = it; }
    }
    if (best == nhcQueue.end() || best_gap > nhcTimeAlignTolerance || !best->window_valid) {
        ++nhcSkippedNoObservation;
        RCLCPP_WARN_STREAM_THROTTLE(get_logger(), *get_clock(), 2000,
            "跳过 NHC 因子：观测与关键帧时间不匹配（间隔 " << best_gap << " s）");
        return;
    }

    const auto noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(2) << best->sigma_lat, best->sigma_up).finished());

    gtSAMgraph.add(nhc_lio::NhcFactor(
        X(i), X(j), tau, best->v_lat, best->v_up, noise, 1e-6));

    ++nhcAppliedFactorCount;
    nhcQueue.erase(nhcQueue.begin(), std::next(best));  // 清理旧观测，保留最新
}
// NHC-LIO END
```

### 2.3 插入调用

```cpp
        addOdomFactor();
        addNHCFactor();      // NHC-LIO：必须在 isam->update() 之前
        addGPSFactor();
        addLoopFactor();
```

## 三、参数（全部由 `main()` 生成 YAML 注入，禁止硬编码）

| 参数 | 类型 | 默认（工程选择） | 说明 |
| --- | --- | --- | --- |
| `nhcEnable` | bool | false | 总开关；false 时行为与上游完全一致 |
| `nhcTimeAlignTolerance` | double | 0.05 s | 观测与关键帧最大时间偏差 |
| `nhcSigmaMin/Max` | double | 1e-3 / 1.0 m/s | 自适应噪声上下限 |
| `nhcScaleY` | double | 1.0 | 式 (16) 的 $S_Y$ |
| `nhcMode` | string | `adaptive` | `zero` / `fixed` / `adaptive` / `oracle` |

## 四、应用后的验收步骤

1. `colcon build --symlink-install`（4 个节点全部通过）；
2. `nhcEnable=false` 跑基线，轨迹与未打补丁版本逐位一致（回归）；
3. `nhcEnable=true, nhcMode=zero`（NHC-LIO-I）→ 高程漂移应低于基线；
4. 打印 `nhcAppliedFactorCount` 与 `nhcSkippedNoObservation`，核对因子插入率；
5. 重算 `third_party/UPSTREAM_FILES.sha256` 并把改动记入 `CHANGELOG_CN`。

## 五、回滚方式

- 所有代码均在 `// NHC-LIO BEGIN` / `// NHC-LIO END` 之间，删除标记块即恢复上游行为；
- 新增的 `nhc_factor.hpp` 为独立文件，删除后不影响上游编译。
