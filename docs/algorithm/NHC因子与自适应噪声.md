# NHC 因子与自适应噪声（阶段 6）

- 代码：`python/nhc_lio/factors/nhc_factor.py`、`factors/adaptive_noise.py`、`optimization/pose_graph.py`、
  `ros2_ws/src/lio_sam/include/lio_sam/nhc_factor.hpp`（新增文件，未编译）
- 测试：`tests/python/test_nhc_factor.py`（17 项，全部通过）
- 状态：**数学实现与验证完成**；C++ 侧源码就绪、未编译（B1）

---

## 一、残差实现

$$
\mathbf{r}_v=\frac{1}{t_{ij}}\Big[\mathbf{R}_i^{\top}(\mathbf{p}_j-\mathbf{p}_i)\Big]_{lat,up}-\mathbf{v}^{net}_{lat,up}
$$

| 项 | 实现 | 校验 |
| --- | --- | --- |
| $\mathbf{p}_j-\mathbf{p}_i$ | `pose_j.pos - pose_i.pos` | 手算用例（纯平移）逐元素一致 |
| $\mathbf{R}_i^\top(\cdot)$ | `pose_i.rot.T @ d` | 同左 |
| 取 lat/up | `S = [[0,1,0],[0,0,1]]` | 横向=y、垂向=z（与 KITTI OXTS 一致） |
| $1/t_{ij}$ | 显式传入 `tau`，非正值即抛错 | `test_时间间隔非法报错` |

**注意**：论文式 (13) 印为 $R_i^T(p_i-p_j)$，与式 (14) 的 $(p_j-p_i)$ 冲突（差异表 T-01）。
本工程以 (14) 为准，`测试` 用手算值 $[0.15-0.1,\,-0.1+0.05]$ 固化该约定。

## 二、解析雅可比

局部坐标约定：**右扰动** $T(\xi)=T\circ\mathrm{Exp}(\xi)$，$\xi=[\theta(3),\rho(3)]$（角在前）。
（`se3.retract` 负责把 [θ,ρ] 换成 `se3_exp` 内部的 [ρ,θ] 顺序，避免列错位——这是本轮修掉的一个真实缺陷。）

$$
\frac{\partial r}{\partial\theta_i}=\frac{1}{\tau}S\,[u]_\times,\quad
\frac{\partial r}{\partial\rho_i}=-\frac{1}{\tau}S,\quad
\frac{\partial r}{\partial\theta_j}=0,\quad
\frac{\partial r}{\partial\rho_j}=\frac{1}{\tau}S\,R_i^{\top}R_j,
\qquad u=R_i^{\top}(p_j-p_i)
$$

### 有限差分验证（中心差分，$\varepsilon=10^{-6}$）

| 工况 | 结果 |
| --- | --- |
| 直行 / 左转 / 右转 | 最大绝对误差 < 1e-8 |
| 上坡 / 下坡 / 横坡 | < 1e-8 |
| 复合旋转 + 平移 | < 1e-8 |
| 60 组随机位姿 | < 1e-8 |

全部满足任务书要求（< 1e-5），实测优于要求 3 个数量级。
另含 `近零速度残差有界`（1e-6 位移下残差 < 1e-3 且有限）。

## 三、自适应噪声

$$
\sigma_{NHC}=\mathrm{clip}\big(\sigma_{\min}+v_{od}\,|\Delta d_a|\,S_Y,\ \sigma_{\min},\ \sigma_{\max}\big)
$$

| 项 | 取值来源 | 说明 |
| --- | --- | --- |
| $v_{od}$ | 相邻关键帧位移/时间（或体坐标系 x 速度） | 论文「点云匹配的前向速度」 |
| $\Delta d_a$ | 关键帧航向差（rad） | 论文「航向角变化」 |
| $S_Y$ | `main()` 显式（工程选择 U13，默认 1.0） | 扫描 0.1~10 做敏感性实验 |
| $\sigma_{\min}/\sigma_{\max}$ | `main()` 显式（默认 1e-3 / 1.0 m/s） | 防奇异（差异 T-04） |
| $\sigma$ 语义 | **标准差**，协方差 = σ² | 论文文字称 variance（差异 T-03），已显式换算 |

**测试证据**：静止（$v_{od}=\Delta d_a=0$）→ 取 $\sigma_{\min}$ 且方差 > 0；直行（$\Delta d_a=0$）→ 下界；
高速大转角 → 上界截断；中间段随 $|\Delta d_a|$ 单调；非法配置（σ_min≤0、σ_max<σ_min）抛错。

## 四、求解器（自研 SE(3) Gauss-Newton）

- 结构：节点 `Pose`、里程计边（6 维，数值雅可比）、NHC 边（2 维，**解析**雅可比）、首节点强先验；
- 稀疏正规方程 `(JᵀWJ+λI)δ = −JᵀW r`，`scipy.sparse.linalg.spsolve`；
- 更新 $T\leftarrow T\circ\mathrm{Exp}(\delta)$；残差发散即抛错。

### 行为验证

| 测试 | 结果 |
| --- | --- |
| 3 节点里程计链收敛 | 残差平方和 < 1e-10，位姿恢复 1.0 m 间距 |
| NHC 抑制横向漂移 | 加 NHC 后横向偏移显著小于无约束（实测断言通过） |
| 关闭 NHC 退化 | 两次「无 NHC」求解逐位一致（回归基线） |

## 五、三种实验方案定义（阶段 7 使用）

| 方案 | 观测来源 | 噪声 |
| --- | --- | --- |
| LIO-SAM（基线） | 无 NHC | — |
| NHC-LIO-I（传统） | $v_{lat}=v_{up}=0$ | 固定保守（0.05 m/s） |
| NHC-LIO-II | NHC-Net 预测 | 固定（0.05 m/s） |
| NHC-LIO-III | NHC-Net 预测 | 自适应式 (16) + clip |
| Oracle-NHC | 仿真真值速度 | 自适应 | **上限分析，非论文方法，必须标注** |

## 六、C++ 侧实现状态（如实记录）

| 项 | 状态 |
| --- | --- |
| `lio_sam/include/lio_sam/nhc_factor.hpp`（新增） | 已实现残差、GTSAM 因子接口、内部中心差分雅可比、中文 `summary()` |
| 解析雅可比移植到 C++ | 未做：无法编译并对照 GTSAM `numericalDerivative`（B1） |
| 上游文件修改 | **零**（新增文件不影响 `UPSTREAM_FILES.sha256` 校验） |
| 集成补丁（`addNHCFactor` 调用） | 已给出片段与锚点，**未应用**（见《NHC-LIO 集成补丁说明》） |
| colcon 编译 / 单测 | 未测试（B1） |

## 七、结论

1. NHC 残差与雅可比已按论文定义实现，并通过 7 类几何 + 60 组随机的中心差分校验（误差 < 1e-8）。
2. 自适应噪声满足「有界、正定、防奇异」，三种方案与 Oracle 上限已定义。
3. 求解器可复现里程计链、可抑制横向漂移、可在关闭 NHC 时严格退化。
4. 与论文的差异（(13) 印刷冲突、σ 语义、右扰动约定、双图结构）已全部登记到差异追踪表。
