# NHC-Net 推理结果观测（nhc_lio_runtime → lio_sam_mapOptimization）
#
# 语义：对某一关键帧时刻，NHC-Net 依据连续 W=10 帧去偏置 9 轴 IMU 推理得到的
#       体坐标系速度分量（x 前、y 左、z 上），以及自适应噪声强度。
# 约定：所有数值单位为国际单位制（m/s、m/s^2），角度为弧度。
std_msgs/Header header

# 该观测对应的关键帧索引（与 mapOptimization 的 cloudKeyPoses3D 索引一致）
uint32 keyframe_index

# NHC-Net 输出的体坐标系速度（横向 = 左向分量，垂向 = 天向分量）
float64 v_lat
float64 v_up

# 自适应噪声标准差 σ_NHC = clip(σ_min + v_od*|Δda|*S_Y, σ_min, σ_max)
float64 sigma_lat
float64 sigma_up

# 推理置信度（0~1，由模型输出或残差统计给出，供因子降权使用）
float64 confidence

# 单次推理耗时（毫秒），用于论文「推理耗时分布」实验
float64 inference_ms

# IMU 窗口是否完整（false 表示窗口不足，接收端应跳过该观测）
bool window_valid
