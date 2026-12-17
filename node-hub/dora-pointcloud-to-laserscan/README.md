# dora-pointcloud-to-laserscan (SOW N7 / O-19)

- **算子编号**：`O-19`（点云转激光扫描）
- **版本**：`0.1.0`
- **实现语言 / 运行时**：Python 3.11 + NumPy 向量化 + `dora-rs>=1.1,<2`（纯 CPU，去除 ROS 依赖移植 `ros-perception/pointcloud_to_laserscan` BSD 源码，默认配置内置在包内）
- **坐标系与单位**：默认透传输入点云 `frame_id`（或 `laser_frame`），单位：**米（m）、弧度（rad）、秒（s）**

## 输入与输出声明

| 方向 | 端口 | Arrow 数据结构 | 关键 Metadata |
|---|---|---|---|
| 输入 | `pointcloud` | 自动识别 5 种格式：`dora-hub` 扁平 `float32` (`xyz`/`xyzi`)、PR `#113` Arrow `StructArray{points: large_binary, width, height}`、`dora_xyzrgb` `StructArray`、`DORA_NAV` `FLIO` v1 二进制、`DORA_NAV` 旧版 `XYZI` 二进制 | `frame_id`, `stamp_ns` |
| 输出 | `laserscan` | 默认 Arrow `StructArray`（完整 ROS 2 `LaserScan` 字段）；可选 `output_encoding: json` | SOW 7 字段头 + `ranges_size`, `input_points`, `projected_points`, `filled_bins`, `units: m,rad,s` |

## 独立运行

```bash
pip install -e node-hub/dora-pointcloud-to-laserscan
pytest node-hub/dora-pointcloud-to-laserscan/tests -v
dora validate --node-manifest node-hub/dora-pointcloud-to-laserscan/dora-node.yml
dora run examples/dora-pointcloud-to-laserscan/dataflow.yml
```
