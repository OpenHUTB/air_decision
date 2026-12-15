# 大模型驱动的空地多智能体意图一致性协商决策模型

本仓库是 JEIT 专刊论文“大模型驱动的空地多智能体意图一致性协商决策模型”的仿真实现。

## 当前已实现

- CarlaAir v0.1.7 + Town10HD，2 架无人机 + 1 辆地面车
- 真实 Ollama Qwen2.5-7B 参与高层协商
- 结构化意图表示、决策相关意图压缩、一致性损失 `D`、事件触发通信
- 基于 CARLA 真实建筑的 LOS/NLOS 射线检测
- 空-空（5G PC5 侧链）、空-地（5G NR Uu）、地-地（C-V2X/蜂窝回传）的逻辑信道模型
- 闭环运行器：实际运动、通信日志、模型协商、低层控制
- 单智能体 PPO 与 MAPPO 低层控制基线
- 四种高层通信方法对比（Mock 与 CarlaAir 冒烟验证）
- 离线单元测试 42 项

## 目录

- `carla_air_env.py`：CarlaAir 真实仿真适配器
- `decision.py`：意图构建/压缩、一致性损失、事件触发、大模型协商
- `scene_fusion.py`：场景特征融合与决策评分（一致性收益 vs 通信/能耗代价）
- `channel.py`：A2A/A2G/G2G 逻辑通信模型
- `ppo.py` / `mappo.py`：低层控制基线
- `coordination.py`：多智能体角色与协同
- `quant_experiment.py`：四种高层通信/决策方法的离线量化对比
- `carla_quant_experiment.py`：四种方法在 CarlaAir 中的多轮对比
- `rescue_task_demo.py`：救援任务示例
- `experiment_runner.py` / `experiment_log.py`：实验与日志
- `tests/`：离线测试
- `models/`：PPO/MAPPO 训练权重
- `results/`：量化对比结果表
- `logs/`：本地生成的闭环与对比实验日志（不提交到仓库）

## 环境

- Python 3.10+
- 依赖：`pip install -r requirements.txt`
- 需要时再按官方文档安装 CARLA Python API

## 快速验证

```bash
python -m unittest discover -s tests
python main.py
```

真实闭环需要先启动 CarlaAir（CARLA 2000 端口、AirSim 41451 端口）和 Ollama 的 Qwen2.5-7B。

## 量化对比

```bash
python quant_experiment.py
```

生成 `results/method_comparison.csv` 和 `results/method_comparison.md`。
该脚本目前在 Mock 离线场景下对比四种方法，用于第 3 章的初步量化论证；
正式结论需在 CarlaAir 中重复多轮实验。

CarlaAir 多轮对比：

```bash
python carla_quant_experiment.py
```

需要先启动 CarlaAir（CARLA 2000、AirSim 41451）和 Ollama 的 Qwen2.5-7B，
生成 `results/carla_method_comparison.csv` 和 `results/carla_method_comparison.md`。
