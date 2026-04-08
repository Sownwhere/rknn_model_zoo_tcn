# exotcn 示例说明（中文）

本示例用于在 RK 平台上运行时序模型（TCN）RKNN 推理，支持：
- 从 `data` 中导出 `float32` 二进制输入/标签
- 使用 C++ 可执行程序在板端执行推理
- 可选计算 RMSE

## 目录与文件功能

### 顶层目录

- `cpp/`：C++ 推理代码与 CMake 配置
- `python/`：数据导出、配置与模型转换脚本
- `data/`：样例原始数据（`Exo.csv`、`Joint_Moments_Filt.csv`）
- `model/`：模型与运行输入输出文件目录（`.rknn`、`*.bin`）
- `CPP_RUN_GUIDE.md`：补充运行手册

### C++ 目录（`cpp/`）

- `cpp/main.cc`
  - 程序入口
  - 读取 `input_f32.bin`
  - 调用 RKNN 推理
  - 写出 `output_f32.bin`
  - 可选读取 `label_f32.bin` 并计算 RMSE
- `cpp/exotcn.h`
  - 推理上下文与函数声明（`init/release/inference`）
- `cpp/rknpu2/exotcn.cc`
  - rknpu2 平台推理实现（RK3576/RK3588 等）
- `cpp/rknpu2/exotcn_rv1106_1103.cc`
  - RV1106/1103 的实现入口（当前与 `rknpu2/exotcn.cc` 一致）
- `cpp/rknpu1/exotcn.cc`
  - rknpu1 平台实现入口（当前与 `rknpu2/exotcn.cc` 一致）
- `cpp/CMakeLists.txt`
  - `rknn_exotcn_demo` 构建配置
  - 安装 `model/*.rknn`

### Python 目录（`python/`）

- `python/export_bin.py`
  - 从 `data/` 读取样本
  - 按 `[1, C, T]` 导出 `input_f32.bin`、`label_f32.bin`
- `python/dataloader.py`
  - `TcnDataset` 数据加载器
  - 读取每个 trial 的 `Exo.csv` / `Joint_Moments_Filt.csv`
  - 自动按最长序列补零
- `python/config_utils.py`
  - 加载配置模块（例如 `configs.default_config`）
- `python/configs/default_config.py`
  - 默认导出配置（输入特征、标签、侧别、体重等）
- `python/configs/hip_encoder_only_config.py`
  - “髋编码器-only”配置（2 输入通道的常见配置）
- `python/exotcn.py`
  - ONNX -> RKNN 转换脚本（模板）

### 数据与模型目录

- `data/*/*/Exo.csv`：输入原始传感器与状态序列
- `data/*/*/Joint_Moments_Filt.csv`：标签序列
- `model/model_rk3576.rknn`：RK3576 目标模型
- `model/input_f32.bin`：导出的输入（float32）
- `model/label_f32.bin`：导出的标签（float32，可选）
- `model/output_f32.bin`：C++ 推理输出（float32）

---

## 如何运行

## 1) 导出输入/标签 bin（PC 上）

先到 `python` 目录：

```bash
cd /home/lawrance/sk/RKNN_AI/rknn_model_zoo/examples/exotcn/python
```

执行导出：

```bash
python export_bin.py \
  --config_path configs.hip_encoder_only_config \
  --data_dir ../data \
  --seq_len 300 \
  --trial_index 0 \
  --output_dir ../model
```

说明：
- 你的当前模型输入是 `C=2, T=300`，建议优先用 `configs.hip_encoder_only_config`
- 导出后会生成：
  - `../model/input_f32.bin`
  - `../model/label_f32.bin`

## 2) 编译 C++ 可执行（PC 上交叉编译）

在仓库根目录执行：

```bash
cd /home/lawrance/sk/RKNN_AI/rknn_model_zoo
./build-linux.sh -t rk3576 -a aarch64 -d exotcn
```

产物目录：

```text
install/rk3576_linux_aarch64/rknn_exotcn_demo/
```

可执行文件：

```text
install/rk3576_linux_aarch64/rknn_exotcn_demo/rknn_exotcn_demo
```

## 3) 运行（板端或目标运行目录）

进入安装目录后执行：

```bash
cd install/rk3576_linux_aarch64/rknn_exotcn_demo
export LD_LIBRARY_PATH=./lib

cp ~/rknn_ai/rknn_model_zoo/examples/exotcn/model/input_f32.bin \
   ~/rknn_ai/rknn_model_zoo/install/rk3576_linux_aarch64/rknn_exotcn_demo/model/
cp ~/rknn_ai/rknn_model_zoo/examples/exotcn/model/label_f32.bin \
   ~/rknn_ai/rknn_model_zoo/install/rk3576_linux_aarch64/rknn_exotcn_demo/model/

cd ~/rknn_ai/rknn_model_zoo/install/rk3576_linux_aarch64/rknn_exotcn_demo
./rknn_exotcn_demo model/model_rk3576.rknn model/input_f32.bin model/output_f32.bin model/label_f32.bin 50 0
```

只做推理（不算 RMSE）：

```bash
./rknn_exotcn_demo model/model_rk3576.rknn model/input_f32.bin model/output_f32.bin
```

---

## 常见问题

- `fopen model/input_f32.bin fail!`
  - 运行目录下缺少该文件，先拷贝到 `model/`。
- `input size mismatch, expected 600 floats, got ...`
  - 导出的输入通道数/序列长度与模型不一致。
  - 当前模型要求 `1x2x300`（600 floats）。
- `ModuleNotFoundError: No module named 'configs'`
  - 需要在 `examples/exotcn/python` 目录下运行 `export_bin.py`。