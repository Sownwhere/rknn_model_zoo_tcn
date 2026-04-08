# exotcn C++ 运行说明（RK3576）

本文档说明如何在 `examples/exotcn` 中使用 C++ Demo 运行你生成的 RKNN 模型。

## 1. 目录与文件

- 模型：`examples/exotcn/model/model_rk3576.rknn`
- 数据目录：`examples/exotcn/data`
- 导出脚本：`examples/exotcn/python/export_bin.py`
- C++ Demo：`examples/exotcn/cpp`

运行时使用的二进制文件：

- `input_f32.bin`：输入张量，`float32`，形状 `[1, C, T]`（按 NCHW 展平）
- `label_f32.bin`：标签张量，`float32`，形状 `[1, C, T]`（可选，用于 RMSE）
- `output_f32.bin`：模型输出，`float32`（由 C++ 程序生成）

## 2. 导出输入/标签 bin

在 PC 端执行：

```bash
cd /home/lawrance/sk/RKNN_AI/rknn_model_zoo/examples/exotcn/python
python export_bin.py \
  --config_path configs.default_config \
  --data_dir ../data \
  --seq_len 300 \
  --trial_index 0 \
  --output_dir ../model
```

导出后会生成：

- `examples/exotcn/model/input_f32.bin`
- `examples/exotcn/model/label_f32.bin`

## 3. 编译 C++ Demo

在仓库根目录执行：

```bash
cd /home/lawrance/sk/RKNN_AI/rknn_model_zoo
./build-linux.sh -t rk3576 -a aarch64 -d exotcn
```

生成目录一般为：

`install/rk3576_linux_aarch64/rknn_exotcn_demo/`

## 4. 拷贝到板子

将安装目录整体拷贝到板子（例如 `/userdata`）：

```bash
scp -r install/rk3576_linux_aarch64/rknn_exotcn_demo root@<board_ip>:/userdata/
```

确保以下文件存在于板子目录中：

- `model/model_rk3576.rknn`
- `model/input_f32.bin`
- （可选）`model/label_f32.bin`

## 5. 板端运行

```bash
cd /userdata/rknn_exotcn_demo
export LD_LIBRARY_PATH=/userdata/rknn_exotcn_demo/lib

./rknn_exotcn_demo \
  model/model_rk3576.rknn \
  model/input_f32.bin \
  model/output_f32.bin \
  model/label_f32.bin \
  50 0
```

参数说明：

```text
./rknn_exotcn_demo <model_path> <input_f32_bin> <output_f32_bin> [label_f32_bin] [model_history] [delay]
```

仅推理（不计算 RMSE）：

```bash
./rknn_exotcn_demo model/model_rk3576.rknn model/input_f32.bin model/output_f32.bin
```

## 6. 常见问题

- `input size mismatch`
  - `input_f32.bin` 的元素个数与模型输入不一致，请确认 `seq_len`、通道数与转换模型一致。
- `rknn_init / rknn_run fail`
  - 确认 `.rknn` 与目标平台匹配（`rk3576`），并检查运行库路径 `LD_LIBRARY_PATH`。
- `label size mismatch`
  - `label_f32.bin` 与输出张量长度不一致，可先不带 label 参数运行。

