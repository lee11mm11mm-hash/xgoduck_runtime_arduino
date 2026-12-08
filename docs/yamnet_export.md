# yamnet.onnx 导出与部署指南

本项目的 [ambient_classifier.py](../python/ambient_classifier.py) 使用 `onnxruntime` 运行 YAMNet（521 类环境声识别），默认从以下路径自动加载模型：

- `data/models/audio/yamnet.onnx`（推荐）
- `python/models/audio/yamnet.onnx`

---

## 1. 在本地电脑准备导出环境

建议单独建一个临时虚拟环境来安装 TensorFlow 和 `tf2onnx`（开发板本身不需要安装 TensorFlow）。以下直接调用虚拟环境里的 `pip` / `python3`，兼容 **fish / zsh / bash**（如果你用 fish 且想激活环境，可用 `source /tmp/yamnet-env/bin/activate.fish`）：

```bash
python3 -m venv /tmp/yamnet-env
/tmp/yamnet-env/bin/pip install -U pip tensorflow tensorflow-hub tf2onnx onnxruntime numpy
```

---

## 2. 导出 `yamnet.onnx`

在项目根目录 `/Users/lee/Documents/xgoduck_runtime_arduino` 执行（**先保存为 SavedModel 再用 `python3 -m tf2onnx.convert --saved-model` 冻结常量**，避免直接 `from_function` 把内部权重导成缺失的输入节点）：

```bash
mkdir -p data/models/audio

/tmp/yamnet-env/bin/python3 -c '
import tensorflow as tf, tensorflow_hub as hub
print("1/3 Downloading/loading YAMNet from tfhub.dev ...")
model = hub.load("https://tfhub.dev/google/yamnet/1")

class YamnetWrapper(tf.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    @tf.function(input_signature=[tf.TensorSpec([15600], tf.float32, name="waveform")])
    def __call__(self, waveform):
        scores, _embeddings, _spectrogram = self.m(waveform)
        return {"scores": scores}

wrapper = YamnetWrapper(model)
print("2/3 Saving frozen SavedModel ...")
tf.saved_model.save(wrapper, "/tmp/yamnet_saved", signatures={"serving_default": wrapper.__call__.get_concrete_function()})
'

/tmp/yamnet-env/bin/python3 -m tf2onnx.convert \
  --saved-model /tmp/yamnet_saved \
  --output data/models/audio/yamnet.onnx \
  --opset 13
```

*(如果打印 `1/3 Downloading/loading YAMNet` 后一直不动，说明终端直连 `tfhub.dev` 超时，可以先在终端设置代理再跑上面那条，例如：`set -x https_proxy http://127.0.0.1:7890`（fish）或 `export https_proxy=http://127.0.0.1:7890`（bash/zsh），把端口换成你本机代理端口。)*

---

## 3. 本地验证模型输入与输出

确认模型**只有 1 个输入**（`waveform`）且输出维度包含 `521`（对应 `sound_labels.csv` 的 521 个声音类别）：

```bash
/tmp/yamnet-env/bin/python3 -c '
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession("data/models/audio/yamnet.onnx", providers=["CPUExecutionProvider"])
inputs = sess.get_inputs()
print("Inputs:", [(i.name, i.shape, i.type) for i in inputs])
assert len(inputs) == 1, f"Expected 1 input, got {len(inputs)}"
out = sess.run(None, {inputs[0].name: np.zeros(15600, dtype=np.float32)})[0]
print("Output:", out.shape, "sum(frame0):", float(out[0].sum()))
'
```

*(提示：导出完成后不要在编辑器中点击打开 `.onnx` 二进制文件。)*

---

## 4. 同步到 UNO Q 开发板并重启应用

```bash
ssh arduino@192.168.5.168 "mkdir -p ~/ArduinoApps/xgoduck_ai/data/models/audio"
scp data/models/audio/yamnet.onnx arduino@192.168.5.168:~/ArduinoApps/xgoduck_ai/data/models/audio/
ssh arduino@192.168.5.168 "arduino-app-cli app restart user:xgoduck_ai"
```
