# 离线语音口令（offline_commands）部署指南

本项目的 [offline_commands.py](../python/offline_commands.py) 使用 `sherpa-onnx` 在端侧离线识别中文口令（不依赖云端与网络）。

---

## 1. Python 依赖与代码同步

已将 `sherpa-onnx>=1.10.0` 加入 [python/requirements.txt](../python/requirements.txt)。同步代码到开发板并重启应用，让容器安装依赖并加载最新代码：

> 若 `scp -r python` 因板端 `python/__pycache__` 属主为 `root` 而失败，可直接单独同步改动文件（把 `192.168.5.168` 替换为板端实际 IP）：

```bash
scp python/voice_process.py python/offline_commands.py arduino@192.168.5.168:/home/arduino/ArduinoApps/xgoduck_ai/python/
ssh arduino@192.168.5.168 "arduino-app-cli app restart user:xgoduck_ai"
```

如果仍提示权限不足，先在板端修复目录属主后再拷贝：

```bash
ssh arduino@192.168.5.168 "sudo chown -R arduino:arduino /home/arduino/ArduinoApps/xgoduck_ai/python"
```

---

## 2. 下载模型到 `data/models/asr/`（二选一）

`offline_commands.py` 会自动扫描 `data/models/asr/` 及其一级子目录：

### 方案 A：离线自由口令 ASR（约 14 MB，**最省心、免配拼音表**）

只要目录里**没有 `keywords.txt`**，`SherpaOfflineBackend` 会自动使用 `OfflineRecognizer.from_transducer` 直接识别整句中文并匹配口令规则：

```bash
mkdir -p data/models/asr
curl -fL -o /tmp/sherpa-zh-14m.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23.tar.bz2
tar -xjf /tmp/sherpa-zh-14m.tar.bz2 -C data/models/asr/
```

*(如果 GitHub 下载慢，可在 fish 终端先设代理 `set -x https_proxy http://127.0.0.1:7890` 再执行。)*

### 方案 B：超轻量 KWS 关键词唤醒（约 3.3 MB，内存更小）

```bash
mkdir -p data/models/asr
curl -L -o /tmp/sherpa-kws-3.3m.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2
tar -xjf /tmp/sherpa-kws-3.3m.tar.bz2 -C data/models/asr/
```

使用方案 B 时，需要将 `keywords.txt` 里的关键词替换成你需要的口令（格式为 `声母 韵母 @中文口令`，建议直接用 `sherpa-onnx` 自带的 `text2token` 工具生成声韵母拆分），例如对应以下口令：
- `@停下`、`@坐下`、`@站起来`
- `@往前走`、`@往后退`、`@向左转`、`@向右转`
- `@左脚踢球`、`@右脚踢球`、`@翻滚`、`@打招呼`
- `@原地陪我`、`@自己逛逛`、`@关闭自主`、`@说鸭语`、`@说人话`

---

## 3. 同步模型到开发板并验证

```bash
ssh arduino@192.168.5.168 "mkdir -p ~/ArduinoApps/xgoduck_ai/data/models/asr"
scp -r data/models/asr/* arduino@192.168.5.168:~/ArduinoApps/xgoduck_ai/data/models/asr/
ssh arduino@192.168.5.168 "arduino-app-cli app restart user:xgoduck_ai"
```

重启后在板端检查状态：

```bash
ssh arduino@192.168.5.168 "curl -s http://127.0.0.1/api/voice/status | python3 -m json.tool | grep -A 8 offline_commands"
```

看到 `"available": true` 且 `"backend": "sherpa_asr"`（或 `"sherpa_kws"`）即表示离线口令已就绪。

---

## 4. 实测方法

1. 确认手机控制页上 **`离线口令 · 开`** 处于亮绿开启状态。
2. 在未连接云端对话时（当前 `awaiting_binding` / 断网状态即可），对着麦克风清晰说出如 `站起来`、`往前走`、`左脚踢球`、`停下` 并停顿约 `0.5` 秒，鸭子会直接执行对应动作并在 `offline_commands.last_command` 记录结果。
