# 手机端离线大模型翻译 App —— 实现计划

## Context

仓库 `Mobile-translation-assistant` 当前为空(只有一行 README)。目标是从零构建一款**完全离线、可上架 Google Play** 的 Android 翻译 App,核心翻译能力由腾讯开源的 **Hunyuan-MT 1.8B 1.25bit 量化模型**驱动(基于 [AngelSlim](https://github.com/Tencent/AngelSlim) 的 Sherry 算法 + [llama.cpp PR #22836](https://github.com/ggml-org/llama.cpp/pull/22836) 的 STQ1_0 kernel)。除了文本翻译,还要集成拍照 OCR、语音 ASR 和多语言词典辅助。

之所以现在做这件事:
- 1.25bit 量化让 1.8B 模型只占 **440MB**,首次让 LLM 翻译在低端手机离线运行成为现实(对比同等质量的传统方案至少要 3GB+)
- 完全离线场景(出国旅游、隐私敏感、网络受限)目前主流方案仍依赖云,本地大模型能填补空白
- 词典+大模型的混合策略可在术语场景显著超过纯神经翻译

本轮仅交付**设计文档**,实际开发分 5 个里程碑、约 10 周完成,本计划是后续每一轮会话的执行蓝本。

---

## 用户已确认的关键选型

| 维度 | 决策 |
|---|---|
| 平台 | Android 优先(iOS 暂不做) |
| 框架 | 原生 Android(Kotlin + JNI + Jetpack Compose) |
| 最低门槛 | 3GB RAM 中端机 |
| 交付物 | 可上架 Google Play 的完整 App |
| 推理引擎 | llama.cpp(submodule,需含 PR #22836) |
| 默认模型 | `tencent/Hy-MT1.5-1.8B-1.25bit`(440MB,首启下载) |
| OCR | PaddleOCR Mobile(Paddle Lite,~12MB,assets) |
| ASR | Vosk 中文 small(~42MB,assets) + Whisper.cpp tiny(V2 可选下载) |
| 词典 | **Wiktionary 多语言导出(Kaikki.org)→ SQLite FTS5,按需下载** |

---

## 推荐架构

### 1. Gradle 多模块结构

```
Mobile-translation-assistant/
├── settings.gradle.kts              # include 7 个模块
├── build.gradle.kts                 # 根 plugin 版本
├── gradle/libs.versions.toml        # version catalog
├── .gitmodules                      # llama.cpp submodule
├── .gitignore
├── app/                             # Application、Navigation、DI 入口
├── core/
│   ├── inference/                   # llama.cpp JNI 封装
│   ├── translation/                 # 翻译 pipeline + prompt + 缓存
│   └── common/                      # Result、Dispatchers、Logger
├── data/
│   ├── model/                       # 模型元数据 + 下载/校验
│   └── dictionary/                  # Wiktionary SQLite + FTS5
└── feature/
    ├── text/                        # 文本翻译 Screen
    ├── ocr/                         # CameraX + Paddle Lite
    ├── asr/                         # Vosk
    └── settings/                    # 模型管理、主题
```

包名统一:`com.translate.local.<module>`。

### 2. Native 推理层(M1 核心)

**llama.cpp 集成**:作为 git submodule 锁定在含 PR #22836 的 commit;**不**用预编译 .so(需要自定义编译宏)。

**`core/inference/src/main/cpp/CMakeLists.txt` 关键配置**:
- `ANDROID_ABI=arm64-v8a` only(1.8B 在 32 位上无意义,且体积减半)
- 编译 flags:`-O3 -ffast-math -fno-finite-math-only -flto=thin -fvisibility=hidden`
- `GGML_OPENMP=OFF`(NDK 兼容性差,用 llama.cpp 自带 thread pool)
- `GGML_LLAMAFILE=OFF`(瘦身)
- 开启 `GGML_NEON / GGML_DOTPROD / GGML_I8MM`(ARMv8.2+ 加速 STQ1_0)

**JNI 导出**(`jni_bridge.cpp`):

```cpp
Java_..._LlamaContext_nativeLoad(env, modelPath, nCtx, nThreads) -> jlong
Java_..._LlamaContext_nativeGenerate(env, handle, prompt, callback)
Java_..._LlamaContext_nativeFree(env, handle)
Java_..._LlamaContext_nativeAbort(env, handle)
```

**Kotlin 封装**:
- `LlamaContext`(单例,持有 `nativeHandle: Long`,**全局只允许一个模型驻留**)
- `LlamaSession`(每次翻译独立 KV cache 段)
- `LlamaParams` data class:`nCtx=1024`、`nBatch=128`、`nThreads=min(4, cpuCount-2)`

**内存策略**:
- `use_mmap=true, use_mlock=false`(低端机不锁页,避免被 OOM-killer 杀)
- RAII 包装所有 `llama_*` 资源
- JNI string 严格 `Get/Release` 配对

**线程模型**:推理走单线程 Executor,token 通过 `Channel<String>` 流回 UI;C++ callback 用 `JavaVM->AttachCurrentThread`。

### 3. 翻译 Pipeline

```
Input
  → Segmenter (按句切,中文标点 / BreakIterator,超长截断到 nCtx/2)
  → DictionaryProbe (短词命中 Wiktionary,作为 glossary 注入)
  → PromptBuilder (Hunyuan-MT 官方 chat 模板,special tokens 从 tokenizer.json 读取,不写死)
  → LlamaSession.generate (Flow<TranslationChunk> 流式)
  → PostProcessor (去重尾、统一标点)
  → Cache (Room,key=hash(src+langs+modelId),LRU 500 条)
```

**Prompt 模板示例**(实际需对齐 HuggingFace 上的 `chat_template`):

```
<|startoftext|>把下面的文本翻译成<TGT_LANG>,不要额外解释。
<GLOSSARY block,可选>
<SOURCE><|extra_0|>
```

### 4. 模型管理

**元数据**(`data/model/src/main/assets/models_catalog.json`):

```json
[{
  "id": "hy-mt15-1.8b-stq1",
  "name": "Hunyuan-MT 1.8B (1.25bit)",
  "size_bytes": 461373440,
  "sha256": "<待填>",
  "quant": "STQ1_0",
  "languages": ["zh","en","ja","ko","fr","de","es","ru","..."],
  "url": "https://huggingface.co/tencent/Hy-MT1.5-1.8B-1.25bit/resolve/main/model.gguf",
  "min_ram_mb": 1500,
  "default": true
}]
```

**存储**:`context.getExternalFilesDir("models")/<id>.gguf`(无需存储权限,卸载自动清理)。

**下载**:WorkManager + OkHttp Range 续传,边下边算 SHA256,Wi-Fi-only 默认开。

**切换流程(必须串行)**:`abortCurrent → unloadCurrent → System.gc → 等 200ms → loadNew → 失败回滚`。3GB RAM 不允许双模型驻留,这是硬约束。

**默认模型不打包进 APK**:Play AAB 单体限制 + 用户需在 Wi-Fi 下显式同意 460MB 下载。

### 5. 词典子模块(Wiktionary 多语言)

**数据源**:[Kaikki.org](https://kaikki.org/) 提供的 Wiktionary 结构化 JSONL 导出,按语言裁剪。

**构建流程**(dev 阶段本地脚本,**不入 APK**):
- `data/dictionary/scripts/build_dict.py`:下载 Kaikki JSONL → 解析 `word / lang / translations / glosses` → 写入 SQLite + FTS5
- 输出多个分语言数据包:`dict_zh.db`、`dict_en.db`、`dict_ja.db` ...(每个 10-30MB)
- 上传到 CDN/HuggingFace dataset,在 App 内按需下载

**运行时**:
- `Dictionary.lookup(word, srcLang, dstLang) -> List<DictEntry>`(suspend)
- Schema:`entries(word, lang, pos, definitions JSON, translations JSON)` + `entries_fts USING fts5(word, definitions)`
- `DictionaryProbe.probe(text)` 只对短词/术语探测(≤8 字符),命中后注入 prompt

### 6. OCR 子模块

- `com.baidu.paddle:paddle-lite-android:2.13`
- 模型 `ch_PP-OCRv4_det_infer.nb` + `rec_infer.nb`(~12MB)放 `feature/ocr/src/main/assets/ocr_models/`
- 流程:CameraX `ImageCapture` → bitmap → 下采样 1280px → `Predictor.run()` → `List<TextBlock>{bbox, text}` → Canvas 叠加可选 → 翻译
- 权限:`CAMERA` 运行时申请
- **使用完立即 unload**(3GB RAM 不允许常驻)

### 7. ASR 子模块

- `com.alphacephei:vosk-android:0.3.47`
- `vosk-model-small-cn-0.22`(~42MB)+ `vosk-model-small-en-us-0.15`(~40MB),assets 或按需下载
- 流程:`AudioRecord`(16kHz mono PCM)→ `Recognizer.acceptWaveForm()` → 部分结果实时显示 → 终结后送翻译
- V2:Whisper.cpp tiny(75MB)按需下载,独立 .so 避免符号冲突

### 8. UI 层(Jetpack Compose)

```
NavHost
├── HomeScreen           # 文本翻译,双向语言选择,流式输出气泡
├── CameraScreen         # OCR 取词
├── VoiceScreen          # 录音波形 + ASR
├── ModelManagerScreen   # 模型/词典列表 + 下载 + 切换
├── HistoryScreen
└── SettingsScreen       # 主题、线程数、Wi-Fi only
```

- 单 Activity + `NavHost`
- Material 3 + DynamicColor(Android 12+)
- 每 Screen 一个 `ViewModel`,`UiState` sealed class
- 流式输出用 `Text(animatedText)` + 闪烁光标

### 9. 性能 / 内存预算(3GB RAM 目标)

| 占用项 | 上限 |
|---|---|
| LLM 权重(mmap) | 460MB |
| KV cache(nCtx=1024) | ~180MB |
| 推理 scratch | 80MB |
| Paddle OCR(按需) | 60MB |
| Vosk(按需) | 50MB |
| Compose UI + Bitmap | 200MB |
| 系统/UI 余量 | 剩余 |

关键措施:
- OCR/ASR 模型**懒加载,用完 unload**
- `nCtx=1024` 而非 2048(KV cache 与 nCtx 线性相关)
- `nThreads = min(4, cpuCount-2)`,避免抢占大核
- 监听 `PowerManager.getCurrentThermalStatus()`,达到 `THERMAL_STATUS_SEVERE` 时降到 nThreads=2
- ProGuard:R8 full mode + `keep` JNI 类
- APK:arm64-v8a only + 资源 shrink + AAB,目标下载体积 < 20MB(不含模型/词典)

### 10. 依赖版本(`gradle/libs.versions.toml`)

```toml
[versions]
kotlin = "2.0.21"
agp = "8.7.2"
ndk = "27.1.12297006"
cmake = "3.22.1"
compose-bom = "2024.11.00"
room = "2.6.1"
camerax = "1.4.0"
coroutines = "1.9.0"
workmanager = "2.9.1"
okhttp = "4.12.0"
paddle-lite = "2.13"
vosk = "0.3.47"
```

---

## 分阶段路线图

| 里程碑 | 周 | 交付物 | DoD(完成定义) |
|---|---|---|---|
| **M1** | 1-2 | Gradle 骨架 + llama.cpp 编译通过 + JNI 跑通 + adb CLI demo 翻译 | tokens/s ≥ 3 on Snapdragon 4 Gen 1 |
| **M2** | 3-4 | Compose UI + 模型下载/切换 + Wiktionary 词典 + 翻译历史 | 文本翻译端到端可用 |
| **M3** | 5-6 | OCR(CameraX + Paddle Lite)+ 选词翻译 | 拍中文菜单识别率 ≥ 85% |
| **M4** | 7-8 | ASR(Vosk)+ 录音翻译 | 中英语音双向,WER < 25% |
| **M5** | 9-10 | 调优、低端机测试(红米 9A 类)、上架素材、隐私政策、Play 上架 | 冷启 < 3s,首 token < 2s,PSS < 1.2GB |

---

## M1 关键文件清单(后续会话首批创建)

| 路径 | 作用 |
|---|---|
| `settings.gradle.kts` | 声明 7 个模块 |
| `build.gradle.kts` | 根 plugin 版本 |
| `gradle/libs.versions.toml` | version catalog |
| `.gitmodules` | llama.cpp submodule |
| `.gitignore` | Gradle/Android/IDE 忽略 |
| `app/build.gradle.kts` | Application 模块 |
| `app/src/main/AndroidManifest.xml` | 权限、Activity |
| `app/src/main/java/com/translate/local/MainActivity.kt` | 入口 |
| `app/src/main/java/com/translate/local/TranslateApp.kt` | Application 类 |
| `core/inference/build.gradle.kts` | externalNativeBuild 配置 |
| `core/inference/src/main/cpp/CMakeLists.txt` | NDK 编译配置 |
| `core/inference/src/main/cpp/jni_bridge.cpp` | JNI 导出 |
| `core/inference/src/main/cpp/llama_wrapper.h/.cpp` | RAII 封装 |
| `core/inference/src/main/cpp/llama.cpp/` | submodule |
| `core/inference/src/main/java/.../LlamaContext.kt` | 单例上下文 |
| `core/inference/src/main/java/.../LlamaSession.kt` | 翻译 session |
| `core/inference/src/main/java/.../LlamaParams.kt` | 参数 data class |
| `core/inference/src/androidTest/.../LlamaSmokeTest.kt` | 仪器测试:加载 + 生成 5 token |
| `core/translation/src/main/java/.../PromptBuilder.kt` | Hunyuan-MT prompt 模板 |
| `core/translation/src/main/java/.../Translator.kt` | Pipeline 入口 |

---

## 验证方案

| 阶段 | 命令 / 方法 | 通过标准 |
|---|---|---|
| M1 编译 | `./gradlew :core:inference:assembleRelease` | .so 体积 < 8MB |
| M1 JNI 烟测 | `./gradlew :core:inference:connectedAndroidTest` | LlamaSmokeTest 绿 |
| M1 性能 | `adb shell am instrument ... -e bench true`,logcat 抓 tokens/s | ≥ 3 tok/s on Snapdragon 4 Gen 1 |
| 内存监测 | `adb shell dumpsys meminfo com.translate.local` | 翻译中 PSS < 1.2GB |
| M2 UX | 手测:输入 → 流式渲染、连续切模型 5 次 | 无 native crash |
| M3 OCR | 翻拍 10 张中文菜单 | 识别率 ≥ 85% |
| M4 ASR | 录 10 句中英常用语 | WER < 25% |
| M5 上架 | `bundletool build-apks` + Play Console 内部测试轨道 | 通过 pre-launch report |
| 续航 | Android Studio Energy Profiler 连续翻译 5 分钟 | 设备温度 < 42°C |

---

## 关键决策摘要

- **arm64-v8a only**:1.8B 模型在 32 位上无意义,减半 .so 体积
- **默认模型首启下载,不内置**:Play AAB 友好 + 用户显式同意流量
- **OCR/ASR 懒加载用完即 unload**:3GB RAM 硬约束
- **Vosk 优先于 Whisper**:体积、性能、许可证均更适合 MVP
- **nCtx=1024 是硬上限**:KV cache 决定能否在低端机存活
- **Wiktionary 词典按语言分包按需下载**:避免单体过大,后续可扩展任意语对
- **llama.cpp 用 submodule 而非预编译**:需开关特定编译宏,且 STQ1_0 还在 PR 阶段未进 release

---

## V2 / 后续可推迟项目

- iOS 端(KMP 或 Swift 重写共享 native 层)
- 实时 OCR(每秒 2 帧 + AR 字幕替换)
- Whisper.cpp tiny ASR(高级模式)
- 自定义术语库 / glossary 编辑器
- 7B 量化模型(给 4GB+ 高端机)
- 离线 TTS 朗读译文
