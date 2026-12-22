# 实验 3-1：文本长度与 token 长度

同一段文字在模型内部会被切分成多少个 token？本实验使用真实分词器处理多组文本，通过调整表述与 JSON 排版，直观观察切分边界与 token 数量的变化。全程在本地运行，无需模型 API 或 GPU。

## 运行

如果尚未安装 `uv`，先执行 `python -m pip install uv==0.12.23`。本目录的 `.python-version` 与 `uv.lock` 已锁定 Python 和依赖版本，以下命令会自动准备独立环境。

在本实验目录执行（首次运行需下载固定版本的分词器文件）：

```bash
uv run --locked python run_experiment.py prepare --tokenizers qwen3 smollm2
uv run --locked python run_experiment.py run --tokenizers qwen3 smollm2
```

运行完成后，打开终端提示的 `experience.html`。建议先看 `zh_base` 的切分色块，再对比 `json_compact` 与 `json_pretty`：两者解析后的语义完全相同，仅排版空白不同，token 数量是否一致？页面同时列出了纯正文与经过聊天模板展开后的 token 长度，后者额外计入了角色与轮次边界标记。

## 改变一个条件

你可以编辑 `samples.json` 中的一组对照文本（保持原比较维度不变），再重新运行上述命令。对照页面中 Qwen3 与 SmolLM2 的结果，观察同一段文字在不同分词器下的切分差异。

需要注意的是，页面色块按 token 映射回原文的字符区间显示，对于按字节切分的多字节 UTF-8 字符可能出现区间重叠，不能直接按色块简单拼接还原。此外，不同在线 API 所用模型的分词器各不相同，本实验的计数不能直接等同于远端接口的计费账单。

## 读实现

核心函数 `measure` 分别执行正文编码、聊天模板渲染与模板后编码。建议先对照输入文本与页面色块，再阅读该函数源码。关于编码边界、分词器来源版本与详细核验记录，请参阅[原理与核验](原理与核验.md)。
