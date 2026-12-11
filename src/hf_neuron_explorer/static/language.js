// Translate interface chrome. Model tokens, user input, and research evidence retain their source text.
const zh = {
  "Linked layers": "相连层",
  "Inspect link": "查看连接",
  "All connections": "所有连接",
  "Layer spacing": "层间距",
  Stack: "堆叠",
  "Stack orientation": "堆叠方向",
  "Top to bottom": "从上到下",
  "Left to right": "从左到右",
  "Free orbit": "自由旋转",
  Drag: "拖动",
  Orbit: "旋转",
  Pan: "平移",
  "Fit view": "适应视图",
  "Zoom in": "放大",
  "Zoom out": "缩小",
  "Expand map": "全屏显示",
  "Exit expanded map": "退出全屏",
  "Drag to pan. Scroll or pinch to zoom.": "拖动平移，滚动或双指缩放。",
  "Drag near the center to tilt or around the rim to roll. Click a line to inspect it.":
    "在中心附近拖动可倾斜视图，沿边缘拖动可转动整个层组。点击连线可查看端点。",
  "The ring marks the destination. Click either endpoint label to follow it.":
    "圆环标记连接的目标。点击任一端点标签即可继续追踪。",
  "Download investigation": "下载研究记录",
  "Download Spark verification": "下载 Spark 验证报告",
  "Test a connection": "检验连接",
  "Writer → reader": "写入神经元 → 读取神经元",
  "Ablate writer": "消融写入神经元",
  "Writer ablated": "消融写入神经元后",
  "Largest change after the first token": "首词元之后的最大激活变化",
  "Activation change": "激活变化",
  Text: "文本",
  Change: "变化",
  "Compare the reader’s activation on the same prompt with the writer active and zeroed.":
    "在同一提示词下，比较写入神经元正常和归零时读取神经元的激活。",
  "All token positions": "所有词元位置",
  "Token position": "词元位置",
  "Measuring both conditions…": "正在测量两种条件…",
  "Load newly measured layers": "加载新测量的层",
  "Load new sweep results": "加载最新扫描结果",
  "Saved conditions": "已保存的实验条件",
  "Locally computed HF weight index": "本地计算的 HF 权重索引",
  "Local PCA / UMAP": "本地 PCA / UMAP",
  "Nearby points tend to write in similar directions.":
    "相邻神经元的残差写入方向通常更相似。",
  "Position groups neurons by similarity of their input weights.":
    "按神经元输入权重的相似性排列位置。",
  "Lyra published UMAP": "Lyra 发布的 UMAP",
  "Live HF write PCA": "实时 HF 写入权重 PCA",
  "Sweep study": "扫描实验",
  "Download measured readouts (JSON)": "下载测量读数（JSON）",
  "Compare layer sweeps": "比较各层扫描",
  "Neurons / controls": "神经元 / 对照",
  "Above null P95": "超过对照第 95 百分位",
  "Top neuron": "排名第一的神经元",
  "Share of sampled neurons whose word-cluster mass exceeds the 95th percentile of their layer’s random directions.":
    "抽样神经元中，词簇质量超过该层随机方向第 95 百分位的比例。",
  "Target words or phrases": "目标词或短语",
  "One per line": "每行一个",
  "Compute live lenses": "实时计算透镜",
  "Tokens per pole": "每个方向的词元数",
  "Release vocabulary filter": "发布版词表过滤",
  "Project through R and J++": "通过 R 和 J++ 投影",
  "Submit to Neuronary": "提交至 Neuronary",
  "Submitted to Neuronary": "已提交至 Neuronary",
  "Neuronary API token": "Neuronary API 令牌",
  "Q · query": "Q · 查询",
  "K · key": "K · 键",
  "V · value": "V · 值",
  "O · output": "O · 输出",
  "Blue squares = attention heads": "蓝色方块表示注意力头",
  Sampling: "采样",
  Temperature: "温度",
  "Minimum probability fraction": "最低相对概率",
  "Repetition penalty": "重复惩罚",
  "Random seed": "随机种子",
  Direction: "方向",
  Writes: "写入",
  "Reads your text": "读取你的文本",
  "Reading token activations…": "正在读取词元激活…",
  "Reference texts": "参考文本",
  "Center neuron": "居中神经元",
  "Jump to layer and neuron": "跳转至层和神经元",
  "Filter by ID, name or cluster word": "按编号、名称或特征词筛选",
  "Filter ranked neurons": "筛选神经元排名",
  "Output tokens": "输出词元数",
  Mode: "方式",
  "Add direction": "加入写入方向",
  "Multiply activation": "缩放激活值",
  "Stop generation": "停止生成",
  "Generation stopped": "生成已停止",
  "Steer, logit and R": "干预、输出和 R 透镜",
  "Green = positive · Pink = negative · Brightness = fraction of corpus extreme":
    "绿色为正向，粉色为负向，亮度表示相对于语料极值的比例",
  "Green = positive · Pink = negative · Brightness = activation magnitude":
    "绿色为正向，粉色为负向，亮度表示激活强度",
  "Peak activation": "激活峰值",
  "Peak activation relative to corpus scale": "相对于语料尺度的激活峰值",
  stopped: "已停止",
  "Layer map controls": "层图控制",
  "Neuron Explorer": "神经元探索器",
  "Layer map": "层图",
  "Model layers": "模型层",
  "Rollout embeddings": "生成文本嵌入",
  "Cross-layer map": "跨层图",
  Position: "排列方式",
  "Neuron ID": "神经元编号",
  "Similar writes": "相似写入",
  "Similar reads": "相似读取",
  Connections: "连接",
  Hidden: "隐藏",
  "1 hop": "一跳",
  "2 hops": "两跳",
  "3 hops": "三跳",
  "Trace selected neuron": "追踪所选神经元",
  "Reset view": "重置视图",
  "Lighter green = higher mass within a layer · Gray = unscored":
    "同一层中，绿色越浅表示词簇分数越高，灰色表示未评分",
  "Positive link": "正连接",
  "Negative link": "负连接",
  "Click an endpoint to follow it": "点击端点可继续追踪",
  "Find neurons by token or activation": "按词元或激活查找神经元",
  Lens: "透镜",
  Positive: "正向",
  Negative: "负向",
  "Find token": "查找词元",
  "Find activations": "查找激活",
  "Ranked neurons": "神经元排名",
  Rank: "名次",
  Neuron: "神经元",
  Mass: "词群分数",
  "Null %": "超过对照的比例",
  Cluster: "词群",
  "Random-direction controls": "随机方向对照",
  "Neuron detail": "神经元详情",
  Go: "跳转",
  Rollouts: "生成结果",
  Lenses: "透镜",
  "Steered chat": "干预对话",
  Corpus: "语料库",
  Experiment: "实验",
  Investigate: "研究助手",
  "Neuron name": "神经元名称",
  "Save name": "保存名称",
  Saved: "已保存",
  Prompt: "提示词",
  Dose: "剂量",
  "All doses": "所有剂量",
  "Who are you?": "你是谁？",
  "Write a snake game in Python.": "用 Python 写一个贪吃蛇游戏。",
  "Describe the color orange.": "描述橙色。",
  "Write whatever you like.": "自由写作。",
  "Steer lens": "干预透镜",
  "Logit lens": "输出透镜",
  "Relative dose": "相对剂量",
  "New chat": "新对话",
  Send: "发送",
  "Ask all three a question…": "向三栏同时提问…",
  "Computing lenses…": "正在计算透镜…",
  "Loading rollouts…": "正在加载生成结果…",
  "Loading…": "加载中…",
  "Loading weight connections…": "正在加载权重连接…",
  "Upstream writers": "上游写入神经元",
  "Downstream readers": "下游读取神经元",
  "Model boundary": "模型边界",
  "Lyra published weight index": "Lyra 发布的权重索引",
  "HF checkpoint weights": "HF 检查点权重",
  "Connected attention heads": "相连的注意力头",
  "Find heads by Q, K, V and O": "按 Q、K、V 和 O 查找注意力头",
  "Connection cone": "连接锥",
  "First-hop links": "第一跳连接数",
  Branching: "分支数",
  "Minimum z": "最小 z 值",
  "Trace to model boundary": "追踪至模型边界",
  "Color by": "着色依据",
  Kind: "类型",
  "Fit plot": "适应画布",
  "Loading embeddings…": "正在加载嵌入…",
  "Open neuron": "打开神经元",
  "Loading rollout…": "正在加载文本…",
  "Input text": "输入文本",
  "Chat template": "对话模板",
  "Run inference": "运行推理",
  "Neuron activations": "神经元激活",
  "Both signs": "正负两向",
  Layers: "层范围",
  Minimum: "最低分",
  Filter: "筛选",
  "Active paths": "活跃路径",
  Peak: "峰值",
  "Attention head": "注意力头",
  Layer: "层",
  Head: "注意力头",
  "Token pattern": "词元注意力矩阵",
  "Weight links": "权重连接",
  "Drive to selected neuron": "对所选神经元的贡献",
  "Causal intervention": "因果干预",
  "Whole MLP": "整层 MLP",
  "All attention heads": "所有注意力头",
  Multiply: "乘法",
  "Add relative dose": "添加相对剂量",
  Value: "数值",
  "Add intervention": "添加干预",
  Clear: "清空",
  "Assistant prefix": "回答前缀",
  "Target token IDs": "目标词元编号",
  "Generate tokens": "生成词元数",
  "Compare to baseline": "与基线比较",
  Baseline: "基线",
  Intervention: "干预",
  "New investigation": "新研究",
  Stop: "停止",
  "Send to Claude": "发送给 Claude",
  "Ask Claude to investigate the selected neuron": "请 Claude 研究所选神经元",
  "Show on map": "在图上显示",
  "Rewind to before this turn": "回退到本轮之前",
  complete: "已完成",
  running: "进行中",
  failed: "失败",
  "Source document": "来源文档",
  "Reading corpus examples…": "正在读取语料样本…",
  "Raw activation": "原始激活值",
  "Activation relative to corpus scale": "按语料尺度归一化的激活",
  "Run inference first": "请先运行推理",
  "Unswept layer": "未扫描层",
  "No steered rollouts saved for this neuron.":
    "未保存此神经元的干预生成结果。",
  "Token text": "词元文本",
  "Text to run through model": "输入要送入模型的文本",
  "Lens token filter": "透镜词元筛选",
  "Comma-separated IDs": "用逗号分隔编号",
  "Generating three replies…": "正在生成三组回答…",
  "Peak activations by absolute value": "按绝对值排序的激活峰值",
  "Searching published lenses…": "正在搜索已发布透镜…",
  "Measuring MLP activations…": "正在测量 MLP 激活…",
  "Interface language": "界面语言",
  "Focus layer": "聚焦层",
  "These scores estimate a direct path from an earlier neuron's residual write to a later neuron's MLP inputs. A larger z-score means a stronger weight alignment within the layer pair. An edge is a hypothesis you can test with steering.":
    "这些分数估计前层神经元的残差写入与后层 MLP 输入之间的直接路径。z 分数越大，权重在该层对内越对齐。可用干预实验检验这条边。",
};
function translated(s) {
  const trimmed = s.trim().replace(/\s+/g, " ");
  if (!trimmed) return s;
  let v = zh[trimmed];
  if (
    !v &&
    /(?:ranked|rollouts|tokens ·|sweep results|unswept|layers$|Measured layers|neurons scored|Drag to rotate|published index|matches$|baseline$|steered$|Ranked neurons ·|Saved neurons ·|positive|negative)/.test(
      trimmed,
    )
  ) {
    v = trimmed
      .replaceAll("Ranked neurons · Layer", "神经元排名 · 层")
      .replaceAll("Saved neurons · Layer", "已保存的神经元 · 层")
      .replaceAll("Ranking after sweep", "扫描完成后计算排名")
      .replaceAll("sweep results", "扫描结果")
      .replaceAll("unswept", "未扫描")
      .replaceAll("Layer ", "层 ")
      .replaceAll("Measured layers", "已测量层")
      .replaceAll("Drag to rotate", "拖动旋转")
      .replaceAll("Shift-drag to pan", "按住 Shift 拖动以平移")
      .replaceAll("ranked", "已排名")
      .replaceAll("rollouts", "生成结果")
      .replaceAll("tokens", "词元")
      .replaceAll("layers", "层")
      .replaceAll("neurons scored", "神经元已评分")
      .replaceAll("published index", "已发布索引")
      .replaceAll("baseline", "基线")
      .replaceAll("steered", "已干预")
      .replaceAll("matches", "个匹配")
      .replaceAll("cap ", "上限 ");
  }
  return v ? s.replace(s.trim(), v) : s;
}
export function language() {
  const picker = document.getElementById("language"),
    remember = new WeakMap(),
    attrs = new WeakMap();
  let lang =
    localStorage.getItem("hfne-language") ||
    (navigator.language.toLowerCase().startsWith("zh") ? "zh" : "en");
  function paint(root) {
    if (root.nodeType === Node.TEXT_NODE) {
      const parent = root.parentElement;
      if (
        !parent ||
        parent.closest(
          "pre,.traceTokens,.tokens,#tokenStrip,#agentMessages h3,#matches,.turn,script,style,#language",
        )
      )
        return;
      if (parent.tagName === "OPTION" && !parent.hasAttribute("value"))
        parent.value = parent.textContent;
      const prev = remember.get(root),
        source = prev && root.data === prev.last ? prev.source : root.data;
      const last = lang === "zh" ? translated(source) : source;
      remember.set(root, { source, last });
      if (root.data !== last) root.data = last;
    } else if (root.nodeType === Node.ELEMENT_NODE) {
      const saved = attrs.get(root) || {};
      for (const a of ["placeholder", "aria-label", "title"]) {
        if (!root.hasAttribute(a)) continue;
        const prev = saved[a],
          v = root.getAttribute(a),
          source = prev && prev.last === v ? prev.source : v,
          last = lang === "zh" ? translated(source) : source;
        saved[a] = { source, last };
        if (v !== last) root.setAttribute(a, last);
      }
      attrs.set(root, saved);
      for (const child of root.childNodes) paint(child);
    }
  }
  function apply() {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    picker.value = lang;
    paint(document.body);
  }
  picker.onchange = () => {
    lang = picker.value;
    localStorage.setItem("hfne-language", lang);
    apply();
  };
  apply();
  new MutationObserver((records) => {
    for (const r of records) {
      if (r.type === "characterData") paint(r.target);
      else for (const n of r.addedNodes) paint(n);
    }
  }).observe(document.body, {
    childList: true,
    characterData: true,
    subtree: true,
  });
}
