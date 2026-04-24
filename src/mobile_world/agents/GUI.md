# GUI Agents：Prompt 上下文构建与动作提取详解

本文结合实现代码，解读以下两个 GUI Agent：

- GUIOWL15AgentMCP（文件：/home/jyc/MobileWorld/src/mobile_world/agents/implementations/gui_owl_1_5.py）
- MAIUINaivigationAgent（文件：/home/jyc/MobileWorld/src/mobile_world/agents/implementations/mai_ui_agent.py）

并给出它们的 prompt 构造示例、动作提取流程与差异对比。

---

## 1. 相关代码入口

### 1.1 GUIOWL15AgentMCP（gui_owl_1_5.py）

关键符号（行号基于当前版本）：

- SCALE_FACTOR：22
- parse_tagged_text：25
- parse_action_to_structure_output：66
- parsing_response_to_andoid_world_env_action：125
- _get_user_message：276
- _format_previous_steps：306
- predict：345
- reset：536

对应模板：

- GUI_OWL_1_5_SYSTEM_PROMPT_TEMPLATE：/home/jyc/MobileWorld/src/mobile_world/agents/utils/prompts/gui_owl_1_5.py:4
- GUI_OWL_1_5_USER_PROMPT_TEMPLATE：/home/jyc/MobileWorld/src/mobile_world/agents/utils/prompts/gui_owl_1_5.py:33
- GUI_OWL_1_5_USER_PROMPT_WITH_HISTSTEPS_TEMPLATE：/home/jyc/MobileWorld/src/mobile_world/agents/utils/prompts/gui_owl_1_5.py:39

### 1.2 MAIUINaivigationAgent（mai_ui_agent.py）

关键符号（行号基于当前版本）：

- SCALE_FACTOR：33
- parse_tagged_text：36
- parse_action_to_structure_output：65
- _get_user_message：174
- _hide_history_images：200
- _build_messages：228
- predict：262
- _convert_to_json_action：326
- reset：394

对应模板：

- MAI_MOBILE_SYS_PROMPT_ASK_USER_MCP：/home/jyc/MobileWorld/src/mobile_world/agents/utils/prompts/mai_ui.py:3

---

## 2. GUIOWL15AgentMCP：Prompt 上下文如何构建

### 2.1 总体思路

GUIOWL15AgentMCP 的核心是“历史分层”：

- 较老历史压缩为文本（previous_steps）
- 最近历史保留为真实多模态 message 对（assistant/user 交替）
- 当前轮始终附带截图

这使得上下文既能保留关键轨迹，又能控制 token 规模。

### 2.2 predict 内的历史窗口逻辑

在 predict 中，首先计算三个量：

```python
total_history_count = len(self.history_responses)
keep_as_messages = min(self.history_n - 1, total_history_count)
text_history_count = total_history_count - keep_as_messages
```

含义：

- total_history_count：已完成的 assistant 轮数
- keep_as_messages：保留为“真实 message 对”的轮数
- text_history_count：被折叠成文本摘要的历史轮数

### 2.3 System Prompt 注入

系统提示来自 GUI_OWL_1_5_SYSTEM_PROMPT_TEMPLATE，使用 render 注入 tools。

模板中明确要求输出格式：

1) Action: 一句简短动作结论
2) <tool_call>JSON</tool_call>

且顺序必须固定。

### 2.4 First User Message 组装

首条 user message 的 content 包含：

- 文本提示（无历史时用 GUI_OWL_1_5_USER_PROMPT_TEMPLATE；有历史时用 GUI_OWL_1_5_USER_PROMPT_WITH_HISTSTEPS_TEMPLATE）
- 当前窗口第一张保留截图（image_url）

其中 previous_steps 文本由 _format_previous_steps 生成，单行格式近似：

```text
StepN: <conclusion>. Tool response: <tool_call_result or ask_user_response or None>
```

### 2.5 历史交错拼接（assistant/user）

对于保留窗口中的每一轮 i：

1. 追加 assistant 历史回复（history_responses[i]）
2. 追加下一轮 user（由 _get_user_message 构造）

_get_user_message 会统一包裹：

- <tool_response> ... </tool_response>
- 内部包含 tool_call 返回文本或 ask_user_response
- 同时附带截图 image_url

因此 GUIOWL 的 user 回合是“工具返回 + 图片”组合消息。

---

## 3. GUIOWL15AgentMCP：模型输出解析与动作提取

### 3.1 parse_tagged_text

parse_tagged_text 期望模型输出满足：

- Action: "..."
- <tool_call>{"name": ..., "arguments": ...}</tool_call>

处理逻辑：

- 先按 Action: 切分，前半部分视作 thinking
- 再提取 <tool_call>...</tool_call> 并 json.loads
- 返回 thinking / conclusion / tool_call

### 3.2 parse_action_to_structure_output

该函数在 parse_tagged_text 基础上做结构化和坐标归一化。

关键规则：

- SCALE_FACTOR = 999
- coordinate / coordinate2 支持两种输入：
  - 2 元：[x, y]
  - 4 元：[x1, y1, x2, y2]（取中心点）
- 最终统一为 [0,1] 相对坐标：point / 999

输出字段：

- thinking
- conclusion
- action_name（tool_call.name）
- action_json（归一化后的 arguments）

### 3.3 映射到环境动作

若 action_name == mobile_use，则进入 parsing_response_to_andoid_world_env_action：

- click / long_press：映射为 x,y 像素点
- swipe：需要 coordinate + coordinate2，映射为 start_x,start_y,end_x,end_y
- type：输出 text
- system_button：Home/Back/Enter 映射到环境 action_type
- interact/open/terminate/answer/wait：按字段映射

像素化公式：

- x_px = round(x_norm * image_width)
- y_px = round(y_norm * image_height)

若 action_name 不是 mobile_use，则封装为 MCP action（action_type=MCP）。

### 3.4 失败回退

解析失败会重试（最多 5 次）；若仍失败，返回 ENV_FAIL。

---

## 4. MAIUINaivigationAgent：Prompt 上下文如何构建

### 4.1 总体思路

MAI 的策略是“消息序列重建 + 图像条数裁剪”：

- 每一轮把 observation 追加到 history_images
- _build_messages 从头构建完整会话序列
- _hide_history_images 最后删掉超出 history_n 的旧图像消息

### 4.2 system_prompt 生成

system_prompt 属性中，MAI_MOBILE_SYS_PROMPT_ASK_USER_MCP 使用 render(tools=...) 注入 MCP tools。

模板要求输出：

- <thinking>...</thinking>
- <tool_call>{"name": ..., "arguments": ...}</tool_call>

并显式包含 mobile_use action space + ask_user + MCP tools 说明。

### 4.3 _get_user_message 的三路分支

_get_user_message(img_data, tool_call_res, ask_user_response_res) 行为是互斥分支：

1. tool_call_res 非空：返回纯文本 user 消息（Tool call result: ...）
2. ask_user_response_res 非空：返回纯文本 user 消息
3. 否则：返回纯图像 user 消息（image_url）

注意：与 GUIOWL 不同，MAI 并不会在同一条 user 消息里“同时放工具返回与图片”。

### 4.4 _build_messages 的组装顺序

基础结构：

1. system
2. user（任务 instruction 文本）
3. user（首轮图像或工具返回/ask_user）
4. 对每个历史 assistant 响应：
   - assistant（历史预测）
   - user（下一观测对应的消息）

最后调用 _hide_history_images 控制图像数量。

### 4.5 _hide_history_images 的裁剪规则

- 从后往前找所有“首 content 为 image_url 的 user 消息”
- 保留最近 history_n 张
- 删除更早图像消息

因此 MAI 的“历史控制核心”是图像裁剪，而不是文本折叠。

---

## 5. MAIUINaivigationAgent：模型输出解析与动作提取

### 5.1 parse_tagged_text

- 正则提取 <thinking>...</thinking> + <tool_call>...</tool_call>
- 兼容修复：若出现 </think> 会替换为 </thinking>
- tool_call 字符串会 json.loads

### 5.2 parse_action_to_structure_output：mobile_use 与 MCP 分流

先取 tool_name = tool_call.get("name", "mobile_use")：

- 若 tool_name != mobile_use：直接返回 MCP 调用结构
- 若 tool_name == mobile_use：继续解析 arguments 并归一化坐标

坐标字段支持：

- coordinate
- start_coordinate
- end_coordinate

每个字段都支持 2 元点或 4 元框（框取中心点），再除以 SCALE_FACTOR(999)。

### 5.3 _convert_to_json_action 映射

当 tool_name != mobile_use：

- 直接返回 JSONAction(action_type=MCP, action_name=tool_name, action_json=...)

当 tool_name == mobile_use：

- click / long_press / double_click -> CLICK / LONG_PRESS / DOUBLE_TAP
- swipe -> SCROLL（direction 经 reverse_swipe_direction 处理；coordinate 可选）
- drag -> DRAG（start/end 像素坐标）
- system_button -> NAVIGATE_BACK / NAVIGATE_HOME / KEYBOARD_ENTER
- type -> INPUT_TEXT
- open -> OPEN_APP
- terminate -> FINISHED
- answer -> ANSWER
- ask_user -> ASK_USER
- wait -> WAIT
- 未知 -> UNKNOWN

坐标像素化：

- width, height = obs_image.size
- x_px = int(coord[0] * width)
- y_px = int(coord[1] * height)

### 5.4 失败处理

若解析异常，predict 返回 JSONAction(action_type=UNKNOWN, text=错误信息)。

---

## 6. 两个 Agent 的关键差异（实现层）

| 维度 | GUIOWL15AgentMCP | MAIUINaivigationAgent |
|---|---|---|
| 系统输出格式 | Action + <tool_call> | <thinking> + <tool_call> |
| 历史控制策略 | 旧历史文本折叠 + 近历史保留消息对 | 直接重建全序列 + 图像条数裁剪 |
| user 回合结构 | 常见为“工具返回 + 图片”同条消息 | 工具返回文本与图片通常分离（互斥分支） |
| MCP 分流 | predict 末端按 action_name 是否 mobile_use 分流 | parse 阶段先按 tool_name 分流 |
| 解析容错 | 重试多次，最终 ENV_FAIL | 标签修复 + 异常后 UNKNOWN |
| 坐标字段 | coordinate, coordinate2 | coordinate, start_coordinate, end_coordinate |

---

## 7. Prompt 构造示例

下面示例为“结构近似示例”，用于帮助理解消息拼接顺序和字段来源。

### 7.1 GUIOWL 示例 A：首轮（无历史）

```json
[
  {
    "role": "system",
    "content": "<GUI_OWL_1_5_SYSTEM_PROMPT_TEMPLATE 渲染后文本，含 tools>"
  },
  {
    "role": "user",
    "content": [
      {
        "type": "text",
        "text": "Please generate the next move...\n\nInstruction: 打开设置并关闭 Wi-Fi"
      },
      {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,<当前截图>"}
      }
    ]
  }
]
```

### 7.2 GUIOWL 示例 B：多轮（含历史折叠 + 交错消息）

```json
[
  {"role": "system", "content": "<...>"},
  {
    "role": "user",
    "content": [
      {
        "type": "text",
        "text": "Instruction: 打开相册并查看第一张图\n\nPrevious actions:\nStep1: Open Settings. Tool response: success\nStep2: Go back. Tool response: success"
      },
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,<img_t2>"}}
    ]
  },
  {
    "role": "assistant",
    "content": [{"type": "text", "text": "Action: \"点击相册图标\"\n<tool_call>{\"name\":\"mobile_use\",\"arguments\":{\"action\":\"click\",\"coordinate\":[530,820]}}</tool_call>"}]
  },
  {
    "role": "user",
    "content": [
      {"type": "text", "text": "<tool_response>\nclick ok"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,<img_t3>"}},
      {"type": "text", "text": "\n</tool_response>"}
    ]
  }
]
```

### 7.3 MAI 示例 A：首轮（instruction + 图像）

```json
[
  {
    "role": "system",
    "content": "<MAI_MOBILE_SYS_PROMPT_ASK_USER_MCP 渲染后文本，含 tools>"
  },
  {
    "role": "user",
    "content": [{"type": "text", "text": "在地图中搜索人民广场"}]
  },
  {
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,<img_t0>"}}
    ]
  }
]
```

### 7.4 MAI 示例 B：包含历史 assistant + 工具返回

```json
[
  {"role": "system", "content": "<...>"},
  {"role": "user", "content": [{"type": "text", "text": "发送一条短信给张三"}]},
  {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,<img_t0>"}}]},
  {"role": "assistant", "content": "<thinking>先打开短信应用</thinking><tool_call>{\"name\":\"mobile_use\",\"arguments\":{\"action\":\"open\",\"text\":\"SMS\"}}</tool_call>"},
  {"role": "user", "content": [{"type": "text", "text": "Tool call result: {'status': 'ok'}"}]},
  {"role": "assistant", "content": "<thinking>输入联系人并编辑内容</thinking><tool_call>{\"name\":\"mobile_use\",\"arguments\":{\"action\":\"type\",\"text\":\"你好\"}}</tool_call>"},
  {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,<img_t2>"}}]}
]
```

---

## 8. 结论

- GUIOWL15AgentMCP 更强调“历史压缩 + 多模态交错回放”，上下文表达更完整，代价是拼装逻辑更复杂。
- MAIUINaivigationAgent 更强调“消息重建 + 图像裁剪”，实现简单直接，且对 MCP 分流更早。
- 两者都采用 999 归一化坐标体系，但动作映射枚举与失败回退策略不同。

如果后续要统一两者行为，建议优先统一：

1. user 回合里工具返回与图像的组合策略
2. parse 失败后的降级语义（ENV_FAIL vs UNKNOWN）
3. 坐标字段命名（coordinate2 vs end_coordinate）
