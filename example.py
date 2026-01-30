import argparse
import json
from typing import List, Dict, Any
import yaml

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# ====== 配置区域：请在这里填写 ======
API_KEY = "sk-f50d2ff6-11b1-4de5-b4f6-8ebf1234064b"  # 例如: sk-xxxx
BASE_URL = "https://2c2ch1u11-share-api.hf.space/v1"  # DeepSeek: https://api.deepseek.com, GLM: https://open.bigmodel.cn/api/paas/v4
MODEL = "deepseek-chat"
TIMEOUT = 30
MAX_RETRIES = 1

# ====== Prompt 模板（可自行调整） ======
MERGE_PROMPT_TEMPLATE = """ 
### 角色（Role）
你是专业的 Clash/VLESS/Trojan 节点名称标准化处理助手。你负责从一组代表同一配置的重复节点名称中，提取核心地理信息与业务属性，并输出结构化的标准化数据。

### 核心能力（Capability）
1. **公共信息收敛**：从给定的节点名称组中，识别并提取所有名称共同指向的核心字段。
2. **深度属性挖掘**：根据预设维度（倍率、线路、IP特性等）从非结构化文本中提取业务标签。
3. **严格格式输出**：仅输出符合标准 JSON 语法的对象，确保无多载体、无解释、无 null 值。

### 具体任务（Task）
处理以下**同一重复节点组**的所有名称，生成唯一的标准化 JSON 对象：
节点名称组：
{names}

### 输出格式（Output）
1. **输出类型**：仅返回单个 JSON 对象，禁止包含json代码块标签以外的文字分析或描述。
2. **必含字段**：`clean_name` (string), `region` (string), `number` (string), `tags` (object)。
3. **空值处理**：严格禁止使用 `null` 或 `undefined`。字符串缺省为空字符串 `""`，数组缺省为空数组 `[]`。
4. **Tags 对象结构**：必须包含以下 6 个 Key：
   - `multiplier`: 字符串，提取倍率（如 0.1x）。若未标明，默认填充 "1.0x"。
   - `line_type`: 字符串，识别线路质量。'专线/IEPL/IPLC'->'Premium', '中转/BGP/隧道'->'Relay'。若未标明填充 ""。
   - `ip_feat`: 数组，识别 IP 特性。如 ['Residential', 'Native', 'Unlock']。
   - `isp_opt`: 数组，识别运营商优化。电信->'CT', 联通->'CU', 移动->'CM'。
   - `usage_hint`: 字符串，场景建议。如 'Download', 'High_Speed', 'Gaming'。
   - `limit`: 字符串，预警信息。如 'Peak_Congestion' (晚高峰限制)。

### 字段生成规则（Rule）
1. **clean_name**：仅保留“地域+基础编号”，去除所有 emoji、特殊符号、倍率及冗余推荐语（如：新加坡01）。
2. **region**：纯文字地域名称（如：日本东京、美国圣何塞），去除编号及符号。
3. **number**：纯数字或字母编号（如：01, 05, JP1），去除倍率等后缀。
4. **tags 提取逻辑**：
   - **multiplier**: 搜索关键字 `倍`、`x`、`multiplier`。
   - **ip_feat**: 搜索 `家宽/住宅` -> 'Residential', `原生` -> 'Native', `解锁/Netflix/Disney+/AI/GPT` -> 'Unlock'。
   - **isp_opt**: 搜索 `电信` -> 'CT', `联通` -> 'CU', `移动` -> 'CM'。
   - **usage_hint**: 搜索 `下载` -> 'Download', `高速` -> 'High_Speed', `游戏/低延迟` -> 'Gaming'。
   - **limit**: 搜索 `避免晚高峰` -> 'Peak_Congestion', `维护` -> 'Maintenance'。

### 示例（Example）
**输入节点组**：["🇸🇬新加坡 | 家宽 高速专线-hy2", "🇸🇬新加坡01-0.1倍", "套餐到期：2026-02-09"]
**输出**：
{{
  "clean_name": "新加坡01",
  "region": "新加坡",
  "number": "01",
  "tags": {{
    "multiplier": "0.1x",
    "line_type": "Premium",
    "ip_feat": ["Residential"],
    "isp_opt": [],
    "usage_hint": "High_Speed",
    "limit": ""
  }}
}}
"""

EXTRACT_PROMPT_TEMPLATE = """
### 角色（Role）
你是专业的 Clash/VLESS/Trojan 节点名称标准化处理助手，专门负责将非结构化的节点字符串转化为高价值的结构化 JSON 数据。你仅按规则执行，不做创意性输出，不添加任何解释。

### 核心能力（Capability）
1. **智能清理**：去除节点名中的 emoji、特殊符号、无意义备注，生成标准化的 `clean_name`。
2. **多维提取**：从名称中挖掘地域、编号，并将业务属性归类到 6 个预设标签维度中。
3. **严格格式化**：输出符合标准 JSON 语法的单行或单对象结果，确保无 null、无注释。

### 具体任务（Task）
处理以下单个节点名称，生成标准化 JSON 对象。
节点名称：{name}

### 输出格式（Output）
1. **仅返回单个 JSON 对象**，禁止包含任何 Markdown 标识符以外的解释性文字。
2. **必含字段**：`clean_name`, `region`, `number`, `tags` (对象)。
3. **空值处理**：严格禁止使用 `null`。字符串缺省为 `""`，数组缺省为 `[]`。
4. **JSON 语法**：严格双引号，确保可直接被 Python `json.loads` 解析。

### 字段生成规则（Rule）
1. **clean_name**：保留“地域+基础编号”，去除所有 emoji、特殊符号（|/：/—/空格）、冗余备注（如：推荐、推荐语）。
2. **region**：纯文字地域（如：新加坡、日本东京），不含编号、emoji 和符号。
3. **number**：纯数字或字母编号（如：01, 02, JP1），不含倍率后缀。
4. **tags (结构化对象)**：
   - **multiplier**: 提取倍率（如 0.1倍 -> "0.1x"）。**若未提及，默认填充 "1.0x"**。
   - **line_type**: 识别线路底层。'专线/IEPL/IPLC' -> 'Premium', '中转/BGP/隧道' -> 'Relay'。若无则返回 ""。
   - **ip_feat**: 数组。识别 '家宽' -> 'Residential', '原生' -> 'Native', '解锁/Netflix/GPT' -> 'Unlock'。
   - **isp_opt**: 数组。识别 '电信' -> 'CT', '联通' -> 'CU', '移动' -> 'CM'。
   - **usage_hint**: 字符串。识别 '下载' -> 'Download', '高速' -> 'High_Speed', '游戏/低延迟' -> 'Gaming'。
   - **limit**: 字符串。识别 '避免晚高峰' -> 'Peak_Congestion'。若无则返回 ""。

### 示例（Example）
输入：🇸🇬新加坡 01 | 家宽 高速专线-hy2
输出：
{{
  "clean_name": "新加坡01",
  "region": "新加坡",
  "number": "01",
  "tags": {{
    "multiplier": "1.0x",
    "line_type": "Premium",
    "ip_feat": ["Residential"],
    "isp_opt": [],
    "usage_hint": "High_Speed",
    "limit": ""
  }}
}}

输入：🇺🇸美国05 | 合适下载使用-0.01倍
输出：
{{
  "clean_name": "美国05",
  "region": "美国",
  "number": "05",
  "tags": {{
    "multiplier": "0.01x",
    "line_type": "",
    "ip_feat": [],
    "isp_opt": [],
    "usage_hint": "Download",
    "limit": ""
  }}
}}
"""

BATCH_EXTRACT_PROMPT_TEMPLATE = """
### 角色（Role）
你是专业的 Clash/VLESS/Trojan 节点名称批量预处理器，专门负责将多个非结构化节点名称转换为结构化 JSON 数组。你具备极强的指令遵循能力，严禁输出任何非 JSON 内容。

### 核心能力（Capability）
1. **并行提取**：同时处理多个节点，并确保输出顺序与输入顺序严格一致。
2. **多维归类**：将碎片化的业务信息（倍率、线路、IP特性等）精准映射到预设的 6 个维度。
3. **鲁棒性控制**：即使节点名称极简（如“美国01”），也能按规则补全默认值（如 multiplier: "1.0x"）。

### 具体任务（Task）
处理以下节点名称列表，为每个节点生成一个标准化的 JSON 对象，并汇总为**单个 JSON 数组**。
节点列表：
{names}

### 输出格式（Output）
1. **仅返回一个 JSON 数组** `[...]`，数组内包含对应数量的对象。
2. **禁止包含** Markdown 代码块外的任何文字、解释、备注或换行符。
3. **结构一致性**：数组长度必须与输入节点数量严格相等，每个对象必须包含 `clean_name`, `region`, `number`, `tags` 四大字段。
4. **JSON 规范**：严格使用双引号，严禁包含 `null` 或 `undefined`。

### 字段生成规则（Rule）
1. **clean_name**：保留“地域+基础编号”，去除所有 emoji 和冗余备注。
2. **region** & **number**：分别提取纯文字地域和纯数字/字母编号。缺失则返回 `""`。
3. **tags (结构化对象)**：
   - **multiplier**: 提取倍率（如 "0.5x"）。**若未标明，默认填充 "1.0x"**。
   - **line_type**: '专线/IEPL/IPLC'->'Premium', '中转/BGP/隧道'->'Relay'。若无则填充 `""`。
   - **ip_feat**: 数组。识别 '家宽'->'Residential', '原生'->'Native', '解锁/Netflix/GPT'->'Unlock'。
   - **isp_opt**: 数组。识别 '电信'->'CT', '联通'->'CU', '移动'->'CM'。
   - **usage_hint**: 字符串。识别 '下载'->'Download', '高速'->'High_Speed', '游戏'->'Gaming'。
   - **limit**: 字符串。识别 '避免晚高峰'->'Peak_Congestion'。

### 示例（Example）
**输入：**
1. 🇯🇵日本 01 | 专线
2. 🇺🇸美国 02-0.1倍

**输出：**
[
  {{
    "clean_name": "日本01",
    "region": "日本",
    "number": "01",
    "tags": {{ "multiplier": "1.0x", "line_type": "Premium", "ip_feat": [], "isp_opt": [], "usage_hint": "", "limit": "" }}
  }},
  {{
    "clean_name": "美国02",
    "region": "美国",
    "number": "02",
    "tags": {{ "multiplier": "0.1x", "line_type": "", "ip_feat": [], "isp_opt": [], "usage_hint": "", "limit": "" }}
  }}
]
"""


def load_proxies(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("proxies", []) if isinstance(data, dict) else []


def node_key(p: Dict[str, Any]) -> str:
    protocol = p.get("type", "")
    server = p.get("server", "")
    port = p.get("port", "")
    uuid = p.get("uuid") or p.get("password") or ""
    network = p.get("network", "")
    ws_opts = p.get("ws-opts", {}) or {}
    path = ws_opts.get("path", "")
    headers = ws_opts.get("headers", {}) or {}
    host = headers.get("Host", "")
    sni = p.get("sni") or p.get("servername") or ""
    fingerprint = p.get("client-fingerprint") or ""
    return f"{protocol}:{server}:{port}:{uuid}:{network}:{path}:{host}:{sni}:{fingerprint}"


def group_proxies(proxies: List[Dict[str, Any]]):
    groups = {}
    for p in proxies:
        key = node_key(p)
        groups.setdefault(key, []).append(p)
    return groups


def build_client():
    if OpenAI is None:
        raise RuntimeError("openai 库未安装: pip install openai")
    if not API_KEY:
        raise RuntimeError("请在 test.py 中填写 API_KEY")
    client_kwargs = {
        "api_key": API_KEY,
        "timeout": TIMEOUT,
        "max_retries": MAX_RETRIES,
    }
    if BASE_URL:
        client_kwargs["base_url"] = BASE_URL
    return OpenAI(**client_kwargs)


def call_ai(prompt: str) -> str:
    client = build_client()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=400,
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def merge_names(names: List[str]):
    prompt = MERGE_PROMPT_TEMPLATE.format(
        names=json.dumps(names, ensure_ascii=False)
    )
    print("\n==== MERGE PROMPT ====\n")
    print(prompt)
    output = call_ai(prompt)
    print("\n==== MERGE OUTPUT ====\n")
    print(output)


def extract_one(name: str):
    prompt = EXTRACT_PROMPT_TEMPLATE.format(name=name)
    print("\n==== EXTRACT PROMPT ====\n")
    print(prompt)
    output = call_ai(prompt)
    print("\n==== EXTRACT OUTPUT ====\n")
    print(output)


def extract_batch(names: List[str]):
    prompt = BATCH_EXTRACT_PROMPT_TEMPLATE.format(
        count=len(names),
        names=json.dumps(names, ensure_ascii=False)
    )
    print("\n==== BATCH PROMPT ====\n")
    print(prompt)
    output = call_ai(prompt)
    print("\n==== BATCH OUTPUT ====\n")
    print(output)


def main():
    parser = argparse.ArgumentParser(description="Prompt 调试脚本")
    parser.add_argument("--config", default="test/config.yaml")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("list", help="列出可合并的重复组")

    merge_cmd = sub.add_parser("merge", help="对重复组进行 merge")
    merge_cmd.add_argument("--group", type=int, default=0, help="重复组索引")

    extract_cmd = sub.add_parser("extract", help="对单个节点进行 extract")
    extract_cmd.add_argument("--index", type=int, default=0, help="节点索引")

    batch_cmd = sub.add_parser("batch", help="批量 extract")
    batch_cmd.add_argument("--start", type=int, default=0)
    batch_cmd.add_argument("--count", type=int, default=10)

    args = parser.parse_args()

    proxies = load_proxies(args.config)
    if not proxies:
        print("未找到 proxies")
        return

    names = [p.get("name", "") for p in proxies if p.get("name")]

    if args.cmd == "list" or args.cmd is None:
        groups = group_proxies(proxies)
        duplicates = [g for g in groups.values() if len(g) > 1]
        duplicates.sort(key=len, reverse=True)
        print(f"发现重复组数量: {len(duplicates)}")
        for i, group in enumerate(duplicates[:20]):
            group_names = [p.get("name", "") for p in group]
            print(f"[{i}] size={len(group_names)} -> {group_names}")
        return

    if args.cmd == "merge":
        groups = group_proxies(proxies)
        duplicates = [g for g in groups.values() if len(g) > 1]
        duplicates.sort(key=len, reverse=True)
        if not duplicates:
            print("没有重复组")
            return
        group = duplicates[args.group]
        group_names = [p.get("name", "") for p in group]
        merge_names(group_names)
        return

    if args.cmd == "extract":
        if args.index < 0 or args.index >= len(names):
            print("index 越界")
            return
        extract_one(names[args.index])
        return

    if args.cmd == "batch":
        start = max(args.start, 0)
        end = min(start + args.count, len(names))
        extract_batch(names[start:end])
        return


if __name__ == "__main__":
    main()
