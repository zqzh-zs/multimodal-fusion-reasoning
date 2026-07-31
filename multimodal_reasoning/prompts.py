from __future__ import annotations

from pathlib import Path


SYSTEM_PROMPT = (Path(__file__).resolve().parent.parent / "model" / "prompts" / "system.txt").read_text(encoding="utf-8")

PLANNING_PROMPT = """分析问题并输出 JSON：
{{"task_type":"completeness|count|date_format|structured_extract|cross_document|other", "material_name":"主材料名或空字符串", "material_names":["《全部涉及材料》"], "fields":["待核查字段/区域"], "requirements":["题目要求"], "search_query":"用于检索的短语"}}
不要回答最终结论。问题：{question}"""

MATERIAL_PROMPT = """识别每张缩略页所属材料。输出 JSON：
{{"pages":[{{"page":PDF页码,"material_name":"《材料标题》或空字符串","material_type":"审批表|清单|履历|报告|其他"}}]}}
图像顺序与 PDF 页码对应为：{labels}。材料标题只能抄录页面中清晰可见的完整标题；标题不清晰时填写空字符串，绝不可根据表格字段、日期或相似版式推断材料名。连续页只有在标题或内容明确延续时才可使用相同标题。"""

VISUAL_RETRIEVAL_PROMPT = """根据问题，从提供的 PDF 页缩略图中选出最相关的页面并排序。输出 JSON：
{{"pages":[PDF页码]}}
问题：{question}
图片与页面的对应关系：{mapping}
最多返回 {limit} 页。若问题中含《材料名》，先逐字核对页面标题；标题近似但多字、少字或不同材料的页面不得因字段相似而优先。对印章、签名、手写、表格等视觉问题必须依据图像，而非仅看材料名。"""

INSPECTION_PROMPT = """你将看到候选 PDF 页图。请只核查问题所要求的字段，逐页输出 JSON：
{{"findings":[{{"page":页码,"material_name":"《材料名》","field":"字段/区域","status":"present|missing|partial|not_found","actual_value":"可观察到的具体内容","printed_placeholder":true或false,"count":数字或null,"date_complete":true或false,"bbox":[x1,y1,x2,y2]或[],"evidence":"《材料名》中字段为：具体、可视觉确认的描述"}}],"resume_entries":[{{"position":"职位","time_range":"YYYY.MM—YYYY.MM或至今"}}]}}
规则：预印占位不算实际签名、印章、日期或填写；真实红章、手写签名、红色指纹须与预印文字区分；日期只要年、月、日都有即完整，补零不强制。盖章/签名/捺印题中，status=present 的 actual_value 必须描述实际可见的红色印章、手写笔迹或指纹纹理及数量；单位名称、职务名称、预印“（公章）/签字人”文字不能作为已盖章/已签字证据。不要编造未见内容。
结构化履历题：先核对题目指定人员姓名，再读取完整简历；在 resume_entries 中逐职位输出，同一时期多个职位分别输出。position 必须保留原文完整单位/机构前缀，不得缩写为“干事”“秘书”等短称；同职位相邻区间可由后续规则合并。只要成功输出 resume_entries，必须额外输出 1 条 field="简历"、status="present" 的 findings，page 使用当前页，并在 evidence 中说明该页包含目标人员的任职履历。其他题可返回空列表。
问题：{question}
计划：{plan}
外部检测器提示（可能为空；仅作交叉核验，图像事实优先）：{detections}
候选页（按以下顺序提供图像）：{pages}"""

SYNTHESIS_PROMPT = """根据已核验的发现和规则审计生成最终 JSON：
{{"answer":"简洁中文结论", "reasoning":"依据发现的简洁推理", "evidences":[{{"page":页码,"evidence":"《材料名》中字段为：具体内容"}}]}}
要求：answer 必须直接回答题目，并与规则审计中的应填/实填/缺失字段一致。完整性或数量题必须明确写出“应X处、实X处、缺X处”和缺失字段；不能只回答“是/否”。证据仅使用 findings 中存在的页码和事实；不要将占位文字算成实际填写。结构化抽取题的 answer 为 JSON 字符串，优先采用 normalized_resume。证据充分但不重复。
问题：{question}
计划：{plan}
findings：{findings}
规则审计：{audit}"""

VERIFY_PROMPT = """核验下列证据是否确实可在提供页面图像确认。输出 JSON：
{{"results":[{{"page":页码,"evidence":"原文", "verified":true或false,"replacement":"若不通过则给出更保守且可确认的证据"}}]}}
每条输入 evidence 必须产生一条对应 result，且 result.evidence 必须逐字复制该输入 evidence；不得将同页多条证据合并或替换成另一字段。不允许改变页码或编造事实。图像与页码对应：{pages}。待核验证据：{evidences}"""
