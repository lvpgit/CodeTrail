"""用同题共同成功的会话比较压缩前后的 Token 用量，分别展示真实用量和离线估算。"""

from collections import defaultdict

from evals.experiments.context.metrics import LIVE_CONTEXT_UNIT, answer_quality, delivered
from evals.experiments.groups import CURRENT_VARIANTS, WITH_DEDUP
from evals.pilots.context import DEDUP_VARIANTS, PRUNE_VARIANTS, QUOTE_VARIANTS, RECENT_VARIANTS


def context_pairs(rows: list[dict], *, delivery_only: bool = False) -> dict:
    """比较同题同次的用量，默认要求双方严格通过，辅助对照只放宽中间确认。"""
    by_trial = defaultdict(dict)
    for row in rows:
        by_trial[row["code"], row["repeat"]][row["variant"]] = row
    result = {}
    comparisons = (
        ("intact", "trim"), ("intact", "summary"),
        *QUOTE_VARIANTS.items(), *RECENT_VARIANTS.items(), *DEDUP_VARIANTS.items(),
        *PRUNE_VARIANTS.items(), *CURRENT_VARIANTS.items(),
    )
    for reference, variant in comparisons:
        matched = excluded = baseline = other = 0
        trials = []
        for group in by_trial.values():
            if variant not in group or reference not in group:
                continue
            left, right = group[reference], group[variant]
            eligible = all(
                delivered(r) if delivery_only else r["status"] == "passed" for r in (left, right)
            )
            if (not eligible or left.get("history_sha256") != right.get("history_sha256")
                    or any(r["context"]["total"] is None for r in (left, right))):
                excluded += 1
                continue
            baseline += left["context"]["total"]
            other += right["context"]["total"]
            matched += 1
            # 分开看每个场景，避免长日志节省的用量掩盖短对话里的额外开销。
            if variant in RECENT_VARIANTS.values():
                old, new = left["context"], right["context"]
                trials.append({
                    "task": left["task"], "repeat": left["repeat"],
                    "count_total": old["total"], "token_total": new["total"],
                    "count_summaries": old["summaries"], "token_summaries": new["summaries"],
                    "saving": 1 - new["total"] / old["total"] if old["total"] else None,
                })
        if matched + excluded:
            result[variant] = {
                "matched": matched, "excluded": excluded, "reference": reference,
                reference: baseline, "strategy": other,
                "saving": 1 - other / baseline if baseline else None,
            }
            if trials:
                result[variant]["trials"] = trials
    return result


def quality_table(groups: dict) -> list[str]:
    """展示各组问答的验收结果，让读者看出失败发生在中间确认、最终格式还是内容。"""
    lines = [
        "### 多轮问答分项验收", "",
        "严格通过决定原成绩。交付合格只忽略中间确认，仍要求按规定操作、正常结束且整条答案正确。"
        "精确 OK 按实际确认轮次统计。其余列按会话统计，运行异常单列。", "",
        "可解析指整条回复是 JSON 对象。内容吻合还包括从额外文字中提取到完全正确对象的情况，"
        "仅供诊断，不证明信息来自记忆，也不计为交付合格。", "",
        "| 组别 | 已判分 | 异常 | 严格通过 | 交付合格 | 精确 OK |"
        " 可解析 | 整条答案正确 | 内容吻合 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, counts in groups.items():
        ack = f"{counts['ack_ok']}/{counts['ack_total']}" if counts["ack_total"] else "—"
        lines.append(
            f"| {name} | {counts['scored']} | {counts['errors']} | {counts['strict']} | "
            f"{counts['delivered']} | {ack} | {counts['json_objects']} | "
            f"{counts['answer_correct']} | {counts['content_correct']} |"
        )
    return [*lines, ""]


def current_table(meta: dict, rows: list[dict]) -> list[str]:
    """逐题展示早期摘要和当前策略的交付结果、整段用量及实际触发的工具清理。"""
    lines = [
        "### 早期摘要与当前策略", "",
        "summary 在指定轮次检查压缩，automatic 在请求超预算时自动处理，两类分别比较。"
        "早期组按消息条数保留近期对话，关闭用户原话和工具清理。"
        "两组共用当前请求预算、预览和输出上限调整逻辑。", "",
        f"带 -current 的组按 {meta['compact_recent_tokens']:,} Token 保留近期交互，"
        f"另留最多 {meta['compact_user_tokens']} Token 原话。开启读取去重、旧列表和通用清理。"
        f"通用清理保护最近两轮及较早结果中的 {meta['tool_prune_protect_tokens']:,} Token，"
        f"净节省达到 {meta['tool_prune_min_tokens']:,} Token 才采用。", "",
        "三类清理按生效请求数统计。召回列为成功调用次数 / 尝试次数。"
        "整段用量包含摘要及召回后的模型请求，未通过的会话不计入节省比例。", "",
        "| 任务 | 组别 | 序号 | 完整通过 | 整段用量 | 摘要次数 |"
        " 读取去重 | 旧列表 | 通用清理 | 召回 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        events = row["trace"]
        recalls = [e for e in events if e.get("name") == "RecallToolResult"]
        hits = [sum(e["kind"] == k for e in events)
                for k in ("read_dedup", "search_prune", "tool_prune")]
        context = row.get("context", {})
        total = context.get("total")
        amount = f"{total:,}" if total is not None else "—"
        lines.append(
            f"| {row['task']}.json | {row['variant']} | {row['repeat']} | "
            f"{'是' if row['status'] == 'passed' else '否'} | {amount} | "
            f"{context.get('summaries', '—')} | {hits[0]} | {hits[1]} | {hits[2]} | "
            f"{sum(e['status'] == 'ok' for e in recalls)}/{len(recalls)} |"
        )
    return [*lines, ""]


def recent_table(pairs: dict) -> list[str]:
    """让读者逐题核对两种保留策略是否触发了摘要，以及整段会话的用量差异。"""
    trials = [trial for data in pairs.values() for trial in data.get("trials", [])]
    if not trials:
        return []
    lines = [
        "", "### 按条数和按 Token 保留的逐题对照", "",
        "只列入双方均通过且用量齐全的配对。总量含摘要请求，负值表示用量增加。"
        "固定轮次检查时，如果原文全部放得下，程序会跳过摘要。", "",
        "| 题目 | 序号 | 按条数摘要次数 | 按 Token 摘要次数 | 原总量 | 新总量 | 减少比例 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for trial in trials:
        rate = "—" if trial["saving"] is None else f"{trial['saving']:.2%}"
        lines.append(
            f"| {trial['task']}.json | {trial['repeat']} | {trial['count_summaries']} | "
            f"{trial['token_summaries']} | {trial['count_total']:,} | "
            f"{trial['token_total']:,} | {rate} |"
        )
    return lines


def json_description(issues: dict) -> str:
    """将 JSON 检查结果翻译成可以直接定位到题目字段的说明。"""
    if "format" in issues:
        return {
            "missing_file": "缺少目标文件", "invalid_json": "JSON 无法解析",
            "not_object": "JSON 顶层不是对象",
        }[issues["format"]]
    labels = {"missing": "缺失", "wrong_type": "类型错误", "wrong_value": "值错误"}
    errors = [f"{key} {labels[code]}" for key, code in issues.get("fields", {}).items()]
    if "extra_count" in issues:
        errors.append(f"多出 {issues['extra_count']} 个字段")
    return "，".join(errors) or "通过"


def summary_diagnostics(rows: list[dict]) -> list[str]:
    """列出每次没有替换历史的原因，让读者区分正常跳过和执行中断。"""
    causes = {
        "no_older_messages": "没有需要摘要的旧交互",
        "current_too_large": "去掉历史后当前交互仍超预算",
        "source_too_large": "摘要请求超预算",
        "request_error": "摘要请求异常",
        "no_response": "未收到完整响应",
        "output_limit": "摘要达到输出上限",
        "tool_requested": "摘要请求调用工具",
        "abnormal_stop": "摘要异常结束",
        "empty_summary": "摘要正文为空",
        "no_reduction": "新摘要未缩小请求",
        "still_over_budget": "替换后仍超预算",
    }
    states = {"skipped": "跳过", "error": "中断", "cancelled": "取消"}
    entries = []
    for row in rows:
        for event in row.get("trace", []):
            if event["kind"] != "summary" or event["status"] not in states:
                continue
            reason = causes.get(event.get("reason"), "未记录具体原因")
            if event.get("reason") == "no_reduction" and event.get("mode") == "auto":
                if event["status"] == "error":
                    reason += "，本地调整后仍超预算"
                elif event.get("fallback") == "output_limit":
                    reason += "，临时调低输出上限"
                else:
                    reason += "，改用工具预览"
            task = f"{row['task']}.json" if "task" in row else row["code"]
            entries.append(
                f"| {task} | {row['variant']} | {row['repeat']} | "
                f"{event['turn']} | {states[event['status']]} | {reason} | "
                f"{event.get('older_tokens', '—')} | {event.get('before', '—')} | "
                f"{event.get('candidate_tokens', '—')} |"
            )
    if not entries:
        return []
    return [
        "", "### 哪些摘要没有替换历史", "",
        "跳过时保留原文。旧消息只计待摘要的消息，替换前和试替换均估算主请求总量，"
        "含输出预留，不含可选原话。单位为估算 Token，缺少记录用 — 表示。", "",
        "| 题目 | 组别 | 次数 | 用户轮次 | 结果 | 原因 | 旧消息 | 替换前 | 试替换 |",
        "|---|---|---:|---:|---|---|---:|---:|---:|",
        *entries,
    ]


def failure_table(rows: list[dict]) -> list[str]:
    """分开显示中间确认、最终功能和其他失败项，让读者看出答对却未完整交付的原因。"""
    failed = [r for r in rows if r["status"] != "passed"]
    if not failed:
        return []
    labels = {"empty": "空回复", "ok_with_text": "OK 附带其他内容", "other": "其他回复"}
    lines = [
        "", "### 失败定位", "",
        "中间轮须只回复 OK。最终功能单独检查答案、目标文件或测试，未验收表示没有结果。"
        "若 JSON 外还有说明文字或代码围栏，单独核对其中的对象，整份交付仍按格式错误计分。", "",
        "| 题号 | 组别 | 次数 | 未通过的中间确认 | 最终功能 | JSON 检查 |"
        " 其他失败项或停止原因 | 内嵌对象检查（不计分） |",
        "|---|---|---:|---|---|---|---|---|",
    ]
    for row in failed:
        # 中断时可能还没执行最终判分，直接按已结束的轮次展示确认结果。
        acks = [
            f"第 {e['turn']} 轮 {labels.get(e.get('ack_kind'), '未精确匹配')}"
            for e in row["trace"] if e.get("ack") is False
        ]
        outcome = {True: "通过", False: "失败", None: "未验收"}[row["functional_passed"]]
        issues = row.get("context", {}).get("json_issues")
        detail = json_description(issues) if issues is not None else "—"
        embedded = row.get("context", {}).get("embedded_json_issues")
        content = json_description(embedded) if embedded is not None else "—"
        if issues is None and any(k.startswith("field_") for k in row["checks"]):
            detail = "通过" if row["functional_passed"] else "旧记录，无法确定原因"
        other = [
            key for key, passed in row["checks"].items()
            if not passed and key not in ("answer", "file")
            and not key.startswith(("ack_", "field_"))
        ]
        reason = "，".join(other) if row["checks"].get("end_turn") else row["reason"]
        lines.append(
            f"| {row['code']} | {row['variant']} | {row['repeat']} | {'，'.join(acks) or '—'} | "
            f"{outcome} | {detail} | {reason or '—'} | {content} |"
        )
    return lines


def fixed_history_table(rows: list[dict]) -> list[str]:
    """单列检查点后的交付质量和日志补读，让字段正确性与中间确认分别可见。"""
    lines = [
        "### 固定历史对照", "",
        "同题两组从相同的预设对话和真实日志读取结果开始。前段不调用模型、不计分，"
        "只统计压缩检查及后续请求。两组的 history_sha256 可在 results.jsonl 中核对。", "",
        "字段分母只含可直接解析为 JSON 对象的交卷。补读次数只统计交卷轮。"
        "严格通过还要求检查点后的中间确认和指定读取符合要求。", "",
        "| 组别 | 尝试 | 严格通过 | 最终 JSON 全对 | 可解析对象 | 正确字段 | 交卷补读次数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)
    for variant, group in groups.items():
        parsed = []
        rereads = []
        for row in group:
            context = row.get("context", {})
            issues = context.get("json_issues")
            if issues is not None and "format" not in issues:
                parsed.append(row)
            if context.get("final_log_rereads") is not None:
                rereads.append(context["final_log_rereads"])
        fields = [
            ok for row in parsed for key, ok in row["checks"].items() if key.startswith("field_")
        ]
        score = f"{sum(fields)}/{len(fields)}" if fields else "—"
        count = sum(rereads) if rereads else "—"
        passed = sum(row["status"] == "passed" for row in group)
        correct = sum(row["functional_passed"] is True for row in group)
        lines.append(
            f"| {variant} | {len(group)} | {passed} | {correct} | "
            f"{len(parsed)} | {score} | {count} |"
        )
    return [*lines, ""]


def context_tables(meta: dict, rows: list[dict], summary: dict) -> list[str]:
    """把预算、逐轮用量、关键字段和停止原因写入专项报告，避免用提前停止的低消耗算收益。"""
    live = meta["mode"] == "live"
    unit = "完整输入加输出 Token" if live else "估算输入 Token"
    fixed = bool(meta.get("fixed_history"))
    pairs = context_pairs(rows)
    summary["context"] = {
        "unit": LIVE_CONTEXT_UNIT if live else "estimated_input", "pairs": pairs,
    }
    lines = [
        "## 上下文专项", "",
        f"总预算 {meta['context_budget']:,}，主请求输出预留 {meta['max_tokens']:,}，"
        f"摘要输出预留 {meta['summary_max_tokens']:,}，"
        f"按条数保留时目标为 {meta['compact_keep_recent']} 条消息。"
        "轮数上限按每条用户输入计算。", "",
        "本节累计主模型和摘要的全部输入与输出，输入含缓存读取和写入。"
        "减少比例只衡量 Token 数量，费用需按各类用量分别计算。"
        if live else
        "**仅供离线校准。** 回复、摘要和交付物由脚本提供，估算只计请求输入。"
        "不能据此判断真实模型是否记住了要求或实际节省了多少费用。", "",
    ]
    # 问答题单列，避免把改文件、跑测试等任务算入回答格式统计。
    answers = [r for r in rows if r.get("kind") == "answer"]
    delivery_pairs = {}
    if answers:
        by_variant = defaultdict(list)
        for row in answers:
            by_variant[row["variant"]].append(row)
        quality = {name: answer_quality(group) for name, group in by_variant.items()}
        delivery_pairs = context_pairs(answers, delivery_only=True)
        summary["context"].update(quality=quality, delivery_pairs=delivery_pairs)
        lines += quality_table(quality)
    if fixed:
        lines += fixed_history_table(rows)
    elif not any(r["variant"] in CURRENT_VARIANTS.values() for r in rows):
        lines += [
            "intact 保留全部历史，trim 在指定轮次裁剪，summary 在相同位置生成摘要。"
            "automatic 仅在超预算时自动尝试摘要。压力题只比较能否继续，超限计入失败。", "",
        ]
    if any(row["variant"] in CURRENT_VARIANTS.values() for row in rows):
        lines += current_table(meta, rows)
    elif any(row["variant"] in WITH_DEDUP for row in rows):
        prune = any(row["variant"] in PRUNE_VARIANTS.values() for row in rows)
        kind = "search_prune" if prune else "read_dedup"
        difference = (
            "-dedup 和 -prune 都开启读取去重，只有 -prune 省略已用于定位文件的旧列表。"
            if prune else "-recent 和 -dedup 只在是否省略重复读取内容上有区别，后者开启。"
        )
        lines += [
            f"{difference}近期原文预算为 {meta['compact_recent_tokens']:,} Token，"
            f"原话上限为 {meta['compact_user_tokens']} Token。"
            "每次请求单独计数，直接省下的估算输入不等于整段会话的用量差。", "",
            "| 题号 | 组别 | 次数 | 生效的请求数 | 缩短的结果数 | 直接减少的估算输入 Token |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for row in rows:
            hits = [e for e in row["trace"] if e["kind"] == kind]
            lines.append(
                f"| {row['code']} | {row['variant']} | {row['repeat']} | {len(hits)} | "
                f"{sum(e['count'] for e in hits)} | {sum(e['saved_tokens'] for e in hits):,} |"
            )
        lines.append("")
    elif meta.get("compact_recent_tokens"):
        lines += [
            f"-quotes 按消息条数保留近期原文，-recent 按 {meta['compact_recent_tokens']:,} 个估算 "
            f"Token 保留。两组的早期用户原话上限均为 {meta['compact_user_tokens']} 个估算 Token。"
            "最新交互始终保留，可能单独超过近期目标。无后缀的组关闭原话并使用条数目标。", "",
            "### 摘要后留下了多少原文", "",
            "每行对应一次成功摘要。只统计保留的原始消息，包含工具调用和结果，"
            "不含摘要、额外原话或输出预留。没有触发摘要的会话不列出。", "",
            "| 题目 | 组别 | 次数 | 用户轮次 | 移入摘要的消息数 | 保留消息数 | 原文估算 Token |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            for event in row["trace"]:
                if event["kind"] == "summary" and "kept_tokens" in event:
                    lines.append(
                        f"| {row['task']}.json | {row['variant']} | {row['repeat']} | "
                        f"{event['turn']} | {event['removed']} | {event['kept_messages']} | "
                        f"{event['kept_tokens']:,} |"
                    )
        lines.append("")
    elif meta.get("compact_user_tokens"):
        lines += [
            f"带 -quotes 的组允许保留最多 {meta['compact_user_tokens']} 个估算 Token 的用户原话。"
            "对照组关闭原话。没有触发摘要时，两组走相同流程。", "",
        ]
    if not live and any(r["variant"] == "intact" and r["track"] in ("overflow", "preview")
                        for r in rows):
        lines += ["压力题中 intact 触发 context_budget 是预设反例，仍按未交付显示。", ""]
    if pairs:
        scope = "从同一快照的压缩检查开始计算" if fixed else "统计整段会话"
        lines += [
            "### 同题用量对照", "",
            "按题号与重复编号匹配，主表要求两组都严格通过，辅助表仅比较交付合格的问答。"
            "两表均排除用量缺失或起始快照不同的配对。"
            f"{scope}，单位为{unit}。", "",
        ]
    for title, comparison in (("严格通过", pairs), ("问答交付合格（辅助）", delivery_pairs)):
        if not comparison:
            continue
        lines += [
            f"| {title} | 有效对数 | 排除对数 | 基线组 | 策略组 | 合计减少比例 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, data in comparison.items():
            reference = data["reference"]
            rate = "—" if data["saving"] is None else f"{data['saving']:.1%}"
            # 没有共同成功的会话时，零表示没有样本，不能解释成模型没有消耗 Token。
            base = f"{data[reference]:,}" if data["matched"] else "—"
            strategy = f"{data['strategy']:,}" if data["matched"] else "—"
            lines.append(
                f"| {reference} → {name} | {data['matched']} | {data['excluded']} | "
                f"{base} | {strategy} | {rate} |"
            )
        lines.append("")
    lines += recent_table(pairs)
    lines += summary_diagnostics(rows)
    lines += failure_table(rows)
    start = "首项只计压缩检查，之后逐轮累计" if fixed else "从第一轮起逐轮累计"
    lines += [
        "", "### 每次会话的压缩与验收", "",
        f"{start}{unit}。"
        "摘要次数只计成功替换，摘要用量已含在累计值中，包含未采用的摘要请求。"
        "补读指交卷时再次读取前面已读过的 build.log，包括局部读取。"
        "只有能解析为 JSON 对象的交付物才统计字段得分。", "",
        "| 题号 | 组别 | 次数 | 结果 | 正确字段 | 裁剪 | 摘要次数 | 摘要用量 |"
        " 预览 | Read | 交卷补读 | 逐轮累计用量 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        ctx = r.get("context")
        if not ctx:
            continue
        fields = [v for k, v in r["checks"].items() if k.startswith("field_")]
        # 旧记录只有字段布尔值，全错也可能是整份 JSON 没能解析。
        issues = ctx.get("json_issues")
        parsed = "format" not in issues if issues is not None else any(fields)
        score = f"{sum(fields)}/{len(fields)}" if fields and parsed else "—"
        result = {"passed": "通过", "failed": "未通过", "error": "异常"}[r["status"]]
        cumulative = " → ".join(
            str(t["cumulative"]) if t["cumulative"] is not None else "—" for t in ctx["turns"]
        )
        cost = ctx.get("summary_total")
        rereads = ctx.get("final_log_rereads")
        lines.append(
            f"| {r['code']} | {r['variant']} | {r['repeat']} | {result} | "
            f"{score} | {ctx['trims']} | {ctx['summaries']} | "
            f"{cost if cost is not None else '—'} | {ctx['previews']} | {ctx['reads']} | "
            f"{rereads if rereads is not None else '—'} | {cumulative} |"
        )
    return [*lines, ""]
