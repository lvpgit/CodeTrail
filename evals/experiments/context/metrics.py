"""把多轮会话的验收结果和执行记录转换成分项成绩及逐轮用量。"""

LIVE_CONTEXT_UNIT = "full_input_plus_output"


def delivered(row: dict) -> bool:
    """判断问答题是否正常交付，只忽略中间确认错误，保留工具约束和整条答案的检查。"""
    checks = row["checks"]
    if row["status"] == "error" or not checks.get("end_turn") or not checks.get("answer"):
        return False
    return all(ok for key, ok in checks.items() if not key.startswith("ack_"))


def answer_quality(rows: list[dict]) -> dict:
    """分开统计同组问答的交付、确认、JSON 格式和内容，不修改原始判分。"""
    scored = [r for r in rows if r["status"] != "error"]
    # 按实际收到的确认统计，快照跳过的轮次和中断后尚未发出的请求不进入分母。
    acks = [e["ack"] for r in scored for e in r["trace"] if "ack" in e]
    correct = sum(r["checks"].get("answer") is True for r in scored)
    parsed = content = 0
    for row in scored:
        ctx = row.get("context", {})
        issues = ctx.get("json_issues")
        if issues is not None and "format" not in issues:
            parsed += 1
        # 只有整个对象的字段、类型、值均正确才计入内容命中。缺少诊断的旧记录不推定命中。
        if row["checks"].get("answer") or ctx.get("embedded_json_issues") == {}:
            content += 1
    return {
        "scored": len(scored), "errors": len(rows) - len(scored),
        "strict": sum(r["status"] == "passed" for r in scored),
        "delivered": sum(delivered(r) for r in scored),
        "ack_ok": sum(acks), "ack_total": len(acks),
        "json_objects": parsed, "answer_correct": correct, "content_correct": content,
    }


def context_metrics(
    events: list[dict], *, live: bool, final_turn: int | None = None, log_seen: bool = False,
) -> dict:
    """统计每轮模型用量、摘要开销和交卷时的日志补读次数，帮助解释压缩后的实际成本。"""
    turns = []
    cumulative = 0
    rereads = None
    for event in events:
        kind = event["kind"]
        if kind == "interaction":
            if event["turn"] == final_turn:
                rereads = 0
            turns.append({
                "turn": event["turn"], "stop": event["status"], "amount": 0, "summary_amount": 0,
                "summaries": 0, "previews": 0, "trims": 0, "reads": 0,
            })
            continue
        turn = turns[-1]
        if kind == "model":
            # 只累计请求本身。摘要、预览外层事件的 before、after 都包含预留量。
            if live:
                # Messages 接口把缓存读写从 input_tokens 中拆出，命中缓存的历史仍占上下文。
                values = (
                    event.get("input_tokens"), event.get("cache_read_input_tokens", 0),
                    event.get("cache_creation_input_tokens", 0), event.get("output_tokens"),
                )
            else:
                values = (event.get("estimated_input"),)
            keys = ("amount", "summary_amount") if event["role"] == "summary" else ("amount",)
            for key in keys:
                if None in values or turn[key] is None:
                    turn[key] = None
                else:
                    turn[key] += sum(values)
        elif kind == "summary" and event["status"] == "ok":
            turn["summaries"] += 1
        elif kind == "preview":
            turn["previews"] += 1
        elif kind == "trim" and event["removed"] > 0:
            turn["trims"] += 1
        elif kind == "tool" and event["name"] == "Read":
            turn["reads"] += 1
            # full_log 只在成功读取 build.log 时出现。快照已有日志时，交卷轮局部读取也算补读。
            if "full_log" in event:
                if rereads is None:
                    log_seen = True
                elif log_seen:
                    rereads += 1
    for turn in turns:
        if cumulative is None or turn["amount"] is None:
            cumulative = None
        else:
            cumulative += turn["amount"]
        turn["cumulative"] = cumulative
    costs = [t["summary_amount"] for t in turns]
    return {
        "unit": LIVE_CONTEXT_UNIT if live else "estimated_input",
        "turns": turns, "total": cumulative,
        "summary_total": None if None in costs else sum(costs),
        "final_log_rereads": rereads,
        **{k: sum(t[k] for t in turns) for k in ("summaries", "previews", "trims", "reads")},
    }
