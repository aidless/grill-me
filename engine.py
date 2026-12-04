"""
grill-me · AI 面试拷打引擎

设计要点（和市面上"一问一答式 AI 面试"的区别）：
1. 面试是状态机，不是聊天。每轮都要决定「追问 / 换题 / 收口」，追问由候选人上一句的具体缺口触发。
2. 评分是 rubric + 证据引用，不是让模型直接给个 78 分。
3. 每题独立评 3 次取中位数，离散度大的题标「不稳定」，不硬给分。

所有 LLM 调用走本地 Magpie 网关（http://127.0.0.1:3425），模型可换。
"""

import json
import os
import re
import statistics
import time
import urllib.request

# ----------------------------------------------------------------------------
# 模型通道
# ----------------------------------------------------------------------------

GATEWAY = os.environ.get("GRILL_GATEWAY", "http://127.0.0.1:3425")
MODEL = os.environ.get("GRILL_MODEL", "kiro/qwen3-coder-next")

# 网关里不同 provider 对 max_tokens 的容忍度差别很大：
# 留 2000 时部分模型直接 502，留 900 又会被截断。
# 所以按「能用大输出」的模型排前面，失败自动降级并收紧输出长度。
MODEL_CHAIN = [
    "kiro/qwen3-coder-next",
    "workbuddy/deepseek-v4.1-flash",
    "modelscope/deepseek-ai/DeepSeek-V4.1-Flash-1017",
]


def call_llm(messages, temperature=0.3, max_tokens=1200, retries=2, model=None):
    """
    朴素的一次 chat 调用。按 MODEL_CHAIN 逐个试，全失败才抛异常。
    面试不能因为一次网络抖动中断，所以这里宁可慢一点也别炸。
    """
    candidates = [model] if model else [MODEL] + MODEL_CHAIN
    seen = set()
    ordered = []
    for name in candidates:
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)

    last_error = None
    for model_name in ordered:
        for attempt in range(retries):
            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            body = json.dumps(payload).encode("utf-8")
            try:
                request = urllib.request.Request(
                    GATEWAY + "/v1/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=150) as response:
                    data = json.loads(response.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"] or ""
                if content.strip():
                    return content
                last_error = RuntimeError(f"{model_name} 返回空内容")
            except Exception as error:  # noqa: BLE001 - 网关异常形态很多，统一兜住
                last_error = error
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"所有模型都失败: {last_error}")


def _balance_points(text):
    """找出 text 中每一个「括号刚好配平」的位置，用于把截断的 JSON 切成完整前缀。"""
    stack = []
    points = []
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if stack:
                stack.pop()
            if not stack:
                points.append(index)
    return points


def parse_json(text, default=None):
    """
    模型经常给 ```json 包裹、前后废话、或者干脆被 max_tokens 截断。
    这里按「原样 → 剥围栏 → 截到最后一个配平点 → 补括号」逐级抢救。
    """
    if not text:
        return default

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)

    start = text.find("{")
    if start == -1:
        return default
    body = text[start:]

    end = body.rfind("}")
    if end != -1:
        try:
            return json.loads(body[: end + 1])
        except json.JSONDecodeError:
            pass

    # 截断抢救：取最后一个配平前缀，缺什么补什么
    for point in reversed(_balance_points(body)):
        candidate = body[: point + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    # 最后一招：只救数组里的完整对象
    objects = re.findall(r"\{[^{}]*\}", body)
    if len(objects) >= 2:
        merged = ",".join(objects)
        try:
            return json.loads("[" + merged + "]")
        except json.JSONDecodeError:
            return default
    return default


# ----------------------------------------------------------------------------
# 第一步：把 JD + 简历压成「考察矩阵」
# ----------------------------------------------------------------------------

PLAN_PROMPT = """你是某大厂的资深面试官。下面是一个候选人的目标岗位 JD 和他的简历。

你的任务：设计一份 6 个考察点（topic）的面试蓝图。考察点要覆盖这个岗位真正会卡人的地方，
而不是把 JD 关键词复读一遍。

要求：
- 每个 topic 有一个"钩子"：从候选人简历里挑一个具体条目来验证（hook 直接抄简历原文，不要编，30 字以内）
- 每个 topic 说明"答成什么样算过"（pass_bar），一句话，40 字以内，这是后面打分用的标准
- difficulty 分 1-3：1=热身，2=主考，3=压力题（专门问候选人不愿意被问的部分）
- 每个字段都不许写长段落，越短越好

输出严格 JSON：
{{
  "role": "岗位名",
  "topics": [
    {{"id": 1, "name": "考察点名称", "hook": "简历里的具体条目", "pass_bar": "过线标准", "difficulty": 2}}
  ],
  "red_flags": ["这个岗位上最常见的 3 个减分项"]
}}

JD：
{jd}

简历：
{resume}
"""


def build_plan(jd, resume):
    raw = call_llm(
        [{"role": "user", "content": PLAN_PROMPT.format(jd=jd, resume=resume)}],
        temperature=0.4,
        max_tokens=2000,
    )
    plan = parse_json(raw)
    # 模型偶尔直接吐一个 topics 数组出来，这里做一次归一
    if isinstance(plan, list):
        plan = {"role": "目标岗位", "topics": plan, "red_flags": []}
    if not isinstance(plan, dict) or not plan.get("topics"):
        raise RuntimeError("面试蓝图解析失败，模型原始输出：\n" + raw[:800])
    return plan


# ----------------------------------------------------------------------------
# 第二步：单轮决策（追问 / 换题 / 收口）
# ----------------------------------------------------------------------------

TURN_PROMPT = """你在进行一场{role}岗位的面试。这是第 {turn} 轮。

当前考察点：{topic_name}
这个点要验证的简历条目：{hook}
答成什么样算过：{pass_bar}
难度：{difficulty}/3（3 表示要施压，问候选人不愿意展开的部分）

已经问过的问题和候选人的回答：
{history}

候选人最新回答：
{answer}

请判断下一步动作，只输出 JSON：
{{
  "verdict": "probe" 或 "advance" 或 "wrapup",
  "question": "下一句要说的话（probe 就是追问，advance 就是进入下一个考察点）",
  "trigger": "为什么这么判断，必须引用候选人原话里的具体缺口，一句话",
  "observed": {{
    "has_number": 候选人是否给了可验证的数字,
    "has_own_action": 候选人是否说清了自己做了什么（而不是只讲团队）,
    "has_failure": 候选人是否提到过失败或反思,
    "star_complete": STAR 四要素是否齐全
  }}
}}

判断规则（按优先级）：
1. 回答里全是"我们""大概""负责了""参与了"，没有"我做了 X 然后 Y 结果 Z" → probe，逼出个人动作
2. 没有数字、没有具体时间地点工具 → probe，逼出细节（"当时具体是什么量级"）
3. 回答里有明显矛盾或把功劳全揽 → probe，反着问
4. 同一个考察点已经追问满 3 次 → advance，别把人问死
5. 回答具体、有数字、有个人归因、有反思 → advance
6. 全部考察点都过完 → wrapup
"""


def decide_turn(plan, topic, turn, history, answer):
    prompt = TURN_PROMPT.format(
        role=plan.get("role", "目标"),
        turn=turn,
        topic_name=topic["name"],
        hook=topic.get("hook", "（无）"),
        pass_bar=topic.get("pass_bar", "（无）"),
        difficulty=topic.get("difficulty", 2),
        history=history or "（这是第一问）",
        answer=answer,
    )
    raw = call_llm([{"role": "user", "content": prompt}], temperature=0.5, max_tokens=800)
    decision = parse_json(raw)
    if not isinstance(decision, dict):
        decision = {
            "verdict": "advance",
            "question": "好，那我们换个话题。",
            "trigger": "决策解析失败，保守前进",
            "observed": {},
        }
    return decision


# ----------------------------------------------------------------------------
# 第三步：评分（rubric + 证据引用 + 三次采样取中位数）
# ----------------------------------------------------------------------------

GRADE_PROMPT = """你是面试评分员。对下面这一次问答打分。

考察点：{topic_name}
过线标准：{pass_bar}

问题：{question}
候选人回答：{answer}

对 5 个维度各打 1-5 分（1=明显不合格，3=及格，5=这个岗位里的优秀答案）。
打分必须引用候选人原话作为证据，没有证据可引用就给 1 分并说明"未提供"。

维度定义：
- structure: STAR 是否完整（情境/任务/动作/结果）
- specificity: 是否有可验证的数字、时间、工具名、具体决策
- ownership: 个人贡献是否清晰（不是"我们"糊过去）
- reflection: 是否有失败、权衡、事后改进
- economy: 表达是否经济（冗长铺陈、自我贬低、堆术语都扣分）

只输出 JSON：
{{
  "structure": {{"score": 3, "evidence": "原话引用", "fix": "怎么改能加分"}},
  "specificity": {{"score": 3, "evidence": "...", "fix": "..."}},
  "ownership": {{"score": 3, "evidence": "...", "fix": "..."}},
  "reflection": {{"score": 3, "evidence": "...", "fix": "..."}},
  "economy": {{"score": 3, "evidence": "...", "fix": "..."}}
}}
"""

DIMENSIONS = ["structure", "specificity", "ownership", "reflection", "economy"]
DIMENSION_LABELS = {
    "structure": "结构完整",
    "specificity": "具体细节",
    "ownership": "个人归因",
    "reflection": "反思深度",
    "economy": "表达经济",
}


def grade_once(topic, question, answer):
    raw = call_llm(
        [
            {
                "role": "user",
                "content": GRADE_PROMPT.format(
                    topic_name=topic["name"],
                    pass_bar=topic.get("pass_bar", "（无）"),
                    question=question,
                    answer=answer,
                ),
            }
        ],
        temperature=0.2,
        max_tokens=1200,
    )
    result = parse_json(raw)
    # 只接受 dict；模型给数组或纯文本时当这次采样失败，交给下一轮
    return result if isinstance(result, dict) else None


def grade_with_consistency(topic, question, answer, samples=3):
    """
    同一份答案独立评 samples 次。
    取中位数当分数，取「最高分-最低分」当离散度。
    离散度 >= 2 说明 rubric 在这里判不准 —— 宁可标不确定，也不给假精确的分数。
    """
    runs = []
    for _ in range(samples):
        run = grade_once(topic, question, answer)
        if isinstance(run, dict) and run:
            runs.append(run)
    if not runs:
        return None

    merged = {}
    for dimension in DIMENSIONS:
        scores = []
        evidence = ""
        fix = ""
        for run in runs:
            cell = run.get(dimension) or {}
            score = cell.get("score")
            if isinstance(score, (int, float)):
                scores.append(float(score))
            if not evidence and cell.get("evidence"):
                evidence = cell["evidence"]
            if not fix and cell.get("fix"):
                fix = cell["fix"]
        if not scores:
            merged[dimension] = {"score": None, "evidence": evidence, "fix": fix, "spread": None}
            continue
        merged[dimension] = {
            "score": round(statistics.median(scores), 1),
            "spread": round(max(scores) - min(scores), 1),
            "unstable": (max(scores) - min(scores)) >= 2,
            "evidence": evidence,
            "fix": fix,
            "runs": [round(s, 1) for s in scores],
        }
    return merged


# ----------------------------------------------------------------------------
# 第四步：总报告
# ----------------------------------------------------------------------------

REPORT_PROMPT = """你是面试官，刚面完一个{role}岗位的候选人。下面是完整问答和逐题评分。

问答记录：
{transcript}

逐题评分：
{grades}

写一份面试反馈，直接给候选人本人看。要求：
- 开头一句话给结论（会过 / 悬 / 大概率挂），不要客套
- 指出 3 个最致命的回答，每个都要引用原话并说明"面试官听到这句会怎么想"
- 指出 2 个确实打动人的点（如果真没有就写"没有"）
- 给 3 条可立刻执行的重写建议（针对同一道题，给出改写后的示范句）
- 最后一段：如果明天就要面，最该练的一件事

输出 Markdown，不要用"总体来说""希望对你有帮助"这类废话。
"""


def build_report(plan, transcript, grades):
    return call_llm(
        [
            {
                "role": "user",
                "content": REPORT_PROMPT.format(
                    role=plan.get("role", "目标"),
                    transcript="\n\n".join(transcript),
                    grades=json.dumps(grades, ensure_ascii=False, indent=1)[:6000],
                ),
            }
        ],
        temperature=0.6,
        max_tokens=2500,
    )


# ----------------------------------------------------------------------------
# 把上面四步串成一条面试
# ----------------------------------------------------------------------------

class InterviewSession:
    """
    一场面试的状态。CLI 和 HTTP 服务共用同一套推进逻辑。

    用法：
        session = InterviewSession(jd, resume)
        question = session.start()          # 拿到第一问
        step = session.step(answer)         # 提交回答，拿到下一步
        step["question"] / step["verdict"] / step["done"]
    """

    def __init__(self, jd, resume, max_turns=12, samples=3):
        self.jd = jd
        self.resume = resume
        self.max_turns = max_turns
        self.samples = samples

        self.plan = None
        self.topics = []
        self.topic_index = 0
        self.probes_in_topic = 0
        self.turn = 0
        self.question = ""
        self.transcript = []
        self.grades = []
        self.finished = False

    # -- 开场 ---------------------------------------------------------------
    def start(self):
        self.plan = build_plan(self.jd, self.resume)
        self.topics = self.plan["topics"]
        first_topic = self.topics[0]
        # 开场第一问永远基于简历钩子，不从概念题开始
        self.question = (
            f"我们开始。你简历里写到「{first_topic.get('hook', first_topic['name'])}」，"
            f"先讲讲这件事，你具体做了什么？"
        )
        return self.question

    # -- 推进一步 -----------------------------------------------------------
    def step(self, answer):
        if self.finished:
            return {"done": True, "question": "", "verdict": "finished", "trigger": "", "scores": None}

        self.turn += 1
        topic = self.topics[self.topic_index]
        self.transcript.append(f"[第{self.turn}轮 · {topic['name']}]\n问：{self.question}\n答：{answer}")

        graded = grade_with_consistency(topic, self.question, answer, samples=self.samples)
        if graded:
            record = {"turn": self.turn, "topic": topic["name"], "question": self.question, "answer": answer, "scores": graded}
            self.grades.append(record)

        history = "\n".join(self.transcript[-6:])
        decision = decide_turn(self.plan, topic, self.turn, history, answer)
        verdict = decision.get("verdict", "advance")

        # 追问上限 3 次 + 全场轮次上限，两个都要卡，否则 AI 会把人钉在同一个点上问到没完
        if verdict == "probe" and self.probes_in_topic < 3 and self.turn < self.max_turns:
            self.question = decision.get("question") or "能说得再具体一点吗？"
            self.probes_in_topic += 1
            return {
                "done": False,
                "verdict": "probe",
                "question": self.question,
                "trigger": decision.get("trigger", ""),
                "observed": decision.get("observed", {}),
                "scores": graded,
                "turn": self.turn,
                "topic": topic["name"],
            }

        if verdict == "wrapup" or self.turn >= self.max_turns:
            self.finished = True
            return {
                "done": True,
                "verdict": "wrapup",
                "question": "",
                "trigger": decision.get("trigger", ""),
                "observed": decision.get("observed", {}),
                "scores": graded,
                "turn": self.turn,
                "topic": topic["name"],
            }

        # advance：换下一个考察点
        self.topic_index += 1
        self.probes_in_topic = 0
        if self.topic_index >= len(self.topics):
            self.finished = True
            return {
                "done": True,
                "verdict": "wrapup",
                "question": "",
                "trigger": "所有考察点已过完",
                "scores": graded,
                "turn": self.turn,
                "topic": topic["name"],
            }

        next_topic = self.topics[self.topic_index]
        self.question = (
            decision.get("question")
            or f"换个方向。关于「{next_topic.get('hook', next_topic['name'])}」，展开讲讲。"
        )
        return {
            "done": False,
            "verdict": "advance",
            "question": self.question,
            "trigger": decision.get("trigger", ""),
            "observed": decision.get("observed", {}),
            "scores": graded,
            "turn": self.turn,
            "topic": topic["name"],
            "next_topic": next_topic["name"],
        }

    # -- 结算 ---------------------------------------------------------------
    def report(self):
        report_text = build_report(self.plan, self.transcript, self.grades)
        return {
            "plan": self.plan,
            "turns": self.turn,
            "transcript": self.transcript,
            "grades": self.grades,
            "summary": aggregate_scores(self.grades),
            "report": report_text,
        }

    def snapshot(self):
        """给前端的轻量状态。"""
        return {
            "finished": self.finished,
            "turn": self.turn,
            "topic_index": self.topic_index,
            "topics_total": len(self.topics),
            "question": self.question,
        }


def run_interview(jd, resume, answer_fn, max_turns=12, verbose=True):
    """阻塞式跑完一整场，给 CLI / 离线测试用。"""
    session = InterviewSession(jd, resume, max_turns=max_turns)
    question = session.start()

    if verbose:
        print(f"[蓝图] {session.plan.get('role')} · {len(session.topics)} 个考察点")
        for topic in session.topics:
            print(f"  {topic['id']}. {topic['name']} (难度{topic.get('difficulty', 2)})")

    while True:
        answer = answer_fn(question)
        step = session.step(answer)
        if verbose:
            print(f"\n[第{step['turn']}轮 · {step['topic']}] Q: {question}")
            print(f"                       A: {answer[:120]}")
            print(f"      -> {step['verdict']}｜{step.get('trigger', '')}")
        if step["done"]:
            break
        question = step["question"]

    result = session.report()
    return result


def aggregate_scores(grades):
    """把逐题分数压成 5 维均值 + 不稳定的维度清单。"""
    summary = {}
    for dimension in DIMENSIONS:
        values = []
        unstable_count = 0
        for item in grades:
            cell = item["scores"].get(dimension) or {}
            if cell.get("score") is not None:
                values.append(cell["score"])
            if cell.get("unstable"):
                unstable_count += 1
        summary[dimension] = {
            "label": DIMENSION_LABELS[dimension],
            "mean": round(statistics.mean(values), 2) if values else None,
            "unstable_questions": unstable_count,
            "n": len(values),
        }
    return summary
