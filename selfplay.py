"""
AI 打 AI：让另一个模型扮演候选人，自动跑完整场面试。

用途有两个：
  1. 黑客松演示时不用真人现场打字，点一下就能看到完整对话
  2. 批量造面试语料（换 persona 就是换样本），用来测评分稳定性

  python3 selfplay.py vague       # 含糊型候选人
  python3 selfplay.py concrete    # 具体型候选人
  python3 selfplay.py vague 4     # 只跑 4 轮
"""

import json
import os
import sys
import time

import engine

CANDIDATE_PROMPT = """你在参加一场真实的求职面试，岗位是{role}。

你的人物设定：{persona}

面试官刚说了这句话：
{question}

请只输出你作为候选人会说出口的话，要求：
- 口语、像真人说话，别写成书面报告，别用 Markdown，别分点列条
- 长度 1-4 句话，真人不会一口气讲 500 字
- 不要解释你为什么这么答，不要写"作为候选人我认为"
- 严格贴合人物设定里写的行为特征

你的回答：
"""

PERSONAS = {
    "vague": (
        "你是个准备很不充分的应届生。你其实没深入做过这个项目，但想把话说得漂亮。"
        "你的说话习惯：大量用'我们''团队''大概''负责了''参与了'；从来不给数字、时间、工具名；"
        "被追问时换一个更空的说法绕过去，偶尔说'具体细节记不清了'；从不讲失败和反思；"
        "喜欢用'效果还不错''挺合适的''学习能力强'这类形容词代替事实。"
    ),
    "concrete": (
        "你是个真做过项目的人。你有真实数字、有失败、知道自己哪里弱。"
        "你的说话习惯：先说'我'做了什么，带上具体量级和时间；主动讲一次失败和从中学到什么；"
        "不夸大，被问到不会的地方直接说不熟；偶尔有一两句口语化的自我修正。"
    ),
}


def candidate_answer(question, persona_text, role):
    text = engine.call_llm(
        [
            {
                "role": "user",
                "content": CANDIDATE_PROMPT.format(
                    role=role, persona=persona_text, question=question
                ),
            }
        ],
        temperature=0.9,
        max_tokens=350,
    )
    # 模型偶尔还是会带引号或前后客套，做一次轻量清洗
    text = text.strip().strip('"').strip("「").strip("」").strip()
    return text or "这个我暂时说不太清楚。"


def main():
    persona_key = sys.argv[1] if len(sys.argv) > 1 else "vague"
    max_turns = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    persona_text = PERSONAS[persona_key]

    # 和 demo_runner 用同一份 JD / 简历，方便横向对比
    import demo_runner

    session = engine.InterviewSession(demo_runner.JD, demo_runner.RESUME, max_turns=max_turns)
    question = session.start()
    role = session.plan.get("role", "目标岗位")

    print(f"[selfplay] persona={persona_key} max_turns={max_turns} role={role}")
    started = time.time()

    while True:
        answer = candidate_answer(question, persona_text, role)
        print(f"\nQ: {question}")
        print(f"A: {answer}")

        step = session.step(answer)
        print(f"   -> {step['verdict']} | {step.get('trigger', '')}")

        if step["done"]:
            break
        question = step["question"]

    result = session.report()
    result["persona"] = persona_key
    result["elapsed_seconds"] = round(time.time() - started, 1)

    os.makedirs("out", exist_ok=True)
    path = f"out/selfplay_{persona_key}.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    print("\n" + "=" * 66)
    print("5 维均分")
    print("=" * 66)
    for _, cell in result["summary"].items():
        print(f"  {cell['label']:<6} {cell['mean']}  不稳定题={cell['unstable_questions']}")
    print(f"\n{result['report'][:1500]}")
    print(f"\n完整记录：{path}（耗时 {result['elapsed_seconds']}s）")


if __name__ == "__main__":
    main()
