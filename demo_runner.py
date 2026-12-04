"""
端到端跑一场面试。用来验证引擎真的会追问、真的会给可解释的分数。

用法：
  python3 demo_runner.py            # 跑"含糊型"候选人（验证追问是否触发）
  python3 demo_runner.py concrete   # 跑"具体型"候选人（验证是否放行）

结果写到 out/ 下，方便拿去讲 demo。
"""

import json
import os
import sys
import time

import engine

JD = """AI 产品经理（面试方向）· 某大厂
负责 AI 面试/评估类产品的设计与落地：
1. 定义面试评估维度与评分标准，能把"面试官的主观判断"拆成可计算的结构
2. 与算法团队协作推进 LLM 评测（rubric 设计、评委一致性、bad case 归因）
3. 面向 C 端做增长：把工具型产品变成有口碑的求职者社区
4. 要求：能自己写 prompt 跑通原型，不依赖研发排期
"""

RESUME = """独立研究者，2026 年 7 月本科毕业（非科班）。
- 独立完成 LLM-as-Judge 评测方法研究，投稿 TMLR，arXiv 预印本已发布
- Kaggle 竞赛：做过表格类比赛，目标冲奖牌
- 开源项目 grill-me：AI 模拟面试，自己写 prompt + 前端，无研发支持
- 写过一个 6GB 显卡能跑的本地训练脚本（Qwen3-4B QLoRA）
"""

# 含糊型：全是"我们"、没数字、没个人动作 —— 引擎应该疯狂追问
VAGUE_ANSWERS = [
    "这个项目我们一起做的，主要是想解决面试评估不客观的问题，我们设计了一套评分维度，效果还不错。",
    "我们参考了一些论文，然后做了实验，结果比 baseline 好一些。",
    "团队沟通这块，我们就是多开会，大家配合得挺好的。",
    "我觉得这个岗位我挺合适的，因为我学习能力强，也比较能吃苦。",
    "差不多就是这样，具体细节我记得不太清了。",
    "目前没有特别想补充的。",
    "这块我们还在推进中，后面会有更完整的数据。",
    "我觉得主要还是靠团队的共同努力吧。",
]

# 具体型：有数字、有个人动作、有失败反思 —— 引擎应该放行
CONCRETE_ANSWERS = [
    "这个项目是我一个人做的，动机很具体：我自己投简历时发现没人给反馈。"
    "我先花了两周抓了 200 份公开的面试复盘帖，人工标注出 5 个高频扣分点，"
    "然后把它写成 rubric 让模型打分。第一个版本评委一致性只有 0.31 的 Kappa，基本等于瞎猜。",
    "后来我发现问题是维度定义太抽象，比如'表达清晰'这种东西模型根本判不了。"
    "我把它拆成可观测的：有没有给数字、有没有说清自己做了什么、有没有提失败。"
    "拆完之后 Kappa 到 0.62，还是不够，我又加了三次采样取中位数，把方差大的题标成'不稳定'不硬给分。",
    "有一次我把 prompt 改得更严厉，想让模型多挑刺，结果它把所有答案都打到 2 分，"
    "完全没有区分度。这个失败让我意识到'严厉'和'准确'是两件事，后来我改成让它必须引用原话当证据，没有证据就判 1 分。",
    "协作方面我确实弱。这个项目没有研发，前端是我边查文档边写的，"
    "第一版用了 3 天做完，但交互很烂，被朋友吐槽'像填问卷'。我才意识到面试产品最重要的是对话节奏。",
    "如果重做，我会先做 5 个用户的访谈再写代码，而不是先写引擎。这是我这次最大的教训。",
    "薪资方面我期望月薪 20k，但我更在意的是能不能继续做评测这条线。",
    "我没有什么要问的了，谢谢。",
]


def make_answer_fn(answers, delay=0.0):
    index = {"i": 0}

    def answer_fn(question):
        if delay:
            time.sleep(delay)
        if index["i"] < len(answers):
            value = answers[index["i"]]
            index["i"] += 1
            return value
        return "这个我暂时没有更多补充。"

    return answer_fn


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "vague"
    answers = CONCRETE_ANSWERS if mode == "concrete" else VAGUE_ANSWERS

    print("=" * 70)
    print(f"模式：{mode}（{'具体型' if mode == 'concrete' else '含糊型'}候选人）")
    print("=" * 70)

    started = time.time()
    result = engine.run_interview(
        jd=JD,
        resume=RESUME,
        answer_fn=make_answer_fn(answers),
        max_turns=6,
    )
    elapsed = time.time() - started

    summary = engine.aggregate_scores(result["grades"])
    result["summary"] = summary
    result["elapsed_seconds"] = round(elapsed, 1)

    os.makedirs("out", exist_ok=True)
    path = f"out/interview_{mode}.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(f"5 维均分（{result['turns']} 轮，耗时 {elapsed:.0f}s）")
    print("=" * 70)
    for dimension, cell in summary.items():
        unstable = f"  不稳定题数={cell['unstable_questions']}" if cell["unstable_questions"] else ""
        print(f"  {cell['label']:<6} {cell['mean']}{unstable}")

    print("\n" + "=" * 70)
    print("面试反馈")
    print("=" * 70)
    print(result["report"])
    print(f"\n完整记录已写入 {path}")


if __name__ == "__main__":
    main()
