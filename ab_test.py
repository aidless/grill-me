"""
对照实验：同一道题、同一个考察点，只换答案，看评分能不能分开"含糊"和"具体"。

这是验证引擎不是瞎打分的最小实验：
  固定 question / topic / rubric / 采样次数
  唯一自变量 = 答案文本

  python3 ab_test.py
"""

import json
import os

import demo_runner
import engine

TOPIC = {
    "name": "结构化拆解能力",
    "hook": "把'面试官的主观判断'拆成可计算的结构",
    "pass_bar": "能说出至少 2 个可观测维度及其判分规则，并给出量化验证结果",
    "difficulty": 2,
}
QUESTION = (
    "你简历里写到「把'面试官的主观判断'拆成可计算的结构」，"
    "先讲讲这件事，你具体做了什么？"
)


def main():
    cases = {
        "含糊答案": demo_runner.VAGUE_ANSWERS[0],
        "具体答案": demo_runner.CONCRETE_ANSWERS[0],
    }

    print("固定：同一 question / 同一 topic / 同一 rubric / 每题独立评 3 次")
    print("=" * 70)

    results = {}
    for label, answer in cases.items():
        print(f"\n[{label}] {answer[:70]}...")
        graded = engine.grade_with_consistency(TOPIC, QUESTION, answer, samples=3)
        results[label] = graded
        if not graded:
            print("  评分失败")
            continue
        for dimension in engine.DIMENSIONS:
            cell = graded[dimension]
            mark = " ±" if cell.get("unstable") else ""
            print(f"  {engine.DIMENSION_LABELS[dimension]:<6} {cell['score']}{mark}  三次={cell['runs']}")

    print("\n" + "=" * 70)
    print("差值（具体 - 含糊），正数 = 引擎判具体答案更好")
    print("=" * 70)
    for dimension in engine.DIMENSIONS:
        a = (results.get("含糊答案") or {}).get(dimension, {}).get("score")
        b = (results.get("具体答案") or {}).get(dimension, {}).get("score")
        if a is not None and b is not None:
            print(f"  {engine.DIMENSION_LABELS[dimension]:<6} {b - a:+.1f}")

    os.makedirs("out", exist_ok=True)
    with open("out/ab_test.json", "w", encoding="utf-8") as handle:
        json.dump({"question": QUESTION, "topic": TOPIC, "results": results}, handle, ensure_ascii=False, indent=2)
    print("\n结果写入 out/ab_test.json")


if __name__ == "__main__":
    main()
