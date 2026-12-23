# Improvements to Small Language Models

**TL;DR:** Small language models made amazing progress this year, but not where I expected. At least in my little experiment, the models got about as many answers right as they did in April. By December, my laptop was giving me those answers three to four times faster.

*I asked AI to write the rest of this post because the details of how inference got faster are outside my expertise.*

## Same laptop, shorter wait

I ran the [same 20 business questions](https://djouallah.github.io/semantic_sql_testing/) on a laptop with 4 GB of GPU memory. The models wrote SQL, and I checked the results against reference answers.

Qwen3-4B averaged **89% accuracy in April and 90% in December**. The average wait per question fell from **13 seconds to 3**. Gemma 4 E4B had already answered all 20 questions correctly in one April run. That took 43 seconds per question. In December, it did it in 13.

## What changed?

Normally, a model writes one token at a time. But it can check several proposed tokens in one go. The trick is to get a good guess cheaply. That's called *speculative decoding*.

For Qwen, llama.cpp used **n-grams**. If the model starts writing `SUM(sale_amount)`, why not look up what came next in an earlier SQL example? For Gemma, **multi-token prediction (MTP)** used a small trained helper to suggest the next few tokens. In both cases, the main model has the final say.

To separate these tricks from other software updates, I [switched them off and on](../FINDINGS.md#where-the-speedup-comes-from) using the same llama.cpp build. N-grams alone made Qwen **2.3 times faster**. MTP made Gemma **3 times faster** in one pair of runs. Repetitive SQL is particularly friendly to these tricks, so I wouldn't expect the same gains everywhere.

## Why I'm optimistic

I'm very optimistic that this is just the beginning. [Andrej Karpathy](https://www.youtube.com/watch?v=jfqDiCSu4PI) has theorized that a billion parameters might be enough for a model that knows very little about the world but can reason and use tools to look things up.

That sounds pretty reasonable to me. I don't expect a model to know how my business calculates net sales. That's what the semantic model is for. I just need it to read the definition and write the right SQL.

I can easily imagine running this benchmark again with a one-billion-parameter model and getting 19 out of 20 right on the same laptop.