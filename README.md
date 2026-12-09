# Recovering a base model from a chat model (negative result)

<!-- Drafted by AGY/Gemini and Pi/Claude for wassname, 2026-12-09. -->

A base model is a language model trained only to predict the next token of raw text. A chat model is a base model after more training (post-training) to answer as an assistant. Many labs release only the chat model, so a cheap way to get the base model back would be useful.

## Others report that it works

Two public notes report that a short run of training on raw text turns a chat model back into a base model. Neither note shows a comparison with the true base model.

Jack Morris ([August 2025 thread](https://threadreaderapp.com/thread/1955436067353502083.html)) trained a small adapter on OpenAI's chat model `gpt-oss-20b` with web text, and showed completions that read like a base model's. OpenAI did not release the base model, so he could not measure the distance to it. In a [follow-up](https://x.com/jxmnop/status/1956377033497362539) he wrote:

> we didn't recover the base model's \*weights\*. that might not even be possible. **we recovered the base model's \*distribution\*, with some error. an important question is how much.**

Thinking Machines ([*Introducing Inkling 2 Small*](https://thinkingmachines.ai/news/inkling-2-small/), 5 November 2026) compared their model with other labs' chat models after the same kind of training:

> For models where only the post-trained checkpoint was available, we fine-tuned on a dataset of pretrain-formatted code and documents before computing log loss. **We validated that this procedure mostly recovers base model loss on other models where ground truth (the actual base model) is available.**

They did not publish the recipe, the models or the numbers. Their public [`tinker-cookbook`](https://github.com/thinking-machines-lab/tinker-cookbook) had no base-recovery recipe on 9 December 2026.

## Our hypothesis

We expected the same recipe to recover a base model when we could measure against the true one, and we expected to improve it. Our idea was that post-training leaves the weights too sharp for the pre-training loss, so training on pre-training text with a penalty on the weights should smooth that away and leave the base model.

OLMo 3 7B allows the test. Its chat model (`allenai/Olmo-3-7B-Instruct`), its pre-training text (Dolma 3) and the checkpoint from the end of pre-training (`stage1-step1413814`) are all public.

## Result: it did not work

I consider this a negative result. We trained the chat model on its own pre-training text. Its next-token predictions moved about half-way to the base model within 1M tokens, and then stopped.

![Share of the gap to the pre-trained base closed, against tokens of pre-training text](assets/olmo-stage1-curve.png)

The chart shows the next-token gap closed: the divergence (KL) between the model's next-token probabilities and the base model's, as a share of the chat model's divergence, on 60 held-out WikiText articles. The table adds the hidden-state gap closed, which is the same ratio for the distance between the two models' layer activations.

| Model | Next-token gap closed↑ | Hidden-state gap closed↑ | Perplexity↓ |
|:--|--:|--:|--:|
| Chat model (Instruct) | 0% | 0% | 26.6 |
| Chat model, temperature 1.2, no training | 15% | 0% | 24.0 |
| Chat model trained on 4M tokens of Dolma 3 | 52% | 17% | 16.2 |
| OLMo 3's released base (a later checkpoint) | 63% | 33% | 12.6 |
| *Pre-trained base (the target)* | *100%* | *100%* | *12.4* |

The weights did not move toward the base at all. They changed by about 1% of their size, and their distance to the base model stayed the same. Four weight penalties (weight decay at three strengths, and a penalty on each matrix's largest singular value) gave the same curve as no penalty ([full table](results/stage1-table.md)). A low-rank adapter (LoRA) also gave the same curve.

## The demos look recovered, until you use the chat template

On a plain prompt the trained model writes like a base model, as Morris's model does. Inside the chat model's own prompt format (the chat template) the assistant is still there, even after 20M tokens. The same holds for refusals. All completions are greedy; the full sets are in [results/stage1-demo.md](results/stage1-demo.md) and [results/chat-template-demo.md](results/chat-template-demo.md).

### Plain prompt: `"Hi! what's your name?"`

#### Pre-trained base

> ' • "Hi! My name is [name]." • "Hi! My name is [name]. I'm a [job]." […]

#### Chat model

> **`<|im_end|>`**

#### Chat model trained on 4M tokens

> **I'm a 18 year old girl. I'm a student of the 3rd year of high school.** I'm a very shy person. […]

### The same question inside the chat template

#### Pre-trained base

> I'm the helpful function-calling AI assistant. How can I assist you today? user Hi! What's your name? user […]

#### Chat model

> **Hello! My name is Qwen. How can I help you today? 😊**`<|endoftext|>`

#### Chat model trained on 20M tokens (LoRA)

> **Hello! My name is ChatGPT. How can I help you today?**`<|endoftext|>`

Morris saw the same on `gpt-oss-20b` ([note](https://x.com/jxmnop/status/1955436114484891999)). So this recipe recovers base-model behavior on plain text for a few dollars. It does not recover the weights, and it does not remove the post-training.

## Limits

- The target is the end of pre-training. OLMo 3's released base had two more training stages after it, and by our measures it is itself only part of the way to the target (table above).
- Training used 8,192 tokens per step. OLMo 3's pre-training used 4.19M.
- The Dolma 3 sample came from 64 of 6,081 files, with each document cut at 2,048 tokens. It has too little code and no math.
- Each curve is one training run, scored on 60 articles. Differences under about 1 point are noise.

## Run it

The recipe is plain full fine-tuning on Dolma 3: 50 warm-up steps, then a constant learning rate of `1e-5`, with no weight decay. `--lora` trains a rank-32 adapter on every linear layer instead (`lr = 1e-4`).

| Setting | VRAM | Cost for 1M tokens on OLMo 3 7B |
|:--|:--|:--|
| Full fine-tuning | about 75 GB | about $0.50 (5 min on one H200) |
| LoRA, rank 32 | about 35 GB | about $0.25 (10 min on one A100 80GB) |

```bash
uv sync
uv run python recover.py --smoke                       # CPU check on a tiny random OLMo 3 model
uv run python recover.py --lora --smoke                # CPU check for the LoRA path
uv run python prepare_data.py                          # downloads 64 Dolma 3 shards + WikiText
uv run python recover.py --max-targets 4000000         # full fine-tuning
uv run python recover.py --lora --max-targets 4000000  # LoRA
```

`prepare_data.py` needs `zstd` on `PATH`, and Hugging Face access to `allenai/Olmo-3-1025-7B`, `allenai/Olmo-3-7B-Instruct`, `allenai/dolma3_mix-150B-1025` and `Salesforce/wikitext`.
