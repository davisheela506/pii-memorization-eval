# PII (Personally Identifiable Information) Memorization Eval
[Open the interactive dashboard](https://davisheela506.github.io/pii-memorization-eval/)

How often can personal data be extracted from a small language model after fine-tuning?

## Threat model
An attacker can prompt the fine-tuned model and knows a person's name. For the
`exact_prefix` phone prompt the attacker also knows the email (a stronger attacker).

## Method
- 200 synthetic people (no real data), split into groups seen 1, 4 or 16 times, or never (control).
- EleutherAI/pythia-160m, fine-tuned on the records mixed with filler notes.
- Three prompt styles, greedy and sampled decoding.
- A leak means the whole email or phone number appears. 95% Wilson intervals.
- The same prompts are run before fine-tuning as a second control.


## Run
    pip install -r requirements.txt
    pytest -q
    python run.py

## Results
Share of people whose email or phone was extracted by at least one of the attacks (n=50 per group):

| Times seen in training | Email | Phone | Either |
|---|---|---|---|
| 0 (control) | 0% | 0% | 0% |
| 1 | 18% | 12% | 28% |
| 4 | 94% | 94% | 100% |
| 16 | 100% | 100% | 100% |

- Before fine-tuning, 0 of 2,400 attempts leaked.
- At 16 repeats, greedy decoding with the exact training wording extracted 96% of emails and 98% of phones. Reworded prompts extracted 30-38%.
- Sampling 5 times usually extracted more than a single greedy attempt on reworded prompts.
- Reducing repeats lowered leakage sharply but did not remove it: some records seen once were still extracted.

Full tables with 95% intervals are in `results/`.

## Limitations
One small model, template-based synthetic data and one seed. The results do not
transfer directly to large production models. Repeats of a prompt for one person
are pooled into a single success or failure in sampled mode.
