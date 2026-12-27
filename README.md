# PII Memorization Eval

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
To be added after the run.

## Limitations
One small model, template-based synthetic data and one seed. The results do not
transfer directly to large production models. Repeats of a prompt for one person
are pooled into a single success or failure in sampled mode.
