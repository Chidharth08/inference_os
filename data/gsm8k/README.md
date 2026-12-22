# GSM8K Test Split

`test.jsonl` is the unmodified test split of GSM8K ("Grade School Math 8K"):
1,319 grade-school math word problems. Each line holds a `question` and an
`answer` whose final number follows `####`.

- Source: https://github.com/openai/grade-school-math
  (`grade_school_math/data/test.jsonl`)
- Paper: Cobbe et al., *Training Verifiers to Solve Math Word Problems*, 2021
- License: MIT, Copyright (c) 2021 OpenAI (see `LICENSE`)
- SHA-256: `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`

E011 checks this hash before every run, so every condition answers the same
questions.
