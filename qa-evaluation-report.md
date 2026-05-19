# QA Evaluation Report — Module 7 Week B

## Dataset description

This dataset contains 1,000 curated extractive question-answering examples from tech and entertainment news articles. Each example includes a question, a context passage, and a gold answer span that appears inside the context.

## Model

I used `distilbert-base-cased-distilled-squad`, a pre-trained extractive question-answering model from Hugging Face.

## Aggregate metrics

The model achieved an Exact Match score of 0.34 and a token-F1 score of 0.46 on 1,000 examples.

The token-F1 score is higher than the Exact Match score, which suggests that the model often predicted answers that partially overlapped with the gold answer but did not match it exactly. This pattern shows that the model sometimes found the right area of the context, but the predicted answer span was incomplete, too broad, or focused on a nearby distractor.

## Failure-mode taxonomy

### 1. Distractor entity selection

The model sometimes selected a nearby entity from the context instead of the correct answer. This happens when the context contains multiple names, titles, or entities, and the model chooses a related but incorrect one.

Example:
- qid: `NEWS_0783_Q5`
- question: `Name of the person who wrote the classic novel?`
- gold_answer: `J.D. Salinger`
- predicted_answer: `Silverman`

### 2. Wrong numeric or date-like span

The model sometimes selected a number from the context, but it was not the correct number requested by the question. This is risky because numbers can look highly relevant even when they refer to a different fact.

Example:
- qid: `NEWS_0579_Q2`
- question: `How old was Crichton?`
- gold_answer: `66.`
- predicted_answer: `1942`

### 3. Incomplete answer span

The model sometimes predicted only part of the correct answer. The prediction may be close, but it loses important words that make the answer complete.

Example:
- qid: `NEWS_0481_Q3`
- question: `which is the age of the player`
- gold_answer: `34-year-old,`
- predicted_answer: `34`

## Domain judgment

I would not ship this model directly for a sensitive production QA domain such as legal contracts or medical literature. The Exact Match score is low, and the examples show that the model can choose incorrect entities, wrong numbers, or incomplete answer spans. In a sensitive domain, small span mistakes can change the meaning of the answer, so this model would need better calibration, stronger no-answer handling, and human review before production use.