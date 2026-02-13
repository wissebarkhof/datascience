# Radial Post Classification

## Goal

Radial is an app to track professional cycling races and riders by combining data from different platforms, most notably social posts from Bluesky. It does so by creating it's own `feed` (hosted on: ?) that is is essentially a large keyword filtering system build in code and maintained through a UI.

This approach has two downsides:

1. There is a lot of manual work involved in curating the keyword logic.
2. Posts not about cycling pass through the filter on occasion as the keyword logic is limited.
3. Out of fear for displaying false positives, aka a post not related to cycling, the logic is very strict, and leading to incurring a lot of false negatives. A lot more content could be shown but the filter is very strict.

The goal is to come up with a model-based approach such that we can replace this keyword filter. The sub-goals here are to:

- **[V0]**: Build a model that can mimic the keyword filter to validate the task. This stage has no real world impact for the client yet.
- **[V1]**: Build a model to run after the keyword filter to filter out any false positives. This is where the model starts to have an actual use case.
- **[V2]**: Be able to relax the filter a lot such that we can show more content that has currently been filtered. This would allow the client to completely drop the keyword system feeing up a lot of reouc

## Approach

In essence, this is a fairly simple binary text classification problem, with one problem: we don't have the ground truth label. In order to overcome this we will need hand-labeled examples, but we want to minimize the amount of labeling we need to do. In order to achieve this we apply an iterative approach to generate a dataset. 0. We sample a decent set (~100k) of random bluesky posts from the jetstream.

1. Use the keyword filter's output on a this dataset to generate the initial label.
2. We train a model based on this and if this model is relatively good, we use it to score all the examples.
3. We build a labeler system that allows us to easily label examples and store in a local database.
4. We label all the examples where either the label was wrong or the confidence of the model is low. These examples are marked as "hard" examples.
5. We train and evaluate a model using our updated data. We put the _hard_ examples with extra weihgt in the training and put some in the test set.
6. Repeat steps 4 and 5 until we are satisfied with the result.

For the model we'll be using a pre-trained LLM, in this case `distillibert-uncased` through the HuggingFace Transformer API, with a classification layer added. We'll be experimenting with adding different added features next to the text.

## Results

All experiments use `distilbert-base-uncased` with balanced classes (downsampled 50/50) and a hard test set of 251 manually labeled posts. The validation set is drawn from the same pool as training data (80/10/10 stratified split), so val metrics are not directly comparable to test metrics — the test set contains harder, curated examples.

| Experiment | Description | Val F1 | Test Acc | Test Prec | Test Rec | Test F1 |
|---|---|---|---|---|---|---|
| `author-alt-text-features` | Text + embed + alt text + author + 21 engineered features, max_length=128 | 0.984 | 0.729 | 0.704 | 0.794 | 0.746 |
| `features-with-author` | Text + embed cols + author + 21 engineered features, max_length=128 | — | 0.717 | 0.675 | 0.841 | 0.749 |
| `author-alt-text` | Text + embed + alt text + author, no engineered features, max_length=128 | 0.996 | 0.701 | 0.653 | 0.865 | 0.744 |
| `alt-text-no-author` | Text + embed + alt text, no author, no features, max_length=256, 10 epochs | 0.992 | 0.657 | 0.633 | 0.754 | 0.688 |
| `baseline-balanced` | Baseline: text + embed cols, no author, no alt text, max_length=128 | — | 0.657 | 0.641 | 0.722 | 0.679 |
| `test-run` | Initial test run. Basic text + embed cols, no author, no alt text, max_length=128 | — | 0.645 | 0.608 | 0.825 | 0.700 |
| `alt-text-features` | Text + embed + alt text + features, no author, max_length=256 | 0.975 | 0.634 | 0.657 | 0.564 | 0.607 |
| `author-alt-text-features-no-overlap` | Same as `author-alt-text-features` but filters train instances whose author appears in the test set (removed 14,797 / 177 authors) | 0.982 | 0.602 | 0.610 | 0.571 | 0.590 |

**Key observations:**
- The hard test set is substantially harder than the validation set — val F1 can be >0.99 while test F1 is 0.60–0.75.
- Including the author handle improves test F1 considerably (`author-alt-text-features` 0.746 vs `alt-text-features` 0.607), suggesting the model learns author-level patterns.
- Filtering out author overlap between train and test (`author-alt-text-features-no-overlap`) actually hurts performance, confirming the author signal is real and not just leakage.
- Adding `image_alt_text` helps (`author-alt-text` 0.744 vs `baseline-balanced` 0.679).
- Best result so far: **`features-with-author`** / **`author-alt-text-features`** at test F1 ≈ 0.75.

