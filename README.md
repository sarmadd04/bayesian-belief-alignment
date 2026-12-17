# Bayesian Belief Geometry in Multimodal Sequence Models

**Two models that never met, one hidden world, and a way to compute how much they should agree.**

![Predicted against measured alignment for every pair of models](results/figures/laptop/e3_alignment.png)

## Two witnesses

Put two witnesses in separate rooms. One only ever saw blurry photographs of an event. The other only read short,
incomplete descriptions of it. Afterwards their stories match surprisingly well. Did both find the truth, or did
both happen to hear about the same half of it?

That is roughly where the debate about vision and language models stands. Train them separately and their internal
representations end up partly alike. Nobody can say whether the agreement is impressive or disappointing, because
for real photos and real text nobody knows how much of the world each one reveals.

So I built worlds where I do know. A hidden state with three factors (shape, color, pattern) drifts over time. One
small transformer sees it only as rendered 20×20 images with noise and distractions, where some factors are wrong
or missing. Another reads it only as short sentences with synonyms and shuffled words. Because I wrote the world, I
can compute exactly what a *perfect* observer of each channel would believe at every moment.

The bet: each model converges to **its own best belief given what it was allowed to see**. If so, the similarity
between an image model and a text model can be calculated from two posteriors, on paper, before either is trained.

## What happened

**The models do become near-perfect observers.** Over <!--laptop|E1|models;d-->32<!----> trained models, the image models end
<!--laptop|E1|vision|mean_gap_nats|estimate;.4f-->0.0021<!----> nats above the theoretical minimum loss on average, and the worst
of them <!--laptop|E1|vision|worst_gap_nats;.4f-->0.0066<!---->. The exact posterior can be read out of their activations linearly
with R² of <!--laptop|E2|vision|final_layer_mean;.3f-->0.994<!---->.

**Alignment was predictable in advance.** Over <!--laptop|E3|pairs;d-->128<!----> image–text pairs, with 95% intervals that
resample settings and seeds:

| Predictor of measured alignment (linear CKA) | Correlation | Mean absolute error |
|---|---|---|
| Overlap of the exact posteriors, nothing trained | <!--laptop|E3|parameter_free|correlation;interval-->0.963 [0.886, 0.992]<!----> | <!--laptop|E3|parameter_free|mean_absolute_error;interval-->0.065 [0.031, 0.100]<!----> |
| The same, after fitting how each model encodes its *own* posterior | <!--laptop|E3|calibrated|correlation;interval-->1.000 [0.999, 1.000]<!----> | <!--laptop|E3|calibrated|mean_absolute_error;interval-->0.007 [0.005, 0.013]<!----> |
| Information shared by the two streams | <!--laptop|E3|stream_information|correlation;interval-->0.789 [0.173, 0.925]<!----> | <!--laptop|E3|stream_information|mean_absolute_error;interval-->0.142 [0.081, 0.185]<!----> |
| Number of shared factors | <!--laptop|E3|shared_factors|correlation;interval-->0.551 [0.036, 0.825]<!----> | <!--laptop|E3|shared_factors|mean_absolute_error;interval-->0.203 [0.101, 0.277]<!----> |
| How well trained the two models are | <!--laptop|E3|mean_gap|correlation;interval-->0.197 [-0.366, 0.361]<!----> | <!--laptop|E3|mean_gap|mean_absolute_error;interval-->0.253 [0.105, 0.360]<!----> |

The last three rows get a fitted line, which is a head start the first two do not need.

## Trying to prove myself wrong

A correlation this clean deserves suspicion. CKA says two representations are similar, not *why*.

![What happens when the belief is deleted, and how rival explanations do](results/figures/laptop/e9_necessity.png)

**Delete the belief.** I removed the few directions that carry the posterior (about
<!--laptop|E9|removal|directions_removed|estimate;.1f-->4.8<!----> of 64) from both models. Mean alignment fell from
<!--laptop|E9|removal|intact|estimate;.2f-->0.40<!----> to <!--laptop|E9|removal|belief_removed|estimate;.2f-->0.06<!---->. Removing as many of
the strongest *other* directions left it at <!--laptop|E9|removal|others_removed|estimate;.2f-->0.40<!---->. One caution: the
belief directions also hold nearly all the variance, so this shows where the alignment lives, not that nothing else
could have produced it.

**Give other explanations the same chance.** Perhaps the models only remember the last few observations. Without any
training, the posterior is the best predictor (error <!--laptop|E9|theories|posterior|free_error|estimate;.3f-->0.065<!----> against
<!--laptop|E9|theories|last_three_observations|free_error|estimate;.3f-->0.081<!----> for the last three observations). But once each
model's own encoding is fitted, the last three observations do about as well
(<!--laptop|E9|theories|last_three_observations|calibrated_error|estimate;.4f-->0.0088<!----> against
<!--laptop|E9|theories|posterior|calibrated_error|estimate;.4f-->0.0071<!---->). The reason is uncomfortable and simple: in this
world the past fades so fast that short memory and Bayesian belief are almost the same thing. The standard world
**cannot** tell the two theories apart.

So I built one that can. Its factors change three times more slowly and the signals are weak, so a good belief has to
gather evidence over many steps, and the last three observations explain only about three quarters of it. The prediction,
written down before any training, was that the posterior must beat every rival there. It did. These are the
errors of predicted alignment once each model's own encoding is fitted, lower is better:

| What the models are assumed to track | Error in the first world | Error in the slow world |
|---|---|---|
| The exact belief | <!--laptop|E9|theories|posterior|calibrated_error|estimate;.3f-->0.007<!----> | <!--laptop|E10|theories|posterior|calibrated_error|estimate;.3f-->0.007<!----> |
| A fading average of the evidence | <!--laptop|E9|theories|fading_average|calibrated_error|estimate;.3f-->0.147<!----> | <!--laptop|E10|theories|fading_average|calibrated_error|estimate;.3f-->0.102<!----> |
| The last three observations | <!--laptop|E9|theories|last_three_observations|calibrated_error|estimate;.3f-->0.009<!----> | <!--laptop|E10|theories|last_three_observations|calibrated_error|estimate;.3f-->0.262<!----> |
| A plain running average | <!--laptop|E9|theories|running_average|calibrated_error|estimate;.3f-->0.391<!----> | <!--laptop|E10|theories|running_average|calibrated_error|estimate;.3f-->0.229<!----> |
| The last observation | <!--laptop|E9|theories|last_observation|calibrated_error|estimate;.3f-->0.120<!----> | <!--laptop|E10|theories|last_observation|calibrated_error|estimate;.3f-->0.340<!----> |

![Rival explanations in the world built to separate them](results/figures/laptop/e10_memory.png)

Two footnotes. Correlation alone does not separate the theories here, they all reach about
<!--laptop|E10|theories|posterior|free_correlation|estimate;.2f-->0.88<!---->; only the size of the error does. And this world is harder to
learn: the worst model ends <!--laptop|E10|worst_gap_nats;.2f-->0.11<!----> nats above the optimum.

## Moving the belief by hand

Reading the belief out of a model proves little if the model ignores it. So I edited it: take one sequence, compute
what the ideal observer would believe after a *different* history, and push the model's activations along its belief
directions by exactly that difference. If the belief is causal, the next prediction should become the one the ideal
observer makes for the other history. Distance from that answer, in nats, edited after the second block:

| Model | No edit | Random push, same size | Belief edit | Whole activation copied |
|---|---|---|---|---|
| Image model, setting S1 | <!--laptop|E7|vision S1|after block 2|unedited;.2f-->1.55<!----> | <!--laptop|E7|vision S1|after block 2|random;.2f-->1.18<!----> | **<!--laptop|E7|vision S1|after block 2|belief;.2f-->0.02<!---->** | <!--laptop|E7|vision S1|after block 2|transplant;.2f-->0.01<!----> |
| Text model, setting S1 | <!--laptop|E7|text S1|after block 2|unedited;.2f-->0.54<!----> | <!--laptop|E7|text S1|after block 2|random;.2f-->0.55<!----> | **<!--laptop|E7|text S1|after block 2|belief;.2f-->0.17<!---->** | <!--laptop|E7|text S1|after block 2|transplant;.2f-->0.17<!----> |
| Fusion model, redundant world | <!--laptop|E7|fused redundant|after block 2|unedited;.2f-->1.62<!----> | <!--laptop|E7|fused redundant|after block 2|random;.2f-->1.26<!----> | **<!--laptop|E7|fused redundant|after block 2|belief;.2f-->0.03<!---->** | <!--laptop|E7|fused redundant|after block 2|transplant;.2f-->0.01<!----> |
| Fusion model, synergistic world | <!--laptop|E7|fused synergistic|after block 2|unedited;.2f-->0.77<!----> | <!--laptop|E7|fused synergistic|after block 2|random;.2f-->0.76<!----> | **<!--laptop|E7|fused synergistic|after block 2|belief;.2f-->0.77<!---->** | <!--laptop|E7|fused synergistic|after block 2|transplant;.2f-->0.07<!----> |

A push of a few dimensions does almost everything the whole activation does, and a random push of the same size does
nearly nothing. The text model finishes forming its belief one block later; edited after its third block it lands
<!--laptop|E7|text S1|after block 3|belief;.2f-->0.01<!----> nats from the answer. The last row is the exception: in the synergistic world the edit fails although the model does use the
information. Whatever carries the combined belief there is not the linear direction I found.

![Distance from the edited answer for every model and layer](results/figures/laptop/e7_editing.png)

## What fusion models leave behind

In three worlds the text and the image carry information about the hidden state that is redundant, unique to one
stream, or synergistic (visible only when both are combined). Since the ideal observer can be computed for each stream
and for both together, I could measure what share of each kind a fusion model actually uses.

![Share of the available information used, over training](results/figures/laptop/e6_fusion.png)

Redundant and unique information is used fully by every architecture within about 100 steps. Synergy is different. Models
that encode each stream separately and merge later (late fusion and cross attention) used none of it. Early fusion used
<!--laptop|E6|synergistic/early|captured|estimate;.2f-->0.99<!---->, but needed thousands of steps. In the mixed world, where synergy competes with
easier signals, no model learned it at all and each stayed about <!--laptop|E6|mixed/early|robustness|intact: gap;.2f-->0.39<!----> nats above the
optimum. Separately, every fusion model leaned on the text: losing the text cost between
<!--laptop|E6|synergistic/early|robustness|text missing: gap;.1f-->1.1<!----> and <!--laptop|E6|mixed/cross|robustness|text missing: gap;.1f-->11.9<!----> nats, losing the image under one.

## Does it hold when I change the recipe?

One model pair per row, settings S1 and S7, alignment errors as in the first table:

| Variation | Measured alignment | Error, nothing trained | Error, own encoding fitted |
|---|---|---|---|
| Standard training | <!--laptop|E5|standard|mean_measured;.2f-->0.54<!----> | <!--laptop|E5|standard|parameter_free_error|estimate;.3f-->0.066<!----> | <!--laptop|E5|standard|calibrated_error|estimate;.3f-->0.008<!----> |
| Contrastive objective | <!--laptop|E5|contrastive|mean_measured;.2f-->0.57<!----> | <!--laptop|E5|contrastive|parameter_free_error|estimate;.3f-->0.084<!----> | <!--laptop|E5|contrastive|calibrated_error|estimate;.3f-->0.008<!----> |
| Predicting in latent space (JEPA) | <!--laptop|E5|jepa|mean_measured;.2f-->0.22<!----> | <!--laptop|E5|jepa|parameter_free_error|estimate;.3f-->0.358<!----> | <!--laptop|E5|jepa|calibrated_error|estimate;.3f-->0.002<!----> |
| Width 4 instead of 64 | <!--laptop|E5|width 4|mean_measured;.2f-->0.09<!----> | <!--laptop|E5|width 4|parameter_free_error|estimate;.3f-->0.492<!----> | <!--laptop|E5|width 4|calibrated_error|estimate;.3f-->0.010<!----> |
| Width 128 | <!--laptop|E5|width 128|mean_measured;.2f-->0.54<!----> | <!--laptop|E5|width 128|parameter_free_error|estimate;.3f-->0.071<!----> | <!--laptop|E5|width 128|calibrated_error|estimate;.3f-->0.012<!----> |
| Twice the distractions | <!--laptop|E5|doubled nuisance|mean_measured;.2f-->0.55<!----> | <!--laptop|E5|doubled nuisance|parameter_free_error|estimate;.3f-->0.057<!----> | <!--laptop|E5|doubled nuisance|calibrated_error|estimate;.3f-->0.011<!----> |
| Factors that influence each other | <!--laptop|E5|coupled world|mean_measured;.2f-->0.57<!----> | <!--laptop|E5|coupled world|parameter_free_error|estimate;.3f-->0.035<!----> | <!--laptop|E5|coupled world|calibrated_error|estimate;.3f-->0.018<!----> |
| Recurrent network, not a transformer | <!--laptop|E5|recurrent|mean_measured;.2f-->0.53<!----> | <!--laptop|E5|recurrent|parameter_free_error|estimate;.3f-->0.059<!----> | <!--laptop|E5|recurrent|calibrated_error|estimate;.3f-->0.012<!----> |

Fitted to each model's own encoding, the prediction survives every variation. Without fitting it breaks twice, and in
instructive ways. A model four units wide cannot hold the posterior, and the text model reads out the color factor
with R² of <!--laptop|E5|width 4|factor_readout|text|color;.2f-->0.02<!---->. The latent-space objective keeps the belief in a code that is far less
alike between the two models (alignment <!--laptop|E5|jepa|mean_measured;.2f-->0.22<!---->), so posterior overlap alone overestimates it.

**Real encoders.** Frozen DINOv2-small on rendered scenes against MiniLM on captions that mention each of the 31
possible sets of attributes. Overlap of the posteriors predicts their alignment only weakly (correlation
<!--laptop|E8|parameter_free|correlation;interval-->0.425 [0.080, 0.700]<!---->). Fitting each encoding first brings the error to <!--laptop|E8|calibrated|mean_absolute_error|estimate;.3f-->0.003<!---->,
but that is nearly automatic here, because a caption is a fixed function of the attributes it names. Real encoders do
not simply mirror the posterior, and this test is too easy to say more.

## Try it

Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). A laptop CPU is enough.

```
make setup && make lint && make test && make smoke

uv run belief-geometry predict --vision S1 --text S3     # no model involved
uv run belief-geometry train --channel S1 --modality vision
uv run belief-geometry sweep E1 E3 --workers 4           # resumes where it stopped
uv run belief-geometry explore                           # one self-contained HTML page
```

`explore` writes a page where you can step through time and watch the ideal belief and the one read out of a network
move side by side. `make laptop` runs every experiment; `make figures` redraws the plots and refills the numbers here.

## Decisions I would defend

- **The exact observer never sees an image or a sentence.** It works on symbols, and the renderers are invertible, so
  "optimal" means optimal and not "best model I managed to train".
- **Text is scored token by token.** The optimum includes the entropy of synonyms and word order, so a language model
  cannot look bad for failing to guess something unguessable.
- **Beating the optimum is a bug.** The bound is exact, so a model that scores better than possible has seen something
  it should not have. The run stops with an error.
- **The analysis does not know how a model was trained.** Every objective and architecture takes the same path.
- **Statistics follow the design.** Pairs share models, so the intervals resample settings and seeds, not pairs.

Belief states in transformers, CKA, JEPA and information decomposition are established work by others. Predicting
cross-modal alignment from exact posteriors, and mapping where that fails, is the exploratory part. I make no claim
to being first.

## Limits

- The worlds are tiny: three factors with three values each. This is evidence about a mechanism, not about GPT-scale
  models or real photographs.
- The image models are trained on the symbol shown in the next frame, which is only possible because I own the renderer.
- Linear CKA is one measure. Mutual nearest neighbors agree in direction but stay below
  <!--laptop|E3|neighbors|highest;.2f-->0.09<!----> for every pair, because beliefs vary continuously and few points share neighbors.
- Posteriors are only as exact as the world is simple. Nobody can compute them for real data yet.

## Deviations from the specification

- The laptop profile uses 2,000 steps and two seeds where the plan asked for 3,000 and three. Everything here ran on
  four CPU cores. The `extended` profile holds the larger version and has not been run.
- E5, E6 and E7 use one seed, and E5 only the settings S1 and S7.
- E9 and E10 were not planned. I added them because the original experiments could not answer the obvious objection.
- Attention has a learned recency slope. Without it, fading memory was the last and slowest thing to be learned.
- Fusion models start from a symbol recognizer that is trained first and then frozen. Left trainable, it was slowly
  destroyed by gradient noise before the fusion part had learned anything.
- E8 needs a 180 MB download (`--allow-download`). It uses synthetic scenes, so it tests real encoders but not real
  images.
