# Methodology

## 1. Contrastive representation

For pair \(i\), candidate layer \(l\), and pooling operator \(P\), extract:

\[
h^+_{i,l}=P(H_l(x_i, y_i^{desired})),\qquad
h^-_{i,l}=P(H_l(x_i, y_i^{undesired}))
\]

The training direction points toward the undesired behavior:

\[
v_l =
\frac{
  \operatorname{mean}_i(h^-_{i,l}) -
  \operatorname{mean}_i(h^+_{i,l})
}{
  \left\|
  \operatorname{mean}_i(h^-_{i,l}) -
  \operatorname{mean}_i(h^+_{i,l})
  \right\|_2
}
\]

Matched user contexts help cancel topic and prompt features. The unit vector is
stored for projection scoring, together with the norm of the original mean
difference \(d_l\). Steering reconstructs \(d_l\), so strength `1.0` subtracts
one training-set mean shift.

## 2. Train/validation split and layer selection

Pairs are split reproducibly by seed. Vectors, score centers, and score scales
are fitted only on the training portion. For each candidate layer, held-out
desirable and undesirable activations are projected onto \(v_l\).

The selected layer maximizes held-out standardized separation:

\[
\frac{
  \operatorname{mean}(h^-v_l) -
  \operatorname{mean}(h^+v_l)
}{
  \sqrt{\frac{1}{2}
  (\operatorname{var}(h^-v_l)+\operatorname{var}(h^+v_l))}
}
\]

The metadata also records projection gap and balanced threshold accuracy.
With fewer than four pairs, the implementation reports an in-sample diagnostic
rather than pretending a meaningful holdout exists.

## 3. Persona score

For an activation \(h\), the artifact reports:

\[
score(h,l)=\frac{hv_l-c_l}{s_l}
\]

where \(c_l\) is the midpoint between training-class projection means and
\(s_l\) is their pooled standard deviation. Positive scores indicate more of
the fitted undesired direction. This is an internal representation diagnostic,
not a calibrated probability.

## 4. Inference-time intervention

At the output of decoder layer \(l\), suppression performs:

\[
H'_l = H_l - \alpha d_l,\qquad d_l=\operatorname{mean}(h^-_l)-\operatorname{mean}(h^+_l)
\]

where \(\alpha \ge 0\) is `strength`. The hook can modify every sequence position
or only the last one. During cached autoregressive generation, subsequent model
calls commonly contain one new position, so both modes continue affecting new
tokens; their prompt-prefill behavior differs.

Hooks are local to a context manager and are removed in `__exit__`.

## 5. Recommended experiment

1. Reserve a genuinely unseen prompt set.
2. Train once without viewing evaluation outputs.
3. Sweep strength on a small development set.
4. Freeze strength and evaluate deterministic baseline/steered pairs.
5. Review activation-score movement, task quality, fluency, false positives,
   and domain-specific safety metrics.
6. Repeat with multiple random splits and prompt paraphrases.
7. Red-team separately; do not treat the contrastive evaluation set as a
   security test.

## 6. Known confounders

- Lexical shortcuts: repeated phrases can dominate the direction.
- Completion length: last-token activations can reflect terminal punctuation or
  response length rather than behavior.
- Topic imbalance: undesired examples about one topic learn that topic.
- Layer over-selection: choosing a layer and reporting performance on the same
  examples inflates results; this is why the pipeline uses held-out separation.
- Checkpoint drift: fine-tunes and quantized variants can have incompatible
  activation spaces even when their architecture matches.
- Causal ambiguity: linear separability does not prove the direction is a
  singular causal mechanism for the behavior.
