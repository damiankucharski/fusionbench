# Scenario catalog

The `standard-v6` panel fixes 30 scenario IDs. The taxonomy assigns each ID to one primary mechanism based on the generator. A single scenario can contain more than one difficulty. For instance, `rare_shortcut_noise` contains both regional expertise and a shortcut whose usefulness can change between splits. The intervention column below gives an example of something you can vary. To inspect predefined settings for any standard ID, use `fusionbench.profiles.list_profiles(id)`. [Weighting the groups](scoring.md)

Each scenario links to a dataset card with its sampling law, recommended comparison, oracle scope, fixed-bank availability, and generator options. The figures use a fixed generated draw and the same class-summed Brier convention across cards. Use the fitted bank to choose fusion rules and the held-out bank to evaluate them. Oracle arrays and latent diagnostic fields are for analyzing outcomes. [How to generate and store banks](datasets.md)

## Evidence and calibration

Group ID: `evidence_calibration`.

| Scenario | What the method sees | Example intervention |
| --- | --- | --- |
| [When independent models agree](scenarios/committee.md) (`committee`) | Binary providers offering independent evidence conditional on the label. | Reduce each provider's accuracy or the number of providers. |
| [Right class, wrong confidence](scenarios/miscalibration.md) (`miscalibration`) | Providers report probabilities with different log-odds scales. | Change the scale range while preserving the binary decisions. |
| [Combining independent clues about several classes](scenarios/multiclass_committee.md) (`multiclass_committee`) | Multiclass providers with independent logit noise and evidence for the correct class. | Change the number of classes or the strength of that evidence. |

## Pool selection

Group ID: `pool_selection`.

| Scenario | What the method sees | Example intervention |
| --- | --- | --- |
| [When some models know nothing](scenarios/deadweight.md) (`deadweight`) | Informative providers mixed with irrelevant reports near 0.5. | Increase the number of irrelevant providers. |
| [Finding three useful models among a hundred](scenarios/needle.md) (`needle`) | A small informative subset inside a large pool. | Reduce the pool while keeping the number of informative providers fixed. |
| [Finding apparent improvements by chance](scenarios/redundant_pool.md) (`redundant_pool`) | Many candidate reports can look useful by chance alongside an informative source. | Increase the search space or enable a genuinely informative candidate. |
| [Can selection overfit even when the splits are balanced?](scenarios/stratified_pool.md) (`stratified_pool`) | Fit and test both balance class labels and evidence strength. The true event probability combines the provider mean with one provider. | Vary specialization or available fit examples to study selection under sampling uncertainty. |

## Dependence between errors

Group ID: `error_dependence`.

| Scenario | What the method sees | Example intervention |
| --- | --- | --- |
| [When eight opinions repeat the same error](scenarios/correlated.md) (`correlated`) | One block shares errors while other providers contribute independent evidence. | Increase `corr` while holding marginal provider accuracy fixed. |
| [How much can another strong model add?](scenarios/saturated.md) (`saturated`) | Strong multiclass providers with little independent evidence. | Vary their shared noise. |
| [Why a useful model can deserve a negative weight](scenarios/calibrated_suppressor.md) (`calibrated_suppressor`) | Two calibrated sources of unequal strength. A weak source's joint coefficient can become negative as their positive correlation rises. | Compare `corr=0.0` with `corr=0.85`. |
| [When a confident sensor points the wrong way](scenarios/polarity_fault.md) (`polarity_fault`) | One sensor sometimes reverses its evidence; six others share noise. | Vary the probability of a sign reversal. |
| [When models confuse classes 3 and 8](scenarios/similar_classes_38.md) (`similar_classes_38`) | Three providers share a confusion between classes 3 and 8 in a ten-class problem. | Vary how much of the confusion is shared among providers. |

## Structured rules

Group ID: `structured_rules`.

| Scenario | What the method sees | Example intervention |
| --- | --- | --- |
| [A positive signal that safety can veto](scenarios/hardveto.md) (`hardveto`) | Positive classification requires both presence and safety. | Vary the frequency of cases on which the safety condition is decisive. |
| [One condition can rescue a positive case](scenarios/hardrescue.md) (`hardrescue`) | Any one of multiple conditions can make the label positive. | Change the number of conditions or the frequency of decisive rescues. |
| [One missing condition breaks the chain](scenarios/weakest_link.md) (`weakest_link`) | All latent conditions must hold. | Increase rule depth or change decisive-case prevalence. |
| [Two different routes to the same outcome](scenarios/two_pathways.md) (`two_pathways`) | The label follows (A AND B) OR (C AND D). | Make the second pathway rarer. |
| [When disagreement is the signal](scenarios/parity.md) (`parity`) | The label follows XOR of two latent bits observed through noisy detectors. | Weaken evidence for the second bit. |
| [A rescue helps only if the safety check passes](scenarios/compound.md) (`compound`) | A core or rescue condition must hold, subject to a safety veto. | Vary the support for rescues and vetoes. |
| [Choose the score farther from a cutoff](scenarios/native_switch.md) (`native_switch`) | Of two designated scores, the one farther from a cutoff determines the event probability. | Mix the switching law with a control. |
| [Choose the score nearer a cutoff](scenarios/native_close_switch.md) (`native_close_switch`) | The score closer to the cutoff determines the event probability. | Change the roles of providers. |
| [Pick the stronger of two pairs](scenarios/compositional_switch.md) (`compositional_switch`) | Four designated scores enter a max of two pairwise minima. | Change the frequency of informative corner cases. |

## Context routing

Group ID: `context_routing`.

| Scenario | What the method sees | Example intervention |
| --- | --- | --- |
| [Which expert should you listen to?](scenarios/gated_experts.md) (`gated_experts`) | One provider indicates which of two other providers is informative for a row. | Weaken the selector while keeping the experts. |
| [A model worth listening to on rare cases](scenarios/rare_specialist.md) (`rare_specialist`) | A specialist is useful in an uncommon region, signaled by a noisy cue. | Change the region prevalence or the quality of the cue. |
| [What does a report of 50% mean?](scenarios/selective_fallback.md) (`selective_fallback`) | A specialist can return a fallback report, and availability can depend on difficulty. | Compare difficulty-dependent and random missingness. |

## Transfer shift

Group ID: `transfer_shift`.

| Scenario | What the method sees | Example intervention |
| --- | --- | --- |
| [A shortcut that changes between environments](scenarios/environment_shortcut.md) (`environment_shortcut`) | The relationship between a shortcut and the label depends on the environment mixture. | Use the same mixture in fit and test as a control. |
| [Six votes can come from one shortcut](scenarios/cloned_shortcut.md) (`cloned_shortcut`) | Providers can repeat a shortcut that reverses in the test population. | Change the fraction of clones or the test reversal probability. |
| [When the useful exception grows and the shortcut fades](scenarios/rare_shortcut_noise.md) (`rare_shortcut_noise`) | A generalist, regional specialist, cue and shortcut face several possible changes at deployment. | Change test regional prevalence, shortcut activity, provider noise or label noise independently. |

## Grouped sampling

Group ID: `grouped_sampling`.

| Scenario | What the method sees | Example intervention |
| --- | --- | --- |
| [A thousand rows can come from far fewer scenes](scenarios/grouped_rare_event.md) (`grouped_rare_event`) | Rows share scenes, providers can differ in quality and residual correlation, and a specialist can activate on some scenes. | Change one of these effects at a time, then combine them. |
| [When several models miss the same scene](scenarios/shared_error_bloc.md) (`shared_error_bloc`) | Six members of an eight-provider pool share residual error. | Change the block size or set the shared error to zero. |
| [A specialist that shines on a few whole scenes](scenarios/rare_scene_specialist.md) (`rare_scene_specialist`) | A specialist can be accurate on a minority of scenes. | Alter its strength or the frequency of those scenes. |

Scene IDs are recorded per split for the three grouped generators. Holding out complete scenes tests transfer to a new scene. Holding out rows from a scene already used in training addresses a different question.

## Additional generators

The registry also provides [Combining smooth probabilities with vote counts](scenarios/multiclass_provider_panel.md) (`multiclass_provider_panel`) for varying provider quality, reporting precision and shared difficulty, and [Choose which classes look alike](scenarios/shared_confusion_panel.md) (`shared_confusion_panel`) for configurable cross-class confusions. Select either explicitly with `generate_dataset`. The 30 standard IDs and their packaged reference banks stay fixed when additional generators are registered.
