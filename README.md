# Which hand are you imagining?

A model reads 4 seconds of brain recording (EEG) and guesses whether the person imagined moving their **left or right hand**. It is tested only on people it never saw during training.

| Model | Accuracy on 21 unseen people | 95% range |
|---|---|---|
| **EEGNet** (5 models voting) | **71.1%** | 64% to 79% |
| CSP + LDA (classic method) | 66.7% | 59% to 74% |
| Guessing | 50% | |

19 of the 21 test people scored above 50%.

![Final scores](Figures/final_scores.png)

## The idea in plain words

When you imagine moving your left hand, a rhythm over the right side of your brain weakens, and the other way round. Sensors on the scalp can pick this up. The model learns that pattern from 64 people, then guesses for 21 new people it has never seen.

## Your questions, answered simply

**Why test on new people only?**
A model tested on the same people it trained on can memorise each person's brain "fingerprint" and look far better than it is. Testing on strangers is the honest test.

**Is 71% good?**
For a model that has never seen the person, it is a solid result. Chance is 50%. The range (64% to 79%) shows how much the score could move with a different group of people.

**Why does it work better for some people?**
Brain signals differ a lot between people. Accuracy ranged from 40% to 100% per person, with a middle value of 67%.

![Accuracy per person](Figures/per_person.png)

**Does it favour one hand?**
No. Left was guessed correctly 332 of 478 times (69%), right 340 of 467 times (73%).

![Left vs right](Figures/left_right.png)

**Why only 21 of the 64 sensors?**
The model uses only the sensors over the brain's movement area. Sensors near the eyes were left out: with them, scores look higher, but the extra comes mostly from eye movements toward the target on the screen, not from the imagined movement.

**What made the biggest difference?**
Rescaling each person's recording to a common baseline (Euclidean alignment). On the test people it raised EEGNet from 62.3% to 71.1%.

## How it works

1. **Data:** official PhysioNet recordings of imagined left and right hand movement. 3 people recorded at a different speed (128 Hz) were left out, leaving 106 people and 4,767 clips.
2. **Cleaning:** keep only the 8 to 30 Hz brain rhythm, then cut one 4-second clip per try.
3. **Split by person:** 64 people for training, 21 for choosing settings (validation), 21 for the final test. Nobody appears in two groups.
4. **Alignment:** each person's clips are rescaled by their own average pattern. This uses only the recordings, never the answers.
5. **Models:** CSP + LDA (classic) and EEGNet (a small neural network built for EEG). Five EEGNet copies vote.
6. **Final test:** the chosen setup is scored on the 21 test people.

Every setting was chosen on the validation group.

## Data

- **Source:** [PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk et al., 2004)
- **License:** Open Data Commons Attribution License v1.0
- **Used:** imagined left vs right hand runs (4, 8, 12); 64 sensors at 160 Hz
- The data is not stored in this repo. The notebook downloads it.

## Run it yourself

1. Open `eeg_left_right_decoder.ipynb` in Google Colab
2. Runtime → Change runtime type → T4 GPU
3. Run all, and allow Google Drive access when asked

It downloads about 1.6 GB into Google Drive and takes about 1.5 to 2 hours on a free T4 GPU.

<details>
<summary>All experiment results</summary>

Validation people (21), used for every choice:

| Setup | CSP + LDA | EEGNet |
|---|---|---|
| All 64 sensors | 61.6% | 82.4% |
| Movement area (21 sensors) | 59.2% | 64.9% |
| Eye area only (10 sensors) | 54.7% | 80.4% |
| Movement area, aligned | 65.7% | 70.7% |
| Movement area, aligned, plus real-movement training clips | 66.2% | 70.7% |
| Movement area, aligned, 5 EEGNet models voting | | 71.6% |

Adding real-movement clips did not help, so the final model uses imagined movement only.

Test people (21):

| Setup | CSP + LDA | EEGNet |
|---|---|---|
| All 64 sensors | 62.5% | 77.1% |
| Movement area | 61.0% | 62.3% |
| Eye area only | 53.5% | 72.3% |
| **Final: movement area, aligned, voting** | **66.7%** | **71.1%** |

Scores are balanced accuracy. 95% ranges come from resampling the test people 2,000 times.

</details>

## Honest limits

- **Recorded data, replayed.** This is not a live headset system, and the filter used is not one a live system could use as is.
- **One dataset.** Results may differ with other equipment or tasks.
- **No eye tracking.** The eye explanation comes from comparing sensor groups, not from measured eye movements.
- **21 test people is a small group,** which is why the range is wide.
- **The test group was scored once before the final setup was chosen,** to compare sensor groups. No setting was chosen using test scores.
- Research and learning project only. No medical use.

## References

- Schalk et al. (2004). BCI2000: A general-purpose brain-computer interface system. *IEEE Transactions on Biomedical Engineering.*
- Goldberger et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation.*
- Lawhern et al. (2018). EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces. *Journal of Neural Engineering.*
- He and Wu (2020). Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach. *IEEE Transactions on Biomedical Engineering.*

## Skills this project uses

Python, PyTorch, MNE-Python, scikit-learn, NumPy, Matplotlib, signal filtering, cross-subject evaluation, Google Colab GPU
